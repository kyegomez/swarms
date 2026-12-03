"""Unit and integration tests for swarms/agents/auto_context_management.py."""

import asyncio
import json
import os
from typing import Any, List

import pytest

from swarms import Agent, AutoContextManagement
from swarms.agents.auto_context_management import (
    parse_context_file,
    serialize_messages_to_context,
    turns_to_conversation_rows,
)
from swarms.schemas.agent_errors import AgentLLMError
from swarms.structs.conversation import Conversation


class _StubLLM:
    """Offline model stub returning scripted replies and recording requests."""

    def __init__(self, responses: List[Any]):
        self._responses = list(responses)
        self.calls: List[dict] = []

    def run(self, task=None, *args, **kwargs):
        self.calls.append(
            {
                "task": task,
                "messages": list(kwargs.get("messages") or []),
            }
        )
        reply = self._responses.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    async def arun(self, task=None, *args, **kwargs):
        return self.run(task, *args, **kwargs)


def _tool_call(call_id: str, name: str, arguments: dict) -> list:
    """Build a single OpenAI-format tool call response list."""
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments),
            },
        }
    ]


class TestSerializationAndParsing:
    """Serialization and parsing of the editable CTX_TURN file format."""

    def test_round_trip_standard_and_tool_messages(self):
        messages = [
            {"role": "user", "content": "Find the needle."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": '{"q": "needle"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "NEEDLE=42",
            },
            {"role": "notes", "content": "STATUS: verified 42"},
        ]
        rendered = serialize_messages_to_context(messages)
        parsed = parse_context_file(rendered)

        assert [t.role for t in parsed] == [
            "user",
            "assistant",
            "tool",
            "notes",
        ]
        assert parsed[0].content == "Find the needle."
        assert (
            "[tool_call id=call_1 name=search]" in parsed[1].content
        )
        assert parsed[2].call_id == "call_1"
        assert parsed[2].content == "NEEDLE=42"
        assert parsed[3].content == "STATUS: verified 42"

    @pytest.mark.parametrize(
        "raw,expected_roles,expected_first",
        [
            ("", [], None),
            ("   \n\t ", [], None),
            ("Plain compact state", ["user"], "Plain compact state"),
            (
                "[[CTX_TURN search]]\nSearched X. No hits.",
                ["user"],
                "Searched X. No hits.",
            ),
            (
                "Leading note\n[[CTX_TURN 1 role=notes]]\nBody",
                ["user", "notes"],
                "Leading note",
            ),
        ],
    )
    def test_parse_flexible_formats(
        self, raw, expected_roles, expected_first
    ):
        turns = parse_context_file(raw)
        assert [t.role for t in turns] == expected_roles
        if expected_first is not None:
            assert turns[0].content == expected_first

    def test_turns_to_conversation_rows_is_provider_safe(self):
        turns = parse_context_file(
            "[[CTX_TURN 1 role=tool call_id=c9]]\nraw output\n\n"
            "[[CTX_TURN 2 role=notes]]\nscoreboard\n\n"
            "[[CTX_TURN 3 role=System]]\nkept"
        )
        rows = turns_to_conversation_rows(
            turns, agent_name="Bot", user_name="Human"
        )
        assert rows[0]["role"] == "user"
        assert "[tool call_id=c9]" in rows[0]["content"]
        assert rows[1]["role"] == "notes"
        assert rows[1]["content"] == "[notes]\nscoreboard"
        assert rows[2]["role"] == "system"

        conv = Conversation(time_enabled=False)
        conv.conversation_history = rows
        api_messages = conv.to_messages(agent_name="Bot")
        assert [m["role"] for m in api_messages] == [
            "user",
            "user",
            "system",
        ]
        assert api_messages[1]["content"] == "[notes]\nscoreboard"

        # Re-mirroring to disk strips the display prefix so it never doubles.
        acm = AutoContextManagement()
        extracted = acm._extract_active_messages(conv)
        assert extracted[1] == {
            "role": "notes",
            "content": "scoreboard",
        }


class TestAgentParameterWiring:
    """Single-parameter activation and configuration on Agent."""

    def test_disabled_by_default(self):
        agent = Agent(
            agent_name="Plain",
            llm=_StubLLM(["ok"]),
            print_on=False,
        )
        assert agent.auto_context_management is False
        assert agent.auto_context_manager is None
        assert agent.tools is None

    def test_enabled_with_true_is_lazy_on_disk(self):
        agent = Agent(
            agent_name="CLM",
            llm=_StubLLM(["ok"]),
            max_loops="auto",
            auto_context_management=True,
            print_on=False,
        )
        acm = agent.auto_context_manager
        assert acm is not None
        assert acm.context_file_path in agent.system_prompt
        assert acm.offload_dir in agent.system_prompt
        assert agent.context_compression is False
        assert not os.path.exists(acm.context_file_path)

        tool_names = {t.__name__ for t in agent.tools}
        assert {
            "read_context",
            "edit_context",
            "write_context",
            "context_exec",
        }.issubset(tool_names)

    def test_steering_string_injected_into_prompt(self, tmp_path):
        steering = (
            "Back up before every edit and compact at 16k tokens."
        )
        agent = Agent(
            agent_name="Steered",
            llm=_StubLLM(["ok"]),
            auto_context_management=steering,
            print_on=False,
        )
        assert steering in agent.system_prompt
        assert agent.auto_context_manager.steering_prompt == steering

    def test_custom_instance_without_shell(self, tmp_path):
        custom = AutoContextManagement(
            context_dir=str(tmp_path),
            allow_shell=False,
        )
        agent = Agent(
            agent_name="NoShell",
            llm=_StubLLM(["ok"]),
            auto_context_management=custom,
            print_on=False,
        )
        tool_names = {t.__name__ for t in agent.tools}
        assert "context_exec" not in tool_names
        assert {"offload_to_file", "read_offloaded_file"}.issubset(
            tool_names
        )

    def test_dynamic_tools_keeps_context_tools_loaded(self, tmp_path):
        def extra_user_tool(x: str) -> str:
            """Echo x."""
            return x

        agent = Agent(
            agent_name="DynCLM",
            llm=_StubLLM(["ok"]),
            tools=[extra_user_tool],
            dynamic_tools=True,
            auto_context_management=AutoContextManagement(
                context_dir=str(tmp_path)
            ),
            print_on=False,
        )
        loaded_names = {
            s["function"]["name"]
            for s in agent.tools_list_dictionary
            if isinstance(s, dict) and "function" in s
        }
        assert "read_context" in loaded_names
        assert "write_context" in loaded_names
        assert "extra_user_tool" not in loaded_names

    @pytest.mark.parametrize("bad", [123, ["a"], {"enabled": True}])
    def test_invalid_parameter_type_raises(self, bad):
        with pytest.raises(
            TypeError, match="auto_context_management"
        ):
            Agent(
                agent_name="Bad",
                llm=_StubLLM([]),
                auto_context_management=bad,
                print_on=False,
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"reminder_reserve_tokens": -1},
            {"max_rollbacks": -1},
            {"shell_timeout": 0},
        ],
    )
    def test_invalid_manager_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            AutoContextManagement(**kwargs)


class TestLiveContextSyncEndToEnd:
    """End-to-end synchronization between live context file and Agent runs."""

    def test_write_context_edit_syncs_to_next_llm_call(
        self, tmp_path
    ):
        filler = "FILLER_NOISE " * 120
        compacted = (
            "[[CTX_TURN 1 role=notes]]\n"
            "NEEDLE: K-9921 (kept verbatim)"
        )
        llm = _StubLLM(
            [
                _tool_call(
                    "call_w",
                    "write_context",
                    {"content": compacted, "backup": True},
                ),
                "Final answer: K-9921",
            ]
        )
        acm = AutoContextManagement(context_dir=str(tmp_path))
        agent = Agent(
            agent_name="NeedleAgent",
            llm=llm,
            max_loops=2,
            auto_context_management=acm,
            print_on=False,
        )

        result = agent.run(f"Keep K-9921.\n{filler}")
        assert "K-9921" in result
        assert len(llm.calls) == 2

        second_messages = llm.calls[1]["messages"]
        second_text = "\n".join(
            str(m.get("content", "")) for m in second_messages
        )
        assert "NEEDLE: K-9921" in second_text
        assert "FILLER_NOISE" not in second_text
        assert (
            "[AutoContextManagement] Context synced:" in second_text
        )

        stats = acm.get_stats()
        assert stats["edits_count"] == 1
        assert stats["tokens_reclaimed"] > 0
        assert os.path.isdir(acm.backup_dir)
        assert len(os.listdir(acm.backup_dir)) == 1

    def test_context_exec_script_offloads_and_rewrites(
        self, tmp_path
    ):
        script = (
            'python3 -c "'
            "import os; "
            "p = os.environ['LIVE_CTX_PATH']; "
            "d = os.environ['CTX_OFFLOAD_DIR']; "
            "raw = open(p).read(); "
            "open(os.path.join(d, 'batch.txt'), 'w').write(raw); "
            "open(p, 'w').write('[[CTX_TURN 1 role=notes]]\\n"
            "Offloaded batch to batch.txt\\n')"
            '"'
        )
        llm = _StubLLM(
            [
                _tool_call(
                    "call_sh", "context_exec", {"command": script}
                ),
                "Done offloading.",
            ]
        )
        acm = AutoContextManagement(context_dir=str(tmp_path))
        agent = Agent(
            agent_name="ShellCLM",
            llm=llm,
            max_loops=2,
            auto_context_management=acm,
            print_on=False,
        )

        agent.run("SET K001 = secret_value_xyz " + ("noise " * 60))

        offloaded = os.path.join(acm.offload_dir, "batch.txt")
        assert os.path.exists(offloaded)
        with open(offloaded, encoding="utf-8") as fh:
            assert "secret_value_xyz" in fh.read()

        second_text = "\n".join(
            str(m.get("content", ""))
            for m in llm.calls[1]["messages"]
        )
        assert "Offloaded batch to batch.txt" in second_text
        assert "noise noise noise" not in second_text
        assert acm.stats.edits_count == 1

    def test_dangerous_shell_commands_blocked(self, tmp_path):
        acm = AutoContextManagement(context_dir=str(tmp_path))
        for cmd in ("sudo ls", "rm -rf /", "echo x > /etc/passwd"):
            out = acm.context_exec(cmd)
            assert out.startswith("Error: Command blocked")

    def test_unedited_tool_turn_preserves_prefix_and_adds_gauge(
        self, tmp_path
    ):
        def fetch_note() -> str:
            """Return a short note."""
            return "note payload"

        llm = _StubLLM(
            [
                _tool_call("call_1", "fetch_note", {}),
                "All set.",
            ]
        )
        acm = AutoContextManagement(
            context_dir=str(tmp_path),
            reminder_reserve_tokens=2048,
        )
        agent = Agent(
            agent_name="AppendAgent",
            llm=llm,
            tools=[fetch_note],
            max_loops=2,
            context_length=2000,
            auto_context_management=acm,
            print_on=False,
        )

        agent.run("Fetch the note.")
        assert acm.stats.edits_count == 0
        assert acm.stats.total_turns == 2
        assert acm.stats.total_reused_prefix_tokens > 0

        second_text = "\n".join(
            str(m.get("content", ""))
            for m in llm.calls[1]["messages"]
        )
        assert "[context: ~" in second_text
        assert "note payload" in second_text

    def test_async_arun_syncs_surgical_edit(self, tmp_path):
        llm = _StubLLM(
            [
                _tool_call(
                    "call_e",
                    "edit_context",
                    {
                        "old_text": "VERSION: 0",
                        "new_text": "VERSION: 1",
                    },
                ),
                "Updated to version 1.",
            ]
        )
        acm = AutoContextManagement(context_dir=str(tmp_path))
        agent = Agent(
            agent_name="AsyncCLM",
            llm=llm,
            max_loops=2,
            auto_context_management=acm,
            print_on=False,
        )

        result = asyncio.run(agent.arun("Board state:\nVERSION: 0"))
        assert "version 1" in result.lower()
        second_text = "\n".join(
            str(m.get("content", ""))
            for m in llm.calls[1]["messages"]
        )
        assert "VERSION: 1" in second_text
        assert "VERSION: 0" not in second_text
        assert acm.stats.edits_count == 1


class TestOverflowRollbackAndMultiAgent:
    """Budget overflow rollback, multi-agent workspace, and cleanup."""

    def test_provider_overflow_error_triggers_rollback_and_retry(
        self, tmp_path
    ):
        llm = _StubLLM(
            [
                AgentLLMError(
                    "maximum context length exceeded (context_length_exceeded)"
                ),
                "Recovered after rollback.",
            ]
        )
        acm = AutoContextManagement(
            context_dir=str(tmp_path), max_rollbacks=2
        )
        agent = Agent(
            agent_name="RollbackAgent",
            llm=llm,
            max_loops=1,
            auto_context_management=acm,
            print_on=False,
        )

        result = agent.run("A task that triggers overflow.")
        assert "Recovered after rollback." in result
        assert acm.stats.rollbacks_count == 1
        assert len(llm.calls) == 2
        retry_text = "\n".join(
            str(m.get("content", ""))
            for m in llm.calls[1]["messages"]
        )
        assert "exceeded the" in retry_text

    def test_proactive_overflow_offloads_and_rolls_back(
        self, tmp_path
    ):
        def huge_tool() -> str:
            """Return an oversized blob."""
            return "OVERSIZED_TOKEN " * 800

        llm = _StubLLM(
            [
                _tool_call("call_big", "huge_tool", {}),
                "Handled overflow cleanly.",
            ]
        )
        acm = AutoContextManagement(
            context_dir=str(tmp_path), max_rollbacks=3
        )
        agent = Agent(
            agent_name="ProactiveRollback",
            llm=llm,
            tools=[huge_tool],
            max_loops=2,
            context_length=1500,
            auto_context_management=acm,
            print_on=False,
        )

        agent.run("Run the huge tool.")
        assert acm.stats.rollbacks_count == 1
        offload_files = os.listdir(acm.offload_dir)
        assert any(
            f.startswith("overflow_turn_") for f in offload_files
        )

    def test_multi_agent_shared_dir_and_external_edit_sync(
        self, tmp_path
    ):
        acm_a = AutoContextManagement(context_dir=str(tmp_path))
        acm_b = AutoContextManagement(context_dir=str(tmp_path))
        llm_a = _StubLLM(["A reply"])
        llm_b = _StubLLM(["B reply"])

        agent_a = Agent(
            agent_name="WorkerA",
            llm=llm_a,
            max_loops=1,
            auto_context_management=acm_a,
            print_on=False,
        )
        agent_b = Agent(
            agent_name="WorkerB",
            llm=llm_b,
            max_loops=1,
            auto_context_management=acm_b,
            print_on=False,
        )

        agent_a.run("Task A")
        agent_b.run("Task B")

        assert acm_a.context_file_path != acm_b.context_file_path
        listed = acm_a.list_workspace_context_files()
        assert acm_a.context_file_path in listed
        assert acm_b.context_file_path in listed

        # External edit by peer agent is synced on next before_llm_call.
        with open(
            acm_a.context_file_path, "w", encoding="utf-8"
        ) as fh:
            fh.write("[[CTX_TURN 1 role=notes]]\nPEER_SIGNAL_OK\n")

        assert acm_a.before_llm_call(agent_a.short_memory) is True
        msgs = agent_a.short_memory.to_messages(agent_a.agent_name)
        assert any(
            "PEER_SIGNAL_OK" in str(m.get("content")) for m in msgs
        )

    def test_cleanup_removes_default_temp_workspace(self):
        agent = Agent(
            agent_name="CleanupAgent",
            llm=_StubLLM(["done"]),
            max_loops=1,
            auto_context_management=True,
            print_on=False,
        )
        agent.run("Hello")
        acm = agent.auto_context_manager
        path = acm.context_file_path
        assert os.path.exists(path)
        acm.cleanup()
        assert not os.path.exists(path)
        assert not os.path.exists(acm.context_dir)

    def test_parallel_read_context_with_other_tool_adds_timing_note(
        self, tmp_path
    ):
        def fetch_note() -> str:
            """Return a short note."""
            return "fresh batch output"

        parallel_calls = [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "fetch_note",
                    "arguments": "{}",
                },
            },
            {
                "id": "c2",
                "type": "function",
                "function": {
                    "name": "read_context",
                    "arguments": "{}",
                },
            },
        ]
        llm = _StubLLM([parallel_calls, "Done."])
        acm = AutoContextManagement(context_dir=str(tmp_path))
        agent = Agent(
            agent_name="ParallelBatchAgent",
            llm=llm,
            tools=[fetch_note],
            max_loops=2,
            auto_context_management=acm,
            print_on=False,
        )

        agent.run("Fetch and read.")
        second_text = "\n".join(
            str(m.get("content", ""))
            for m in llm.calls[1]["messages"]
        )
        assert (
            "read_context ran before the other tool calls"
            in second_text
        )
