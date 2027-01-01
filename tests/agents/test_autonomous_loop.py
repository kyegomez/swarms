import json
import os

import pytest

from swarms import Agent
from swarms.agents.autonomous_loop import AutonomousAgentLoop
from swarms.schemas.agent_errors import AgentLLMError
from swarms.structs.autonomous_loop_utils import (
    TOOL_OUTPUT_CONTEXT_SHARE,
)
from swarms.tools.autonomous_loop_tools import (
    _BASH_MAX_LENGTH,
    _check_bash_command,
    get_autonomous_planning_tools,
    glob_tool,
    read_tool,
)
from swarms.utils.litellm_tokenizer import count_tokens


def build_agent(**overrides):
    kwargs = {
        "agent_name": "AutoLoopTestAgent",
        "model_name": "gpt-5.4-mini",
        "max_loops": "auto",
        "persistent_memory": False,
        "context_compression": False,
        "print_on": False,
        "verbose": False,
        "autosave": False,
    }
    kwargs.update(overrides)
    return Agent(**kwargs)


def tool_call(name, cid="c1", **arguments):
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def script_llm(agent, monkeypatch, responses):
    queue = list(responses)
    calls = []

    def fake_call_llm(task=None, *args, **kwargs):
        calls.append(task)
        response = queue.pop(0) if queue else "done"
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(agent, "call_llm", fake_call_llm)
    return calls


def lookup(query: str) -> str:
    """Look up a query.

    Args:
        query: Text to look up.

    Returns:
        str: Query unchanged.
    """
    return query


def define(term: str) -> str:
    """Define a term.

    Args:
        term: Term to define.

    Returns:
        str: Term unchanged.
    """
    return term


class TestToolOutputIsCapped:
    def test_read_truncates_large_file(self, tmp_path):
        agent = build_agent(context_length=16000)
        budget = int(agent.context_length * TOOL_OUTPUT_CONTEXT_SHARE)
        big = tmp_path / "big.txt"
        big.write_text("word " * (budget * 2))

        output = read_tool(agent, str(big))
        assert "output truncated" in output
        assert (
            count_tokens(output, model=agent.model_name)
            <= budget + 50
        )


class TestStructuredTranscriptAndErrors:
    def test_structured_transcript_and_tool_error_feedback(
        self, monkeypatch, tmp_path
    ):
        agent = build_agent()
        target = tmp_path / "t.txt"
        bad = {
            "id": "bad_call",
            "type": "function",
            "function": {"name": "read", "arguments": "{not json"},
        }
        script_llm(
            agent,
            monkeypatch,
            [
                [
                    bad,
                    tool_call(
                        "write",
                        cid="c2",
                        file_path=str(target),
                        content="payload",
                    ),
                ],
                "all done",
            ],
        )

        agent.run("demo")
        assert target.exists() and target.read_text() == "payload"

        transcript = agent.autonomous_loop._transcript.to_messages()
        roles = [m["role"] for m in transcript]
        assert "assistant" in roles and "tool" in roles
        assert any(
            "ERROR: read failed" in str(m.get("content"))
            for m in transcript
        )

    def test_fallback_model_finishes_run(self, monkeypatch):
        agent = build_agent(fallback_models=["gpt-5.4"])
        calls = []

        def fake(task=None, *args, **kwargs):
            calls.append(agent.model_name)
            if agent.model_name == "gpt-5.4-mini":
                raise AgentLLMError("provider down")
            return "fallback answer"

        monkeypatch.setattr(agent, "call_llm", fake)
        assert "fallback answer" in str(agent.run("test"))


class TestClientReuseAndHandoffs:
    def test_second_run_reuses_client_and_handoff_prompt_is_stable(
        self, monkeypatch
    ):
        worker = build_agent(agent_name="Worker", max_loops=1)
        agent = build_agent(
            agent_name="Boss", tools=[lookup], handoffs=[worker]
        )
        builds = []
        real_build = agent.llm_handling

        def track(*args, **kwargs):
            builds.append(1)
            return real_build(*args, **kwargs)

        monkeypatch.setattr(agent, "llm_handling", track)
        for _ in range(2):
            script_llm(agent, monkeypatch, ["done"])
            agent.run("demo")

        assert len(builds) == 1
        assert agent.system_prompt.count("Worker") >= 1


class TestContextCompression:
    class _StubCompressor:
        def __init__(self, summary):
            self.summary = summary
            self.calls = 0

        def maybe_compress(self, agent):
            self.calls += 1
            return self.summary

    def test_compression_rebuilds_transcript(self):
        agent = build_agent()
        agent._context_compressor = self._StubCompressor("SUMMARY")
        loop = AutonomousAgentLoop(agent)
        for i in range(4):
            loop._say_user(f"turn {i}")

        assert loop._maybe_compress_context() is True
        msgs = loop._transcript.to_messages()
        assert len(msgs) == 1 and "SUMMARY" in msgs[0]["content"]


class TestBashSafetyAndGlob:
    def test_bash_blocks_long_writes_and_points_to_write_edit(self):
        body = "line of text\n" * 45
        reason = _check_bash_command(
            f"cat > /tmp/r.md << 'EOF'\n{body}EOF"
        )
        assert reason is not None
        assert "write" in reason and "edit" in reason
        assert _check_bash_command("echo hi > notes.txt") is None

    def test_glob_newest_first_and_schema(self, tmp_path):
        old = tmp_path / "old.py"
        new = tmp_path / "new.py"
        old.write_text("x")
        new.write_text("x")
        os.utime(old, (1_000, 1_000))
        os.utime(new, (2_000, 2_000))

        out = glob_tool(build_agent(), "*.py", str(tmp_path))
        assert out.splitlines() == [str(new), str(old)]
        names = {
            t["function"]["name"]
            for t in get_autonomous_planning_tools()
        }
        assert "glob" in names and "bash" in names


class TestMCPToolsPanel:
    def test_the_panel_prints_once_per_tool_listing(
        self, monkeypatch
    ):
        from swarms.tools.mcp_manager import MCPManager

        names = ["lookup_docs"]
        panels = []

        async def list_tools(self, connection, format="openai"):
            return [
                {"type": "function", "function": {"name": name}}
                for name in names
            ]

        def pretty_print(self, response, *args, **kwargs):
            if "MCP tools into agent" in str(response):
                panels.append(response)

        monkeypatch.setattr(MCPManager, "_alist_tools", list_tools)
        monkeypatch.setattr(Agent, "pretty_print", pretty_print)

        agent = build_agent(
            mcp_url="http://localhost:9/mcp", print_on=True
        )
        monkeypatch.setattr(
            agent.tool_manager,
            "mcp_tool_handling",
            lambda response, current_loop: None,
        )
        script_llm(
            agent,
            monkeypatch,
            [
                plan(("step1", [])),
                [tool_call("lookup_docs", query="a")],
                [tool_call("lookup_docs", query="b")],
                [
                    tool_call(
                        "subtask_done",
                        task_id="step1",
                        summary="d",
                        success=True,
                    )
                ],
                [
                    tool_call(
                        "complete_task",
                        task_id="main",
                        summary="d",
                        success=True,
                    )
                ],
            ],
        )

        agent.run("demo")
        assert len(panels) == 1

        names.append("fetch_page")
        agent.mcp_manager.clear_cache()
        agent.llm_handling()
        assert len(panels) == 2
        assert "2 MCP tools" in panels[1]


class TestToolExecutionRetryOutput:
    @pytest.mark.parametrize(
        "failures, expected",
        [(1, "ANSWER-42"), (99, "failed to execute tools")],
    )
    def test_model_sees_retry_result(
        self, monkeypatch, failures, expected
    ):
        from swarms.tools.base_tool import BaseTool

        agent = build_agent(tools=[lookup])
        script_llm(
            agent,
            monkeypatch,
            [
                [
                    tool_call(
                        "lookup", cid="call_1", query="ANSWER-42"
                    )
                ],
                "done",
            ],
        )
        real = BaseTool.execute_function_calls_from_api_response
        attempts = []

        def flaky(self, response, *args, **kwargs):
            attempts.append(response)
            if len(attempts) <= failures:
                raise RuntimeError("transient tool error")
            return real(self, response, *args, **kwargs)

        monkeypatch.setattr(
            BaseTool,
            "execute_function_calls_from_api_response",
            flaky,
        )
        agent.run("demo")
        results = [
            m["content"]
            for m in agent.autonomous_loop._transcript.to_messages()
            if m.get("tool_call_id") == "call_1"
        ]
        assert len(results) == 1 and expected in results[0]
