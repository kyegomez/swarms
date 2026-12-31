import json
import threading
import time
from types import SimpleNamespace

import pytest

from swarms import Agent
from swarms.agents.autonomous_loop import AgentEvent
from swarms.agents.context_compressor import ContextCompressor
from swarms.tools.autonomous_loop_tools import (
    bash_tool,
    create_sub_agent_tool,
    edit_tool,
    get_autonomous_loop_tool_names,
    glob_tool,
    list_tool,
    lsp_tool,
    patch_tool,
    question_tool,
    read_tool,
    skill_tool,
    write_tool,
)
from swarms.utils.litellm_wrapper import TASK_TURN_KEY


def _agent(**overrides):
    kwargs = {
        "agent_name": "HarnessTestAgent",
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


def _call(name, cid="c1", **arguments):
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _script(agent, monkeypatch, responses):
    queue = list(responses)
    seen = []

    def fake(task=None, *args, **kwargs):
        seen.append(list(kwargs.get("messages") or []))
        return queue.pop(0) if queue else "done"

    monkeypatch.setattr(agent, "call_llm", fake)
    return seen


class TestAutonomousLoopToolset:
    def test_exact_autonomous_loop_plus_subagent_tool_names(self):
        expected = {
            "read",
            "write",
            "edit",
            "patch",
            "list",
            "glob",
            "grep",
            "bash",
            "lsp",
            "webfetch",
            "websearch",
            "todowrite",
            "todoread",
            "question",
            "skill",
            "create_sub_agent",
            "assign_task",
            "check_sub_agent_status",
            "cancel_sub_agent_tasks",
        }
        assert set(get_autonomous_loop_tool_names()) == expected

    def test_write_edit_read_list_patch_and_lsp(self, tmp_path):
        agent = _agent(working_dir=str(tmp_path))
        assert "Successfully wrote" in write_tool(
            agent, "sample.py", "def alpha():\n    return 1\n"
        )
        assert "sample.py" in list_tool(agent)
        diff = edit_tool(agent, "sample.py", "return 1", "return 2")
        assert "-    return 1" in diff and "+    return 2" in diff

        page = read_tool(agent, "sample.py", offset=1, limit=2)
        assert "1| def alpha():" in page and "2|     return 2" in page

        symbols = lsp_tool(agent, "symbols", "sample.py")
        assert "def alpha" in symbols
        assert "No diagnostics" in lsp_tool(
            agent, "diagnostics", "sample.py"
        )

        # Apply unified diff via patch_tool.
        diff_patch = (
            "--- a/sample.py\n"
            "+++ b/sample.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def alpha():\n"
            "-    return 2\n"
            "+    return 3\n"
        )
        assert "Successfully applied" in patch_tool(agent, diff_patch)
        assert "return 3" in read_tool(agent, "sample.py")

    def test_glob_skips_ignored_dirs_and_bash_uses_working_dir(
        self, tmp_path
    ):
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "ignored.py").write_text("x")
        (tmp_path / "keep.py").write_text("x")
        agent = _agent(working_dir=str(tmp_path))

        found = glob_tool(agent, "*.py")
        assert "keep.py" in found and "ignored.py" not in found
        assert tmp_path.name in bash_tool(agent, "pwd")

    def test_question_and_skill_tools(self):
        agent = _agent()
        assert "Clarify?" in question_tool(
            agent, "Clarify?", options=["A", "B"]
        )
        assert "no skills" in skill_tool(agent).lower()


class TestDirectLoopParallelAndSubagents:
    def test_direct_loop_stops_naturally_and_tracks_todos(
        self, monkeypatch, tmp_path
    ):
        (tmp_path / "AGENTS.md").write_text("Follow repo rules.")
        events = []
        agent = _agent(
            working_dir=str(tmp_path),
            event_callback=events.append,
        )
        seen = _script(
            agent,
            monkeypatch,
            [
                [
                    _call(
                        "todowrite",
                        cid="c1",
                        todos=[
                            {
                                "id": "1",
                                "content": "Inspect",
                                "status": "completed",
                            }
                        ],
                    ),
                    _call("todoread", cid="c2"),
                ],
                "All finished directly.",
            ],
        )

        out = agent.run("Say hello")
        assert "All finished directly." in str(out)
        assert len(seen) == 2
        assert any("Follow repo rules." in str(m) for m in seen[0])
        assert any(
            isinstance(e, AgentEvent) and e.kind == "todo_update"
            for e in events
        )

    def test_parallel_read_only_dispatch(self, monkeypatch, tmp_path):
        for name in ("a.txt", "b.txt"):
            (tmp_path / name).write_text(name)
        agent = _agent(working_dir=str(tmp_path))
        active = {"now": 0, "max": 0}
        lock = threading.Lock()
        real_read = read_tool

        def slow_read(ag, file_path, **kw):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            time.sleep(0.05)
            with lock:
                active["now"] -= 1
            return real_read(ag, file_path, **kw)

        monkeypatch.setattr(
            "swarms.agents.autonomous_loop.read_tool", slow_read
        )
        _script(
            agent,
            monkeypatch,
            [
                [
                    _call("read", cid="c1", file_path="a.txt"),
                    _call("read", cid="c2", file_path="b.txt"),
                ],
                "Read both.",
            ],
        )

        agent.run("read both")
        assert active["max"] >= 2

    def test_subagent_tool_profiles(self, tmp_path):
        agent = _agent(working_dir=str(tmp_path))
        msg = create_sub_agent_tool(
            agent,
            [
                {
                    "agent_name": "Explorer",
                    "agent_description": "Reads files",
                    "tool_profile": "readonly",
                }
            ],
        )
        assert "Explorer" in msg
        sub = next(iter(agent.sub_agents.values()))["agent"]
        assert "read" in sub.selected_tools
        assert "bash" not in sub.selected_tools


class TestPermissionsHooksCompactionAndSessions:
    def test_permission_denial_and_post_hook(
        self, monkeypatch, tmp_path
    ):
        (tmp_path / "f.txt").write_text("hello")
        agent = _agent(
            working_dir=str(tmp_path),
            selected_tools="all",
            permission_handler=lambda name, args: (
                "deny" if name == "bash" else "allow"
            ),
            hooks={
                "post_tool_use": lambda name, args, res: (
                    "[hook: ok]" if name == "read" else None
                )
            },
        )
        _script(
            agent,
            monkeypatch,
            [
                [
                    _call("bash", cid="c1", command="echo hi"),
                    _call("read", cid="c2", file_path="f.txt"),
                ],
                "Done.",
            ],
        )

        agent.run("test hooks")
        msgs = agent.autonomous_loop._transcript.to_messages()
        tool_texts = [
            m["content"] for m in msgs if m.get("role") == "tool"
        ]
        assert any("Permission denied" in t for t in tool_texts)
        assert any("[hook: ok]" in t for t in tool_texts)

    def test_tier1_prune_tool_outputs(self):
        cc = ContextCompressor()
        msgs = [
            {
                "role": "tool",
                "tool_call_id": "1",
                "content": "x" * 1000,
            },
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
        assert cc.prune_tool_outputs(
            msgs, keep_recent=4, max_chars=500
        )
        assert "pruned 1000 chars" in msgs[0]["content"]

    def test_jsonl_session_resumes_without_duplicating_context(
        self, monkeypatch, tmp_path
    ):
        (tmp_path / "AGENTS.md").write_text("Project instructions.")
        session = tmp_path / "session.jsonl"

        first = _agent(
            working_dir=str(tmp_path), session_path=str(session)
        )
        _script(first, monkeypatch, ["First answer."])
        first.run("First question.")
        assert session.exists()

        second = _agent(
            working_dir=str(tmp_path), session_path=str(session)
        )
        seen = _script(second, monkeypatch, ["Second answer."])
        second.run("Follow-up question.")

        contents = [str(m.get("content", "")) for m in seen[0]]
        assert (
            sum("Project instructions." in c for c in contents) == 1
        )
        assert any("First answer." in c for c in contents)
        assert any("Follow-up question." in c for c in contents)

    def test_session_keeps_every_message_after_compaction(
        self, monkeypatch, tmp_path
    ):
        session = tmp_path / "session.jsonl"
        agent = _agent(
            working_dir=str(tmp_path), session_path=str(session)
        )
        seen = _script(agent, monkeypatch, ["one", "two", "three"])
        agent.run("first")

        summaries = iter(["the summary"])
        agent._context_compressor = SimpleNamespace(
            maybe_compress=lambda _: next(summaries, None)
        )
        agent.run("second")
        agent.run("third")

        saved = session.read_text()
        for text in ("first", "one", "second", "two", "third"):
            assert f'"{text}"' in saved
        contents = [m["content"] for m in seen[-1]]
        assert "the summary" in contents[0]
        assert contents[1:] == ["two", "third"]

    @pytest.mark.parametrize("obeys", [True, False])
    def test_the_last_turn_is_an_answer_not_a_tool_result(
        self, monkeypatch, tmp_path, obeys
    ):
        agent = _agent(
            working_dir=str(tmp_path),
            max_subtask_iterations=5,
            output_type="final",
            session_path=str(tmp_path / "session.jsonl"),
        )
        choices, notes, events = [], [], []
        agent.event_callback = events.append

        def fake(**kwargs):
            choices.append(agent.llm.tool_choice)
            marked = [
                message["content"]
                for message in kwargs["messages"]
                if message.get(TASK_TURN_KEY)
            ]
            assert marked == ["Look around."]
            notes.append(str(kwargs["messages"][-1]["content"]))
            if obeys and choices[-1] == "none":
                return "Found nothing so far."
            return [_call("list", cid=f"c{len(choices)}")]

        monkeypatch.setattr(agent, "call_llm", fake)
        output = agent.run("Look around.", img="chart.png")

        notice = "[Turn limit of 5 reached, so the task may be unfinished.]"
        assert output == (
            f"Found nothing so far.\n\n{notice}" if obeys else notice
        )
        assert choices == ["auto"] * 4 + ["none"]
        assert agent.llm.tool_choice == "auto"
        assert ["turns left" in note for note in notes] == [
            False,
            False,
            False,
            True,
            False,
        ]
        assert "last turn" in notes[-1]
        assert events[-1].data["limit_reached"] is True
        saved = (tmp_path / "session.jsonl").read_text()
        assert TASK_TURN_KEY not in saved
        assert "last turn" not in saved
        assert "turns left" not in saved
        assert "Turn limit of 5 reached" in saved

    @pytest.mark.parametrize("streamed", [True, False])
    def test_the_terminal_shows_the_limit_once(
        self, monkeypatch, capsys, streamed
    ):
        agent = _agent(print_on=True, max_subtask_iterations=1)
        _script(agent, monkeypatch, ["Partial."])
        callback = (lambda token: None) if streamed else None
        agent.run("question", streaming_callback=callback)
        shown = " ".join(capsys.readouterr().out.split())
        assert shown.count("may be unfinished") == 1

    def test_an_image_stays_in_place_after_compaction(
        self, monkeypatch, tmp_path
    ):
        session = tmp_path / "session.jsonl"
        agent = _agent(
            session_path=str(session), max_subtask_iterations=5
        )
        summaries = iter([None, "the summary"])
        agent._context_compressor = SimpleNamespace(
            maybe_compress=lambda _: next(summaries, None)
        )
        seen = _script(
            agent, monkeypatch, [[_call("todoread")]] * 4 + ["ok"]
        )
        agent.run("Look.", img="chart.png")

        marked = [
            [m["content"] for m in request if m.get(TASK_TURN_KEY)]
            for request in seen
        ]
        assert marked[0] == ["Look."]
        assert all(
            len(row) == 1 and "the summary" in row[0]
            for row in marked[1:]
        )
        assert TASK_TURN_KEY not in session.read_text()

    def test_final_reply_is_printed(self, monkeypatch, capsys):
        agent = _agent(print_on=True)
        _script(agent, monkeypatch, ["The final reply."])

        agent.run("question")

        assert "The final reply." in capsys.readouterr().out
