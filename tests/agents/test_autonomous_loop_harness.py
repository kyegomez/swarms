import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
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
    webfetch_tool,
    write_tool,
)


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

    def test_list_keeps_a_folder_with_a_dangling_link(self, tmp_path):
        (tmp_path / "real.txt").write_text("x" * 1000)
        dangling = tmp_path / "dangling"
        try:
            (tmp_path / "link").symlink_to("real.txt")
            dangling.symlink_to("missing")
        except OSError:
            pytest.skip("this system refuses to create symlinks")

        listing = list_tool(_agent(working_dir=str(tmp_path)))
        size = dangling.lstat().st_size
        assert f"FILE {'dangling':50} {size:>10} bytes" in listing
        assert listing.count("1000 bytes") == 2

    def test_webfetch_keeps_code_and_links(self):
        code = "def f(a, b):\n    if a < b and b > 0:\n        return 1\n"
        page = (
            "<title>Docs</title><style>p {}</style>\n<p>Read\n the "
            '<a href="/guide">gu<b>ide</b></a>, or <a href="#x">skip</a>'
            "</p><pre>if a &lt; b:\n    go()</pre><script>x()</script>"
            "<table><tr><td>k</td><td>v</td></tr></table>"
        )

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                plain = self.path == "/code.py"
                self.send_response(200)
                kind = "plain" if plain else "html"
                self.send_header("Content-Type", f"text/{kind}")
                self.end_headers()
                self.wfile.write((code if plain else page).encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(
                target=server.serve_forever, daemon=True
            ).start()
            site = f"http://127.0.0.1:{server.server_port}"
            agent = _agent()
            assert webfetch_tool(agent, f"{site}/code.py") == code
            assert webfetch_tool(agent, f"{site}/page") == (
                f"Docs\nRead the guide ({site}/guide), or skip\n"
                "if a < b:\n    go()\nk v"
            )
            server.shutdown()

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

    def test_edit_keeps_the_files_line_endings(self, tmp_path):
        agent = _agent(working_dir=str(tmp_path))
        path = tmp_path / "notes.txt"
        crlf = b"a\r\nb\r\na\r\n\r\nb\r\n"
        mostly_lf = b"a\r\nb\rc\nd\ne\n"

        for before, old, new, after in (
            (crlf, "a\nb", "A\nB", b"A\r\nB\r\na\r\n\r\nb\r\n"),
            (crlf, "a\n\nb", "\\1\nx", b"a\r\nb\r\n\\1\r\nx\r\n"),
            (b"a\nb(\n", "b(", "B\r\nx", b"a\nB\nx\n"),
            (mostly_lf, "d", "d\nx", b"a\r\nb\rc\nd\nx\ne\n"),
            (mostly_lf, "b\nc", "x", b"a\r\nx\nd\ne\n"),
        ):
            path.write_bytes(before)
            result = edit_tool(agent, "notes.txt", old, new)
            assert path.read_bytes() == after
            assert "\r" not in result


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

    @pytest.mark.parametrize("still_streaming", [True, False])
    def test_closing_arun_stream_stops_the_loop(
        self, monkeypatch, tmp_path, still_streaming
    ):
        agent = _agent(working_dir=str(tmp_path))
        reader_left = threading.Event()
        calls = []

        def fake(*args, streaming_callback, **kwargs):
            calls.append(1)
            streaming_callback("working")
            reader_left.wait(5)
            if still_streaming:
                streaming_callback("more")
            return [_call("write", file_path="a.txt", content="x")]

        monkeypatch.setattr(agent, "call_llm", fake)

        async def read_one_token():
            tokens = agent.arun_stream("task")
            await anext(tokens)
            await tokens.aclose()
            reader_left.set()

        # asyncio.run returns once the loop's worker thread is done.
        asyncio.run(read_one_token())

        assert len(calls) == 1
        assert not (tmp_path / "a.txt").exists()

    @pytest.mark.parametrize("use_async", [False, True])
    def test_imgs_reach_every_model_call(
        self, monkeypatch, tmp_path, use_async
    ):
        agent = _agent(working_dir=str(tmp_path))
        sent = []

        def fake(*args, imgs=None, **kwargs):
            sent.append(imgs)
            return [_call("list")] if len(sent) == 1 else "done"

        monkeypatch.setattr(agent, "call_llm", fake)
        images = ["a.png", "b.png"]

        if use_async:
            asyncio.run(agent.arun("describe", imgs=images))
        else:
            agent.run("describe", imgs=images)

        assert sent == [images, images]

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

    def test_calls_without_an_id_or_type_reach_the_model(
        self, monkeypatch, tmp_path
    ):
        def get_weather(city: str) -> str:
            """Get the weather of a city."""
            return f"sunny in {city}"

        (tmp_path / "a.txt").write_text("file text")
        agent = _agent(working_dir=str(tmp_path), tools=[get_weather])
        calls = [
            _call("read", file_path="a.txt"),
            _call("get_weather", city="Rome"),
        ]
        # The shape the client returns when an MCP server is attached.
        bare = [{"function": call["function"]} for call in calls]
        seen = _script(agent, monkeypatch, [bare, "done"])

        agent.run("task")

        results = [
            m["content"] for m in seen[1] if m["role"] == "tool"
        ]
        assert "file text" in results[0]
        assert "sunny in Rome" in results[1]

    def test_mcp_output_reaches_the_model(self, monkeypatch):
        agent = _agent()
        schema = {
            "type": "function",
            "function": {"name": "get_code"},
        }
        agent.__dict__["mcp_manager"] = SimpleNamespace(
            enabled=True,
            get_tools=lambda *args, **kwargs: [schema],
            execute_tool_calls=lambda *args, **kwargs: [
                {"result": "CODE-7741"}
            ],
        )
        side_calls = []
        monkeypatch.setattr(
            agent.llm_manager,
            "run_side_call",
            lambda *args, **kwargs: side_calls.append(args),
        )
        seen = _script(
            agent, monkeypatch, [[_call("get_code")], "done"]
        )

        agent.run("task")

        assert "CODE-7741" in seen[1][-1]["content"]
        assert not side_calls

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

    def test_tier1_shortens_loop_results_once_filling_up(
        self, monkeypatch
    ):
        def report() -> str:
            """Return a long report."""
            return "row " * 500

        for context_length, options, shortened in (
            (10000, {}, 2),
            (128000, {}, 0),
            (10000, {"tool_prune_threshold": 1.0}, 0),
        ):
            agent = _agent(
                context_compression=True,
                context_length=context_length,
                tools=[report],
                **options,
            )
            calls = [[_call("report", cid=f"c{n}")] for n in range(6)]
            seen = _script(agent, monkeypatch, [*calls, "Done."])
            agent.run("Read the reports.")
            results = [
                "pruned" in m["content"]
                for m in seen[-1]
                if m["role"] == "tool"
            ]
            assert results == [n < shortened for n in range(6)]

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

    def test_autosave_writes_during_and_after_a_run(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
        agent = _agent(autosave=True)
        loops_saved = []

        def saved(name):
            return json.loads(next(tmp_path.rglob(name)).read_text())

        def fake(*args, **kwargs):
            metadata = saved("config.json")["_autosave_metadata"]
            loops_saved.append(metadata["loop_count"])
            if len(loops_saved) == 1:
                return [_call("todoread")]
            return "final reply"

        monkeypatch.setattr(agent, "call_llm", fake)
        agent.run("the task")

        assert loops_saved == [0, 1]
        history = str(saved("*_state.json")["short_memory"])
        assert "the task" in history and "final reply" in history

    def test_final_reply_is_printed(self, monkeypatch, capsys):
        agent = _agent(print_on=True)
        _script(agent, monkeypatch, ["The final reply."])

        agent.run("question")

        assert "The final reply." in capsys.readouterr().out
