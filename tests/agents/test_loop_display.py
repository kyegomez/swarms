import json
import os
import sys
import threading

import pytest
from rich.console import Console

from swarms import Agent
from swarms.agents.code_screen import CodeScreen, InputBox
from swarms.agents.loop_display import (
    clean,
    parse_diff,
    split_finished,
    tool_view,
)

DIFF = (
    "--- a/app.py\n+++ b/app.py\n@@ -4,2 +4,3 @@\n"
    " keep\n--- gone\n+new\n+++ more\n"
)


def _call(name, cid, **arguments):
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _draw(view):
    console = Console(width=80)
    with console.capture() as captured:
        console.print(view)
    return captured.get()


@pytest.mark.parametrize(
    "name, arguments, result, shown, hidden",
    [
        (
            "read",
            {"file_path": "/work/a.py"},
            "Error = 1\ntwo",
            ["→ Read a.py  2 lines"],
            ["/work", "┃"],
        ),
        (
            "grep",
            {"pattern": "x", "path": "src"},
            "(no matches found)",
            ['Grep "x" in src  no matches'],
            [],
        ),
        (
            "edit",
            {"file_path": "app.py"},
            f"Successfully edited app.py:\n{DIFF}",
            ["┃ ← Edit app.py", "5 - -- gone", "5 + new"],
            ["@@", "Successfully"],
        ),
        (
            "edit",
            {"file_path": "app.py"},
            "Error: old_string not found",
            ["Edit app.py", "Error: old_string not found"],
            [],
        ),
        (
            "bash",
            {"command": "pytest"},
            "Command exited with code 1\nstdout:\n"
            + "\n".join(f"row {i}" for i in range(12)),
            ["$ pytest", "2 earlier lines", "row 11"],
            ["row 1\n", "stdout:"],
        ),
        (
            "price",
            {"ticker": "ABC"},
            "Function 'price' result:\n$12",
            ["⚙ price ticker=ABC  $12"],
            ["Function"],
        ),
    ],
)
def test_tool_view(name, arguments, result, shown, hidden):
    drawn = _draw(tool_view(name, arguments, result, root="/work"))

    for text in shown:
        assert text in drawn
    for text in hidden:
        assert text not in drawn


def test_diff_lines_that_look_like_file_headers_are_counted():
    (change,) = parse_diff(DIFF)

    assert (change.path, change.added, change.removed) == (
        "app.py",
        2,
        1,
    )


def test_tool_output_cannot_control_the_terminal():
    assert clean("a\x1b[2J\x1b]0;title\x07\rb\tc") == "ab  c"


@pytest.mark.parametrize(
    "text, finished",
    [
        ("One.\n\nTwo", "One.\n\n"),
        ("One.\n\n", ""),
        ("- a\n\n  still a", ""),
        ("```\nx\n\ny", ""),
        ("```\nx\n\ny\n```\n\nEnd", "```\nx\n\ny\n```\n\n"),
    ],
)
def test_streamed_text_is_split_between_blocks(text, finished):
    assert split_finished(text) == (finished, text[len(finished) :])


@pytest.mark.parametrize("print_on", [True, False])
def test_auto_run_shows_tools_sub_agents_and_the_reply(
    monkeypatch, tmp_path, capsys, print_on
):
    def price(ticker: str) -> str:
        """Get a price.

        Args:
            ticker: The ticker.

        Returns:
            str: The price.
        """
        return "$12"

    (tmp_path / "a.txt").write_text("one\ntwo\n")
    events = []
    agent = Agent(
        agent_name="Lead",
        model_name="gpt-5.4-mini",
        max_loops="auto",
        tools=[price],
        working_dir=str(tmp_path),
        print_on=print_on,
        event_callback=events.append,
    )
    spec = {
        "agent_name": "Scout",
        "agent_description": "reads",
        "tool_profile": "readonly",
    }
    lead = [
        lambda: [_call("price", "1", ticker="ABC")],
        lambda: [_call("create_sub_agent", "2", agents=[spec])],
        lambda: [
            _call(
                "assign_task",
                "3",
                assignments=[
                    {"agent_id": next(iter(agent.sub_agents))}
                    | {"task": "look"}
                ],
            )
        ],
        lambda: "All **done**.",
    ]
    scout = [
        lambda: [_call("read", "4", file_path="a.txt")],
        lambda: "read it",
    ]
    monkeypatch.setattr(
        Agent,
        "call_llm",
        lambda self, *a, **k: (lead if self is agent else scout).pop(
            0
        )(),
    )

    agent.run("go")

    printed = capsys.readouterr().out
    for text in (
        "⚙ price ticker=ABC  $12",
        "◆ Create agent Scout",
        "◆ Scout  → Read a.txt  2 lines",
        "All done.",
        "▣ Lead · gpt-5.4-mini",
    ):
        assert (text in printed) is print_on
    assert "Function Call" not in printed
    assert agent.print_on is print_on

    ended = [e.data for e in events if e.kind == "tool_end"]
    assert ended[0]["name"] == "price"
    assert ended[0]["arguments"] == {"ticker": "ABC"}
    assert "$12" in ended[0]["result"]


def test_input_box_edits_at_the_cursor():
    box = InputBox()
    box.insert("one two")
    for key in ("\x17", "\x01", "\x1b[C", "\x1b[3~", "\x05", "\x7f"):
        box.press(key)

    assert (box.text, box.cursor) == ("oe", 2)


@pytest.mark.skipif(
    sys.platform == "win32", reason="needs a Unix terminal"
)
def test_code_screen_reads_keys_draws_and_restores_the_terminal(
    monkeypatch, tmp_path
):
    import fcntl
    import struct
    import termios

    agent = Agent(
        agent_name="Coder",
        model_name="gpt-5.4-mini",
        max_loops="auto",
        working_dir=str(tmp_path),
    )
    master, slave = os.openpty()
    size = struct.pack("HHHH", 30, 120, 0, 0)
    fcntl.ioctl(slave, termios.TIOCSWINSZ, size)
    before = termios.tcgetattr(slave)
    terminal = os.fdopen(slave, "r+b", buffering=0)
    monkeypatch.setattr(sys, "stdin", terminal)
    monkeypatch.setattr(
        sys,
        "stdout",
        open(os.dup(slave), "w", encoding="utf-8"),
    )
    screen = CodeScreen(agent, version="v1")
    drawn = []

    def drain():
        while True:
            try:
                drawn.append(os.read(master, 65536))
            except OSError:
                return
            if not drawn[-1]:
                return

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    with screen:
        os.write(master, b"\x1b[200~two\nlines\x1b[201~!\r")
        assert screen.read_message() == "two\nlines!"

        screen.on_event(
            "tool_end",
            {
                "name": "write",
                "arguments": {"file_path": "a.py", "content": "x\n"},
                "failed": False,
                "result": "Successfully wrote file: a.py",
            },
        )
        os.write(master, b"exit\r")
        assert screen.read_message() is None
        assert screen.crash is None

    assert screen.changed == {"a.py": (1, 0)}
    assert termios.tcgetattr(slave)[:4] == before[:4]

    sys.stdout.close()
    terminal.close()
    reader.join(timeout=2)
    os.close(master)
    shown = b"".join(drawn).decode("utf-8", "ignore")
    assert shown.startswith("\x1b[?1049h")
    assert shown.rstrip().endswith("\x1b[?1049l")
