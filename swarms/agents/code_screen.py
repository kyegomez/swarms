import codecs
import io
import os
import queue
import re
import signal
import sys
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Callable, Dict, List, Optional, Tuple

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.segment import Segments
from rich.style import Style
from rich.table import Table
from rich.text import Text

from swarms.agents.auto_chat_agent import EXIT_COMMANDS
from swarms.agents.loop_display import (
    ACCENT,
    DONE,
    FAILED,
    FAINT,
    LEFT_BAR,
    MUTED,
    RAISED,
    SURFACE,
    TEXT,
    LoopDisplay,
    block,
    clean,
    file_changes,
    has_failed,
    one_line,
    todo_rows,
)
from swarms.utils.formatter import formatter

try:
    import termios
except ImportError:
    # Windows has no termios, so it gets the inline view.
    termios = None

BACKGROUND = "#0d0d0f"
SIDEBAR_WIDTH = 34
MIN_WIDTH_WITH_SIDEBAR = 100
MIN_SIZE = (50, 16)
MAX_INPUT_ROWS = 6
QUIT_AGAIN_SECONDS = 2.0

# Alternate screen, hidden cursor, no wrapping, wheel as arrows, bracketed paste.
ENTER_SCREEN = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?1007h\x1b[?2004h"
LEAVE_SCREEN = "\x1b[?2004l\x1b[?1007l\x1b[?7h\x1b[?25h\x1b[?1049l"

_KEY = re.compile(
    r"\x1b\[200~(?P<paste>.*?)\x1b\[201~"
    r"|(?P<key>\x1b\[[0-9;]*[A-Za-z~]|\x1bO[A-Z]|\x1b[^\[O]|\x1b)"
    r"|(?P<char>.)",
    re.S,
)
_PARTIAL_KEY = re.compile(r"\x1b(\[[0-9;]*|O)$")


def can_show_screen() -> bool:
    """Tell whether the full-screen view works in this terminal.

    Returns:
        bool: False when input or output is piped, on Windows, and in
            very small or very basic terminals.
    """
    if termios is None or os.environ.get("TERM") in (None, "dumb"):
        return False
    try:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return False
        columns, rows = os.get_terminal_size(sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        return False
    return columns >= MIN_SIZE[0] and rows >= MIN_SIZE[1]


class InputBox:
    """The text being typed and the cursor inside it."""

    def __init__(self) -> None:
        self.text = ""
        self.cursor = 0

    def insert(self, text: str) -> None:
        """Add text at the cursor.

        Args:
            text: What was typed or pasted.
        """
        text = clean(text.replace("\r\n", "\n").replace("\r", "\n"))
        self.text = (
            self.text[: self.cursor] + text + self.text[self.cursor :]
        )
        self.cursor += len(text)

    def _cut(self, start: int, end: int) -> None:
        """Delete a range and leave the cursor at its start."""
        self.text = self.text[:start] + self.text[end:]
        self.cursor = start

    def press(self, key: str) -> None:
        """Apply an editing key.

        Args:
            key: The characters the terminal sent for the key.
        """
        before = self.text[: self.cursor]
        line_start = before.rfind("\n") + 1
        line_end = self.text.find("\n", self.cursor)
        line_end = len(self.text) if line_end < 0 else line_end

        if key in ("\x7f", "\x08"):
            self._cut(max(0, self.cursor - 1), self.cursor)
        elif key == "\x1b[3~":
            self._cut(self.cursor, self.cursor + 1)
        elif key == "\x15":
            self._cut(line_start, self.cursor)
        elif key in ("\x17", "\x1b\x7f"):
            kept = re.sub(r"\S*\s*$", "", before)
            self._cut(len(kept), self.cursor)
        elif key == "\x1b[D":
            self.cursor = max(0, self.cursor - 1)
        elif key == "\x1b[C":
            self.cursor = min(len(self.text), self.cursor + 1)
        elif key in ("\x01", "\x1b[H", "\x1bOH"):
            self.cursor = line_start
        elif key in ("\x05", "\x1b[F", "\x1bOF"):
            self.cursor = line_end

    def take(self) -> str:
        """Empty the box.

        Returns:
            str: What it held.
        """
        text, self.text, self.cursor = self.text, "", 0
        return text


class _Notes(io.TextIOBase):
    """Stands in for stderr and shows its lines in the transcript.

    Args:
        show: Called with each complete line.
    """

    def __init__(self, show: Callable[[str], None]):
        self._show = show
        self._rest = ""

    def write(self, text: str) -> int:
        """Show the complete lines and keep the rest for later."""
        *lines, self._rest = (self._rest + text).split("\n")
        for line in filter(str.strip, lines):
            self._show(line)
        return len(text)


class CodeScreen(LoopDisplay):
    """A full-screen view of a coding session.

    The conversation scrolls on the left, a sidebar shows the state of
    the session, and the input box stays at the bottom. The agent runs
    on the main thread, so Ctrl+C stops it as usual. Drawing and typing
    happen on a second thread.

    Args:
        agent: The agent to talk to.
        effort: The reasoning effort shown under the input box.
        version: The Swarms version shown in the sidebar.
        branch: The git branch shown in the sidebar.
    """

    def __init__(
        self,
        agent: Any,
        effort: Optional[str] = None,
        version: str = "",
        branch: str = "",
    ):
        super().__init__(agent, label="Code")
        self.effort = effort
        self.version = version
        self.branch = branch
        self.title = "New session"
        self.box = InputBox()
        self.todos: List[Dict[str, str]] = []
        self.changed: Dict[str, Tuple[int, int]] = {}
        self.hint = ""
        self._hint_until = 0.0
        self._messages: "queue.Queue[Optional[str]]" = queue.Queue()
        self._answers: "queue.Queue[str]" = queue.Queue()
        self._asking = False
        self._entries: List[Tuple[RenderableType, bool]] = []
        self._lines: List[str] = []
        self._drawn_entries = 0
        self._size = (0, 0)
        self._rows: List[str] = []
        self._page = 1
        self._total = 0
        # The first visible line while scrolled up. None follows the end.
        self._top: Optional[int] = None
        self._keys = ""
        self._changed_at = 0
        self._closing = threading.Event()
        self.crash: Optional[BaseException] = None

    def __enter__(self) -> "CodeScreen":
        """Take over the terminal and start drawing."""
        self._out = sys.stdout
        self._input_fd = sys.stdin.fileno()
        self._console = Console(
            file=io.StringIO(),
            force_terminal=True,
            color_system=formatter.console.color_system,
            highlight=False,
            legacy_windows=False,
        )
        self._saved_mode = termios.tcgetattr(self._input_fd)
        self._set_input_mode()
        self._write(ENTER_SCREEN)

        self._redirects = [
            redirect_stdout(io.StringIO()),
            redirect_stderr(_Notes(self.note)),
        ]
        for redirect in self._redirects:
            redirect.__enter__()
        self._thread = threading.Thread(
            target=self._keep_drawing, daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Give the terminal back as it was."""
        self._closing.set()
        self._thread.join(timeout=2)
        for redirect in reversed(self._redirects):
            redirect.__exit__(None, None, None)
        self._write(LEAVE_SCREEN)
        termios.tcsetattr(
            self._input_fd, termios.TCSAFLUSH, self._saved_mode
        )

    def _set_input_mode(self) -> None:
        """Read keys one by one, keeping Ctrl+C as an interrupt."""
        mode = termios.tcgetattr(self._input_fd)
        mode[0] &= ~(termios.ICRNL | termios.IXON)
        mode[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN)
        # Ctrl+Z would leave the shell on the alternate screen.
        mode[6][termios.VSUSP] = os.fpathconf(
            self._input_fd, "PC_VDISABLE"
        ).to_bytes(1, "big", signed=False)
        mode[6][termios.VMIN], mode[6][termios.VTIME] = 1, 0
        termios.tcsetattr(self._input_fd, termios.TCSANOW, mode)

    def _write(self, text: str) -> None:
        """Send text to the real terminal."""
        self._out.write(text)
        self._out.flush()

    # What the session shows. Called from the agent's thread.

    def _start_live(self) -> None:
        """Do nothing: the status line is part of the screen."""

    def add(self, view: RenderableType, tight: bool = False) -> None:
        """Add a finished part to the conversation.

        Args:
            view: What to show.
            tight: Leave no blank line after an earlier tight part.
        """
        self._entries.append((view, tight))
        self._changed_at += 1

    def note(self, text: str, color: str = FAINT) -> None:
        """Add a plain line to the conversation.

        Args:
            text: The line.
            color: Its color.
        """
        self.add(Text(f"  {clean(text)}", style=color), tight=True)

    def show_error(self, text: str) -> None:
        """Add an error to the conversation.

        Args:
            text: What went wrong.
        """
        self.add(block(Text(clean(text), style=FAILED), bar=FAILED))

    def show_message(self, text: str) -> None:
        """Add the user's message to the conversation.

        Args:
            text: The message.
        """
        if self.title == "New session":
            self.title = one_line(text, SIDEBAR_WIDTH * 2)
        self.add(block(Text(clean(text)), bar=ACCENT))

    def show_todos(self, todos: List[Dict[str, str]]) -> None:
        """Update the to-do list in the sidebar.

        Args:
            todos: Items with a content and a status.
        """
        self.todos = todos
        if self._size[0] < MIN_WIDTH_WITH_SIDEBAR:
            super().show_todos(todos)

    def on_event(self, kind: str, data: Dict[str, Any]) -> None:
        """Show an event and keep the sidebar up to date.

        Args:
            kind: The event's type, as in AgentEvent.
            data: The event's payload.
        """
        super().on_event(kind, data)
        if kind == "turn_start":
            self.count_context()
        if kind == "tool_end" and not has_failed(
            data["name"], data["result"], data["failed"]
        ):
            for change in file_changes(
                data["name"], data["arguments"], data["result"]
            ):
                path = change.path
                if path.startswith(self.root + os.sep):
                    path = os.path.relpath(path, self.root)
                added, removed = self.changed.get(path, (0, 0))
                self.changed[path] = (
                    added + change.added,
                    removed + change.removed,
                )

    def read_message(self) -> Optional[str]:
        """Wait for the user's next message.

        Returns:
            Optional[str]: The message, or None to end the session.
        """
        quit_until = 0.0
        while True:
            try:
                return self._messages.get()
            except KeyboardInterrupt:
                if self.crash is not None:
                    raise self.crash
                if self.box.text:
                    self.box.take()
                elif time.time() < quit_until:
                    return None
                else:
                    quit_until = time.time() + QUIT_AGAIN_SECONDS
                    self._show_hint("Press ctrl+c again to quit")

    def ask(self, question: str) -> str:
        """Ask the user a question and wait for the answer.

        Args:
            question: The question, with any numbered options.

        Returns:
            str: What the user typed.
        """
        self.add(block(Text(clean(question)), bar=ACCENT))
        self.status = "Waiting for your answer"
        self._asking = True
        try:
            answer = self._answers.get()
        finally:
            self._asking = False
        self.add(block(Text(clean(answer)), bar=ACCENT))
        return answer

    # Typing and drawing. Called from the screen's own thread.

    def _show_hint(self, text: str) -> None:
        """Show a short message in the bottom line for a moment."""
        self.hint = text
        self._hint_until = time.time() + QUIT_AGAIN_SECONDS

    def _keep_drawing(self) -> None:
        """Handle keys and redraw until the screen closes."""
        import select

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        drawn = None
        try:
            while not self._closing.is_set():
                ready, _, _ = select.select(
                    [self._input_fd], [], [], 0.05
                )
                if ready:
                    typed = os.read(self._input_fd, 65536)
                    if not typed:
                        self._messages.put(None)
                        return
                    self.type(decoder.decode(typed))
                state = self._state()
                if state != drawn:
                    self._draw()
                    drawn = state
        except Exception as error:
            # The main thread waits for keys that would never come.
            self.crash = error
            os.kill(os.getpid(), signal.SIGINT)

    def _state(self) -> tuple:
        """Everything a redraw depends on."""
        if self.hint and time.time() > self._hint_until:
            self.hint = ""
        return (
            os.get_terminal_size(self._out.fileno()),
            self._changed_at,
            len(self.pending),
            self.status,
            self.running and int(time.time() * 10),
            (self.box.text, self.box.cursor),
            self._top,
            self._asking,
            self.hint,
            self.context_tokens,
            self._messages.qsize(),
            id(self.todos),
        )

    def type(self, text: str) -> None:
        """Handle what the terminal sent.

        Args:
            text: Typed characters, special keys and pasted text.
        """
        self._keys += text
        start = self._keys.rfind("\x1b[200~")
        unfinished = _PARTIAL_KEY.search(self._keys)
        if start >= 0 and "\x1b[201~" not in self._keys[start:]:
            cut = start
        else:
            cut = unfinished.start() if unfinished else None
        ready = self._keys[:cut]
        self._keys = "" if cut is None else self._keys[cut:]

        for match in _KEY.finditer(ready):
            if match["paste"] is not None:
                self.box.insert(match["paste"])
            else:
                self._press(match["key"] or match["char"])

    def _press(self, key: str) -> None:
        """Handle one key."""
        if key == "\r":
            self._submit()
        elif key in ("\n", "\x1b\r"):
            self.box.insert("\n")
        elif key == "\x04" and not self.box.text:
            self._quit()
        elif key in ("\x1b[A", "\x1bOA"):
            self._scroll(-1)
        elif key in ("\x1b[B", "\x1bOB"):
            self._scroll(1)
        elif key == "\x1b[5~":
            self._scroll(-self._page)
        elif key == "\x1b[6~":
            self._scroll(self._page)
        elif key.isprintable() or key == "\t":
            self.box.insert(key)
        else:
            self.box.press(key.replace("\x1bO", "\x1b["))

    def _submit(self) -> None:
        """Send the typed text to the agent, or answer its question."""
        text = self.box.take().strip()
        if not text:
            return
        self._top = None
        if self._asking:
            self._answers.put(text)
        elif text.lower() in EXIT_COMMANDS:
            self._quit()
        else:
            self._messages.put(text)

    def _quit(self) -> None:
        """End the session, stopping a reply in progress."""
        while not self._messages.empty():
            self._messages.get_nowait()
        self._messages.put(None)
        if self.running:
            os.kill(os.getpid(), signal.SIGINT)

    def _scroll(self, lines: int) -> None:
        """Move the conversation, following it again at the end."""
        last_top = max(0, self._total - self._page)
        top = last_top if self._top is None else self._top
        top = max(0, top + lines)
        self._top = None if top >= last_top else top

    def _render(
        self,
        view: RenderableType,
        width: int,
        color: str = BACKGROUND,
    ) -> List[str]:
        """Draw something as terminal lines of an exact width."""
        console = self._console
        lines = console.render_lines(
            view,
            console.options.update(width=width, height=None),
            style=Style.parse(f"{TEXT} on {color}"),
        )
        rows = []
        for line in lines:
            with console.capture() as captured:
                console.print(Segments(line), end="")
            rows.append(captured.get())
        return rows

    def _collect_lines(self, width: int) -> List[str]:
        """Draw entries added since the last frame.

        Returns:
            List[str]: The finished lines and the text being written.
        """
        while self._drawn_entries < len(self._entries):
            view, tight = self._entries[self._drawn_entries]
            after_tight = (
                self._drawn_entries > 0
                and self._entries[self._drawn_entries - 1][1]
            )
            if self._drawn_entries and not (tight and after_tight):
                self._lines += self._render(Text(""), width)
            self._lines += self._render(view, width)
            self._drawn_entries += 1

        pending = self.pending
        if not pending.strip():
            return self._lines
        view = self.text_view(pending, self.pending_kind)
        return [
            *self._lines,
            *self._render(Text(""), width),
            *self._render(view, width),
        ]

    def _draw(self) -> None:
        """Draw a frame, sending only the rows that changed."""
        size = tuple(os.get_terminal_size(self._out.fileno()))
        columns, height = size
        if size != self._size:
            self._size, self._rows = size, []
            self._lines, self._drawn_entries = [], 0
            self._console.width = columns
        has_sidebar = columns >= MIN_WIDTH_WITH_SIDEBAR
        width = columns - (SIDEBAR_WIDTH + 2 if has_sidebar else 0)

        box = self._render(self._input_view(width), width)
        body_height = max(1, height - len(box) - 3)
        lines = self._collect_lines(width)
        self._page, self._total = body_height, len(lines)
        last_top = max(0, len(lines) - body_height)
        top = last_top if self._top is None else self._top
        shown = lines[top : top + body_height]
        blank = self._render(Text(""), width)
        shown += blank * (body_height - len(shown))

        below = max(0, len(lines) - top - body_height)
        rows = [
            *shown,
            *blank,
            *self._render(self._status_view(below), width),
            *box,
            *self._render(self._footer_view(), width),
        ][:height]

        if has_sidebar:
            side = self._render(
                self._sidebar_view(height), SIDEBAR_WIDTH, SURFACE
            )
            gap = self._render(Text(""), 2)[0]
            column = width + 1
            rows = [
                f"{left}\x1b[{row};{column}H{gap}{right}"
                for row, (left, right) in enumerate(
                    zip(rows, side), 1
                )
            ]

        changes = [
            f"\x1b[{number};1H{row}\x1b[0m"
            for number, row in enumerate(rows, 1)
            if number > len(self._rows)
            or row != self._rows[number - 1]
        ]
        self._rows = rows
        self._write(f"\x1b[?2026h{''.join(changes)}\x1b[?2026l")

    def _status_view(self, below: int) -> RenderableType:
        """Draw the spinner and how much is hidden below."""
        row = Table.grid(expand=True)
        row.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
        row.add_column(no_wrap=True, justify="right")
        row.add_row(
            self.status_line() if self.running else Text(""),
            Text(f"↓ {below} more lines " if below else "", MUTED),
        )
        return row

    def _input_view(self, width: int) -> Panel:
        """Draw the input box with the model below the text."""
        text, cursor = self.box.text, self.box.cursor
        if text:
            typed = Text(f"{text} ")
            typed.stylize("reverse", cursor, cursor + 1)
        else:
            ask = (
                "Type your answer" if self._asking else "Ask anything"
            )
            typed = Text(ask, style=FAINT)
            typed.stylize("reverse", 0, 1)

        inner = max(1, width - 6)
        wrapped = typed.wrap(self._console, inner, tab_size=4)
        until_cursor = Text(f"{text[:cursor]}▏").wrap(
            self._console, inner, tab_size=4
        )
        first = max(0, len(until_cursor) - MAX_INPUT_ROWS)
        shown = list(wrapped)[first : first + MAX_INPUT_ROWS]

        about = Text.assemble(
            (self.label, f"bold {ACCENT}"),
            f"  {self.agent.model_name}",
            (f"  effort {self.effort}" if self.effort else "", FAINT),
        )
        return Panel(
            Group(*shown, Text(""), about),
            box=LEFT_BAR,
            style=f"{TEXT} on {RAISED}",
            border_style=ACCENT,
            padding=(0, 1),
        )

    def _footer_view(self) -> RenderableType:
        """Draw the key help."""
        row = Table.grid(expand=True)
        row.add_column(no_wrap=True)
        row.add_column(no_wrap=True, justify="right")
        waiting = self._messages.qsize()
        if self.hint:
            left = Text(f"  {self.hint}", style=ACCENT)
        else:
            left = Text.assemble(
                "  ctrl+c",
                (" stop" if self.running else " quit", FAINT),
                (f"   {waiting} waiting" if waiting else "", MUTED),
            )
        right = Text.assemble(
            "↑↓",
            (" scroll  ", FAINT),
            "alt+enter",
            (" new line ", FAINT),
        )
        row.add_row(left, right)
        return row

    def _sidebar_view(self, height: int) -> Panel:
        """Draw the session's state."""

        def heading(text: str) -> Text:
            return Text(
                text, style="bold", no_wrap=True, overflow="ellipsis"
            )

        rows: List[RenderableType] = [
            Text(self.title, style="bold"),
            Text(""),
            heading("Context"),
            Text(f"{self.context_tokens:,} tokens", style=MUTED),
        ]
        if self.context_share:
            rows.append(
                Text(f"{self.context_share} used", style=MUTED)
            )
        if self.todos:
            rows += [Text(""), heading("To do")]
            rows += todo_rows(self.todos)
        if self.changed:
            rows += [Text(""), heading("Changed files")]
            files = Table.grid(expand=True, padding=(0, 1, 0, 0))
            files.add_column(
                ratio=1, no_wrap=True, overflow="ellipsis"
            )
            files.add_column(no_wrap=True, justify="right")
            for path, (added, removed) in self.changed.items():
                counts = Text.assemble((f"+{added}", DONE))
                if removed:
                    counts.append(f" -{removed}", style=FAILED)
                files.add_row(Text(path, style=MUTED), counts)
            rows.append(files)

        home = os.path.expanduser("~")
        folder = self.root
        if folder.startswith(home):
            folder = f"~{folder[len(home):]}"
        rows += [
            Text(""),
            heading("Folder"),
            Text(folder, style=MUTED, overflow="fold"),
        ]
        if self.branch:
            rows.append(Text(f"branch: {self.branch}", style=FAINT))
        rows += [
            Text(""),
            Text.assemble(
                ("● ", DONE),
                ("Swarms", "bold"),
                (f" {self.version}", FAINT),
            ),
        ]
        return Panel(
            Group(*rows),
            box=LEFT_BAR,
            style=f"{TEXT} on {SURFACE}",
            border_style=SURFACE,
            padding=(0, 1),
            height=height,
        )
