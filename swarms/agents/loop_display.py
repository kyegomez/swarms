import os
import re
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

from rich.box import Box
from rich.console import (
    Console,
    ConsoleOptions,
    Group,
    RenderableType,
    RenderResult,
)
from rich.errors import LiveError
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.text import Text

from swarms.utils.formatter import formatter

ACCENT = "#ff4d4d"
FAILED = "#ff6b6b"
DONE = "#4ec98a"
CHILD = "#78aaff"
TEXT = "#ececf0"
MUTED = "#a0a0a8"
FAINT = "#6e6e76"
EDGE = "#3a3a42"
SURFACE = "#17171a"
RAISED = "#1f1f24"
ADDED_LINE = "#9fe8c0 on #12301f"
REMOVED_LINE = "#ffb3b3 on #3a1618"

MAX_DIFF_LINES = 30
MAX_OUTPUT_LINES = 10
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
LEFT_BAR = Box("┃   \n" * 8)

_CONTROL = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b."
    r"|[\x00-\x08\x0b-\x1f\x7f]"
)
_ERROR = re.compile(
    r"(ERROR: |Error: |Error \w+ing |grep error |Command blocked)"
)
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Drawn by the question prompt and the to-do list instead.
_HIDDEN_TOOLS = {"question", "todowrite", "todoread"}


class Headline(NamedTuple):
    """The one-line description of a tool call.

    Args:
        icon: The symbol in front of the line.
        label: What the tool did.
        target: What it worked on.
        note: A short summary of the result.
    """

    icon: str
    label: str
    target: str
    note: str = ""


class FileChange(NamedTuple):
    """The changed lines of one file.

    Args:
        path: The file's path.
        rows: The line number, marker and text of each shown line.
        added: How many lines were added.
        removed: How many lines were removed.
    """

    path: str
    rows: List[Tuple[int, str, str]]
    added: int
    removed: int


def clean(value: Any) -> str:
    """Strip escape sequences and control characters from a value.

    Args:
        value: The value to show.

    Returns:
        str: Text that cannot move the cursor or change colors.
    """
    text = str(value).replace("\r\n", "\n")
    return _CONTROL.sub("", text).expandtabs(4)


def one_line(value: Any, limit: int = 80) -> str:
    """Squeeze a value onto one short line.

    Args:
        value: The value to show.
        limit: The most characters to keep.

    Returns:
        str: The text, ending in an ellipsis when it was cut.
    """
    text = " ".join(clean(value).split())
    return text if len(text) <= limit else f"{text[:limit - 1]}…"


def _count(number: int, noun: str) -> str:
    """Return a count with its noun, such as 1 line or 2 lines."""
    if number == 1:
        return f"1 {noun}"
    return f"{number:,} {noun}{'es' if noun == 'match' else 's'}"


def parse_diff(text: str) -> List[FileChange]:
    """Read the changed files out of a unified diff.

    Args:
        text: The diff, with any text around it ignored.

    Returns:
        List[FileChange]: One entry per file, in order.
    """
    changes: List[FileChange] = []
    old_path = ""
    old = new = old_left = new_left = 0

    for line in clean(text).split("\n"):
        # Counted, as a changed line can look like a file header.
        if old_left > 0 or new_left > 0:
            marker = line[:1] or " "
            if marker not in "+- ":
                continue
            change = changes[-1]
            change.rows.append(
                (old if marker == "-" else new, marker, line[1:])
            )
            changes[-1] = change._replace(
                added=change.added + (marker == "+"),
                removed=change.removed + (marker == "-"),
            )
            if marker != "+":
                old, old_left = old + 1, old_left - 1
            if marker != "-":
                new, new_left = new + 1, new_left - 1
            continue

        hunk = _HUNK.match(line)
        if hunk and changes:
            old, new = int(hunk[1]), int(hunk[3])
            old_left, new_left = int(hunk[2] or 1), int(hunk[4] or 1)
        elif line.startswith("--- "):
            old_path = line[4:].split("\t")[0]
        elif line.startswith("+++ "):
            path = line[4:].split("\t")[0]
            path = old_path if path == "/dev/null" else path
            changes.append(
                FileChange(re.sub(r"^[ab]/", "", path), [], 0, 0)
            )

    return changes


def file_changes(
    name: str, arguments: Dict[str, Any], result: str
) -> List[FileChange]:
    """Work out which lines a successful tool call changed.

    Args:
        name: The tool's name.
        arguments: The arguments it was called with.
        result: What it returned.

    Returns:
        List[FileChange]: One entry per file, empty for other tools.
    """
    if name == "write":
        lines = clean(arguments.get("content", "")).splitlines()
        rows = [(i, "+", line) for i, line in enumerate(lines, 1)]
        path = str(arguments.get("file_path", ""))
        return [FileChange(path, rows, len(rows), 0)]
    if name == "edit":
        return parse_diff(result)
    if name == "patch":
        return parse_diff(str(arguments.get("patch_text", "")))
    return []


def _result_note(
    name: str, arguments: Dict[str, Any], result: str
) -> str:
    """Summarize a tool result in a few words.

    Args:
        name: The tool's name.
        arguments: The arguments it was called with.
        result: What it returned.

    Returns:
        str: The summary, empty when a count would be misleading.
    """
    lines = result.splitlines()
    if "... (output truncated: showing the first" in result:
        return "long output, cut short"
    if name == "read":
        part = re.match(r"Showing (lines \d+-\d+ of \d+):", result)
        return part[1] if part else _count(len(lines), "line")
    if name in ("grep", "glob"):
        noun = "match" if name == "grep" else "file"
        if result.startswith("(no "):
            return f"no {noun}{'es' if name == 'grep' else 's'}"
        if not arguments.get("context_lines"):
            return _count(len(lines), noun)
    if name == "list":
        return _count(
            len(re.findall(r"(?m)^(DIR|FILE) ", result)), "item"
        )
    return ""


def headline(
    name: str,
    arguments: Dict[str, Any],
    result: Optional[str] = None,
    root: str = "",
) -> Headline:
    """Describe a tool call in one line.

    Args:
        name: The tool's name.
        arguments: The arguments it was called with.
        result: What it returned. None while it runs.
        root: The folder that paths are shown relative to.

    Returns:
        Headline: The parts of the line.
    """

    def path(key: str) -> str:
        value = str(arguments.get(key) or ".")
        if root and value.startswith(root.rstrip(os.sep) + os.sep):
            value = os.path.relpath(value, root)
        return one_line(value)

    note = (
        ""
        if result is None
        else _result_note(name, arguments, result)
    )
    pattern = one_line(arguments.get("pattern", ""), 50)

    if name == "read":
        return Headline("→", "Read", path("file_path"), note)
    if name == "list":
        return Headline("→", "List", path("path"), note)
    if name == "lsp":
        return Headline("→", "Inspect", path("file_path"), note)
    if name == "grep":
        target = f'"{pattern}" in {path("path")}'
        return Headline("✱", "Grep", target, note)
    if name == "glob":
        target = f"{pattern} in {path('path')}"
        return Headline("✱", "Glob", target, note)
    if name == "write":
        return Headline("←", "Write", path("file_path"))
    if name == "edit":
        return Headline("←", "Edit", path("file_path"))
    if name == "patch":
        return Headline("←", "Patch", "")
    if name == "bash":
        return Headline(
            "$", "", one_line(arguments.get("command", ""))
        )
    if name == "webfetch":
        return Headline(
            "%", "Fetch", one_line(arguments.get("url", ""))
        )
    if name == "websearch":
        query = one_line(arguments.get("query", ""))
        return Headline("%", "Search the web for", query)
    if name == "skill":
        return Headline(
            "→", "Skill", one_line(arguments.get("name", ""))
        )

    if name == "create_sub_agent":
        names = ", ".join(
            str(spec.get("agent_name"))
            for spec in arguments.get("agents", [])
        )
        return Headline("◆", "Create agent", one_line(names))
    if name == "assign_task":
        tasks = _count(len(arguments.get("assignments", [])), "task")
        done = (result or "").startswith("Completed")
        return Headline("◆", "Assign", tasks, "done" if done else "")

    # The tool runner puts this in front of every result.
    result = re.sub(r"^Function '.*?' result:\s*", "", result or "")
    values = " ".join(
        f"{key}={one_line(value, 30)}"
        for key, value in arguments.items()
    )
    return Headline(
        "⚙",
        one_line(name),
        one_line(values),
        one_line(result, 60),
    )


def block(
    *rows: RenderableType, bar: str = EDGE, background: str = SURFACE
) -> Panel:
    """Draw rows on a shaded block with a colored bar on the left.

    Args:
        *rows: What to show, top to bottom.
        bar: The color of the bar.
        background: The color behind the rows.

    Returns:
        Panel: The block, as wide as the space it is given.
    """
    return Panel(
        Group(*rows),
        box=LEFT_BAR,
        style=f"{TEXT} on {background}",
        border_style=bar,
        padding=(0, 1),
    )


def _headline_text(line: Headline, failed: bool = False) -> Text:
    """Style a headline, in red when the tool failed."""
    words = " ".join(filter(None, (line.label, line.target)))
    return Text.assemble(
        (f"{line.icon} {words}", FAILED if failed else MUTED),
        (f"  {line.note}" if line.note else "", FAINT),
    )


def _diff_rows(change: FileChange) -> List[RenderableType]:
    """Draw a file's changed lines with line numbers and colors."""
    width = len(str(change.rows[-1][0])) + 1 if change.rows else 0
    styles = {"+": ADDED_LINE, "-": REMOVED_LINE}
    shown: List[RenderableType] = [
        Padding(
            Text(
                f"{number:>{width}} {marker} {text}",
                no_wrap=True,
                overflow="ellipsis",
            ),
            style=styles.get(marker, MUTED),
        )
        for number, marker, text in change.rows[:MAX_DIFF_LINES]
    ]
    hidden = len(change.rows) - len(shown)
    if hidden > 0:
        shown.append(
            Text(f"… {_count(hidden, 'more line')}", style=FAINT)
        )
    return shown


def _bash_block(command: str, result: str, failed: bool) -> Panel:
    """Draw a command with the end of its output."""
    body = re.sub(r"^Command exited with code -?\d+\n?", "", result)
    lines = [
        line
        for line in body.splitlines()
        # Python's ^^^^ markers no longer line up once text wraps.
        if line.strip(" ^~") and line not in ("stdout:", "stderr:")
    ]
    hidden = len(lines) - MAX_OUTPUT_LINES
    typed = clean(command).strip().splitlines() or [""]
    more = f" … {_count(len(typed) - 1, 'more line')}"

    rows: List[RenderableType] = [
        Text(f"$ {typed[0]}" + (more if len(typed) > 1 else ""))
    ]
    if hidden > 0:
        rows.append(
            Text(f"… {_count(hidden, 'earlier line')}", style=FAINT)
        )
    if lines != ["(no output)"]:
        rows.append(
            Text(
                "\n".join(lines[-MAX_OUTPUT_LINES:]),
                style=FAILED if failed else MUTED,
            )
        )
    return block(*rows, bar=FAILED if failed else EDGE)


def has_failed(name: str, result: str, failed: bool = False) -> bool:
    """Tell whether a tool call went wrong.

    Args:
        name: The tool's name.
        result: What it returned.
        failed: Whether it raised.

    Returns:
        bool: True when it raised, reported an error, or ran a command
            that exited with an error code.
    """
    if name == "bash" and result.startswith("Command exited with"):
        return not re.match(r"Command exited with code 0\b", result)
    if name == "read" and not failed:
        # A file may itself start with the word Error.
        return result.startswith(
            ("Error: File does not exist at", "Error reading file")
        )
    return failed or bool(_ERROR.match(result))


def tool_view(
    name: str,
    arguments: Dict[str, Any],
    result: str,
    failed: bool = False,
    root: str = "",
) -> RenderableType:
    """Draw a finished tool call.

    Commands and file changes get a block. Everything else is one line.

    Args:
        name: The tool's name.
        arguments: The arguments it was called with.
        result: What it returned.
        failed: Whether it raised.
        root: The folder that paths are shown relative to.

    Returns:
        RenderableType: A Text for a one-line view, else a block.
    """
    result = clean(result)
    failed = has_failed(name, result, failed)

    if name == "bash":
        return _bash_block(
            arguments.get("command", ""), result, failed
        )
    if failed:
        line = headline(name, arguments, root=root)
        return block(
            _headline_text(line, failed=True),
            Text(one_line(result, 300), style=MUTED),
            bar=FAILED,
        )

    line = headline(name, arguments, result, root)
    changes = file_changes(name, arguments, result)
    if not changes:
        return Padding(_headline_text(line), (0, 0, 0, 2))

    rows: List[RenderableType] = []
    for change in changes:
        target = line.target or one_line(change.path)
        title = _headline_text(line._replace(target=target))
        rows += [title, Text(""), *_diff_rows(change), Text("")]
    return block(*rows[:-1])


def todo_rows(todos: List[Dict[str, str]]) -> List[Text]:
    """Draw a to-do list, one row per item.

    Args:
        todos: Items with a content and a status.

    Returns:
        List[Text]: The rows.
    """
    looks = {
        "completed": ("✓ ", DONE, FAINT),
        "in_progress": ("▸ ", ACCENT, "bold"),
        "cancelled": ("– ", FAINT, f"strike {FAINT}"),
    }
    rows = []
    for item in todos:
        mark, color, style = looks.get(
            item.get("status", ""), ("○ ", FAINT, MUTED)
        )
        rows.append(
            Text.assemble(
                (mark, color),
                (one_line(item.get("content", "")), style),
            )
        )
    return rows


def split_finished(text: str) -> Tuple[str, str]:
    """Split streamed Markdown where a finished part ends.

    A part ends at a blank line outside a code block, once the next
    line starts and is not indented under the part before it.

    Args:
        text: The Markdown received so far.

    Returns:
        Tuple[str, str]: The finished part and the rest.
    """
    cut, position, fenced, blank = 0, 0, False, False
    for line in text.splitlines(keepends=True):
        if not fenced and blank and not line[0].isspace():
            cut = position
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        blank = not line.strip()
        position += len(line)
    return text[:cut], text[cut:]


class _PlainHeading(Heading):
    """A Markdown heading on the left, without rich's box."""

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """Draw the heading text."""
        self.text.justify = "left"
        yield self.text


class Prose(Markdown):
    """Markdown without the blank lines rich puts around it."""

    elements = {**Markdown.elements, "heading_open": _PlainHeading}

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """Draw the text from its first visible line to its last."""
        parts = Group(*super().__rich_console__(console, options))
        lines = list(
            Segment.split_lines(console.render(parts, options))
        )
        filled = [
            index
            for index, line in enumerate(lines)
            if any(segment.text.strip() for segment in line)
        ]
        for line in (
            lines[filled[0] : filled[-1] + 1] if filled else []
        ):
            yield from line
            yield Segment.line()


class LoopDisplay:
    """Show an autonomous run in the terminal as it happens.

    Finished parts are printed and scroll away as usual. The text being
    written and a status line stay live below them.

    Args:
        agent: The agent whose run is shown.
        label: The name in the line that closes a run. None uses the
            agent's own name.
    """

    def __init__(self, agent: Any, label: Optional[str] = None):
        self.agent = agent
        self.label = label or agent.agent_name
        self.root = getattr(agent, "working_dir", None) or os.getcwd()
        self.running = False
        self.status = ""
        self.started = 0.0
        self.pending = ""
        self.pending_kind = "content"
        self.context_tokens = 0
        self._streamed = False
        self._replied = False
        self._after_line = False
        self._live: Optional[Live] = None

    def begin(self, live: bool = True) -> None:
        """Start showing a run.

        Args:
            live: Whether to keep a status line on screen. Turn it off
                when something else prints the reply.
        """
        self.running = True
        self.started = time.time()
        self.status = "Thinking"
        self._after_line = False
        if live and formatter.console.is_terminal:
            self._start_live()

    def finish(self) -> None:
        """Stop showing the run and keep any unfinished text."""
        self._flush()
        self.running = False
        self._stop_live()

    def _start_live(self) -> None:
        """Pin the status line below the output."""
        self._live = Live(
            console=formatter.console,
            get_renderable=lambda: _LiveTail(self),
            refresh_per_second=12,
            transient=True,
        )
        try:
            self._live.start()
        except LiveError:
            # Older rich allows one live view, and another agent has it.
            self._live = None

    def _stop_live(self) -> None:
        """Remove the status line."""
        if self._live is not None:
            self._live.stop()
            self._live = None

    def add(self, view: RenderableType, tight: bool = False) -> None:
        """Print a finished part.

        Args:
            view: What to print.
            tight: Leave no blank line after an earlier tight part.
        """
        if not (tight and self._after_line):
            formatter.console.print()
        self._after_line = tight
        formatter.console.print(view)

    def on_event(self, kind: str, data: Dict[str, Any]) -> None:
        """Show an event of the run.

        Args:
            kind: The event's type, as in AgentEvent.
            data: The event's payload.
        """
        if kind == "turn_start":
            self.status = "Thinking"
            self._streamed = False
            self._replied = False
        elif kind == "tool_start":
            self._flush()
            line = headline(
                data["name"], data["arguments"], root=self.root
            )
            words = (line.label or "Running", line.target)
            self.status = one_line(" ".join(words), 60)
        elif kind == "tool_end":
            self._show_tool(data)
        elif kind == "todo_update":
            self.show_todos(data["todos"])
        elif kind == "compaction" and data.get("tier") == 2:
            note = "Summarized earlier messages to free up context"
            self.add(Text(f"  {note}", style=FAINT))
        elif kind == "final":
            self._flush()
            if data.get("limit_reached") and not self._replied:
                note = (
                    "Turn limit reached, the task may be unfinished"
                )
                self.add(Text(f"  {note}", style=FAINT))
            self.add(self._closing_line())

    def _show_tool(self, data: Dict[str, Any]) -> None:
        """Add a finished tool call."""
        name, result = data["name"], data["result"]
        failed = has_failed(name, result, data["failed"])
        self.status = "Thinking"
        if name in _HIDDEN_TOOLS and not failed:
            return

        view = tool_view(
            name,
            data["arguments"],
            result,
            data["failed"],
            self.root,
        )
        self.add(view, tight=isinstance(view, Padding))

    def show_todos(self, todos: List[Dict[str, str]]) -> None:
        """Show the to-do list after it changed.

        Args:
            todos: Items with a content and a status.
        """
        if todos:
            self.add(Padding(Group(*todo_rows(todos)), (0, 0, 0, 2)))

    def _closing_line(self) -> Text:
        """Name the agent, its model, the time taken and context used."""
        self.count_context()
        seconds = int(time.time() - self.started)
        minutes, rest = divmod(seconds, 60)
        took = f"{minutes}m {rest}s" if minutes else f"{rest}s"
        parts = [str(self.agent.model_name), took]
        if self.context_share:
            parts.append(f"{self.context_share} context")
        return Text.assemble(
            ("  ▣ ", ACCENT),
            self.label,
            (" · " + " · ".join(parts), FAINT),
        )

    def count_context(self) -> None:
        """Estimate how many tokens the next request carries."""
        try:
            self.context_tokens = int(self.agent.input_tokens)
        except Exception:
            self.context_tokens = 0

    @property
    def context_share(self) -> str:
        """The part of the context window in use, such as 18%."""
        limit = getattr(self.agent, "context_length", None)
        if not limit or not self.context_tokens:
            return ""
        return f"{self.context_tokens / limit:.0%}"

    def stream(self, kind: str, text: str) -> None:
        """Show a piece of the reply as it arrives.

        Args:
            kind: The kind of text: reasoning, content or tool_call.
            text: The piece.
        """
        if kind == "tool_call":
            self._flush()
            self.status = "Preparing the next step"
            return
        if kind == "reasoning":
            text = text.replace("[thinking] ", "")
        if kind != self.pending_kind:
            self._flush()
            self.pending_kind = kind

        self._streamed = self._streamed or kind == "content"
        self.status = "Writing" if kind == "content" else "Thinking"
        finished, self.pending = split_finished(self.pending + text)
        if finished.strip():
            self.add(self.text_view(finished, kind))

    def reply(self, text: str) -> None:
        """Show a whole reply, unless it was already streamed.

        Args:
            text: The reply as Markdown.
        """
        self._flush()
        if text.strip() and not self._streamed:
            self._replied = True
            self.add(self.text_view(text, "content"))

    def _flush(self) -> None:
        """Move the text being written into the finished output."""
        text, self.pending = self.pending, ""
        if text.strip():
            self.add(self.text_view(text, self.pending_kind))

    @staticmethod
    def text_view(text: str, kind: str) -> Padding:
        """Draw reply text, or reasoning in a quieter style.

        Args:
            text: The text as Markdown.
            kind: The kind of text: reasoning or content.

        Returns:
            Padding: The text, indented to line up with the blocks.
        """
        style = f"italic {FAINT}" if kind == "reasoning" else "none"
        return Padding(Prose(clean(text), style=style), (0, 0, 0, 2))

    def status_line(self) -> Text:
        """Draw the spinner, what is happening and for how long."""
        elapsed = time.time() - self.started
        frame = SPINNER[int(elapsed * 10) % len(SPINNER)]
        return Text.assemble(
            (f"  {frame} ", ACCENT),
            self.status,
            (f"  {int(elapsed)}s", FAINT),
            no_wrap=True,
            overflow="ellipsis",
        )

    def ask(self, question: str) -> str:
        """Ask the user a question and wait for the answer.

        Args:
            question: The question, with any numbered options.

        Returns:
            str: What the user typed.
        """
        paused = self._live is not None
        self._stop_live()
        self.add(block(Text(clean(question)), bar=ACCENT))
        answer = formatter.console.input(f"\n  [bold {ACCENT}]❯[/] ")
        if paused:
            self._start_live()
        return answer

    def child(self, name: str) -> Callable[[Any], None]:
        """Follow a sub-agent, showing one line per tool it uses.

        Args:
            name: The sub-agent's name.

        Returns:
            Callable[[Any], None]: An event callback for the sub-agent.
        """

        def on_event(event: Any) -> None:
            data = event.data
            if event.kind != "tool_end" or not self.running:
                return
            tool, result = data["name"], clean(data["result"])
            line = headline(
                tool, data["arguments"], result, self.root
            )
            self.add(
                Text.assemble(
                    (f"  ◆ {one_line(name, 24)}  ", CHILD),
                    _headline_text(
                        line, has_failed(tool, result, data["failed"])
                    ),
                ),
                tight=True,
            )

        return on_event


class _LiveTail:
    """The live area: the end of the text being written and the status.

    Args:
        display: The display to draw.
    """

    def __init__(self, display: LoopDisplay):
        self.display = display

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """Draw the area, cut to fit the terminal's height."""
        display = self.display
        yield Text("")
        if display.pending.strip():
            view = display.text_view(
                display.pending, display.pending_kind
            )
            lines = console.render_lines(
                view, options.update(height=None), pad=False
            )
            for line in lines[-max(1, console.height - 5) :]:
                yield from line
                yield Segment.line()
            yield Text("")
        yield display.status_line()
