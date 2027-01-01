import ast
import difflib
import html as _html
import http.client
import ipaddress
import json
import os
import py_compile
import re as _re
import shutil
import subprocess
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from swarms.structs.async_subagent import SubagentRegistry, TaskStatus
from swarms.structs.autonomous_loop_utils import truncate_tool_output
from swarms.utils.image_file_b64 import _ip_is_blocked, _is_safe_url

READ_ONLY_TOOLS = frozenset(
    {"read", "grep", "glob", "list", "lsp", "todoread", "skill"}
)

_IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


def _schema(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build an OpenAI function-tool schema dictionary.

    Args:
        name: Tool function name.
        description: Human-readable tool description.
        properties: JSON schema property definitions.
        required: List of required property names.

    Returns:
        Dict[str, Any]: OpenAI-compatible tool schema.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


def _resolve_root(agent: Any) -> str:
    """Return the agent's working directory or workspace root.

    Args:
        agent: The owning agent instance.

    Returns:
        str: Base directory path.
    """
    working_dir = getattr(agent, "working_dir", None)
    if working_dir:
        return working_dir
    return agent._get_agent_workspace_dir()


def _resolve_path(agent: Any, path: str = "") -> str:
    """Resolve a path against the agent's root when relative.

    Args:
        agent: The owning agent instance.
        path: Relative or absolute path.

    Returns:
        str: Resolved filesystem path.
    """
    if path and os.path.isabs(path):
        return path
    root = _resolve_root(agent)
    return os.path.join(root, path) if path else root


def get_autonomous_planning_tools() -> List[Dict[str, Any]]:
    """Return OpenAI tool schemas for the autonomous loop and sub-agents.

    Returns:
        List[Dict[str, Any]]: List of tool schema dictionaries.
    """

    def s(desc: str) -> Dict[str, str]:
        return {"type": "string", "description": desc}

    def b(desc: str) -> Dict[str, str]:
        return {"type": "boolean", "description": desc}

    def i(desc: str) -> Dict[str, str]:
        return {"type": "integer", "description": desc}

    return [
        _schema(
            "read",
            (
                "Read a file. Pass offset (1-indexed line) and limit "
                "(line count) to paginate large files with line "
                "numbers."
            ),
            {
                "file_path": s("Relative or absolute file path"),
                "offset": i("1-indexed starting line number"),
                "limit": i("Maximum number of lines to return"),
            },
            ["file_path"],
        ),
        _schema(
            "write",
            "Create a new file or overwrite an existing file.",
            {
                "file_path": s("Relative or absolute file path"),
                "content": s("Full file content to write"),
            },
            ["file_path", "content"],
        ),
        _schema(
            "edit",
            (
                "Perform a targeted exact-string replacement in an "
                "existing file and return a unified diff. Prefer "
                "this over write for modifying existing files."
            ),
            {
                "file_path": s("Relative or absolute file path"),
                "old_string": s("Exact text to replace"),
                "new_string": s("Replacement text"),
                "replace_all": b(
                    "Replace every occurrence instead of requiring a "
                    "unique match (default: false)"
                ),
            },
            ["file_path", "old_string", "new_string"],
        ),
        _schema(
            "patch",
            "Apply a unified diff patch to files in the workspace.",
            {"patch_text": s("Unified diff patch content")},
            ["patch_text"],
        ),
        _schema(
            "list",
            "List files and directories at a path.",
            {
                "path": s(
                    "Directory path (defaults to workspace root)"
                )
            },
        ),
        _schema(
            "glob",
            (
                "Find files by glob pattern, newest first, skipping "
                "ignored directories. Prefer this over bash find."
            ),
            {
                "pattern": s("Glob pattern e.g. '*.py'"),
                "path": s("Directory to search (defaults to root)"),
            },
            ["pattern"],
        ),
        _schema(
            "grep",
            (
                "Search for a regex or literal pattern in files, "
                "skipping ignored directories. Prefer this over "
                "bash grep."
            ),
            {
                "pattern": s("Regex or literal pattern"),
                "path": s("File or directory (defaults to root)"),
                "recursive": b("Search recursively (default: true)"),
                "case_insensitive": b("Ignore case (default: false)"),
                "include_line_numbers": b(
                    "Show line numbers (default: true)"
                ),
                "file_pattern": s("Glob filter e.g. '*.py'"),
                "context_lines": i("Context lines around matches"),
            },
            ["pattern"],
        ),
        _schema(
            "bash",
            (
                "Execute a shell command and return stdout/stderr. "
                "Do not write files with redirects or heredocs; use "
                "write or edit instead."
            ),
            {
                "command": s("Shell command to execute"),
                "timeout_seconds": i(
                    "Timeout in seconds (default: 60)"
                ),
            },
            ["command"],
        ),
        _schema(
            "lsp",
            (
                "Code intelligence: check diagnostics, list symbols, "
                "or find references for a file or symbol."
            ),
            {
                "operation": {
                    "type": "string",
                    "enum": ["diagnostics", "symbols", "references"],
                    "description": "Code intelligence operation",
                },
                "file_path": s("Target file path"),
                "symbol": s("Symbol name (for references)"),
            },
            ["operation", "file_path"],
        ),
        _schema(
            "webfetch",
            "Fetch a URL and return its readable text content.",
            {
                "url": s("Public HTTP or HTTPS URL to fetch"),
                "timeout_seconds": i(
                    "Request timeout in seconds (default: 20)"
                ),
            },
            ["url"],
        ),
        _schema(
            "websearch",
            "Search the web and return top results with URLs.",
            {
                "query": s("Search query string"),
                "num_results": i(
                    "Maximum results to return (default: 5)"
                ),
            },
            ["query"],
        ),
        _schema(
            "todowrite",
            "Replace the active task checklist to track progress.",
            {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "content": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": [
                                    "pending",
                                    "in_progress",
                                    "completed",
                                ],
                            },
                        },
                        "required": ["id", "content", "status"],
                    },
                },
            },
            ["todos"],
        ),
        _schema(
            "todoread",
            "Read the current task checklist.",
            {},
        ),
        _schema(
            "question",
            "Ask the user a clarifying question.",
            {
                "question": s("Question to ask the user"),
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional answer choices",
                },
            },
            ["question"],
        ),
        _schema(
            "skill",
            (
                "List available skills or load full instructions "
                "for a named skill from SKILL.md."
            ),
            {
                "name": s(
                    "Skill name to load (omit to list all skills)"
                )
            },
        ),
        _schema(
            "create_sub_agent",
            "Create one or more specialized sub-agents.",
            {
                "agents": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent_name": s("Sub-agent name"),
                            "agent_description": s(
                                "Role description"
                            ),
                            "system_prompt": s(
                                "Optional system prompt"
                            ),
                            "tool_profile": {
                                "type": "string",
                                "enum": [
                                    "none",
                                    "readonly",
                                    "coder",
                                ],
                                "description": (
                                    "Built-in tool set: none, "
                                    "readonly, or coder"
                                ),
                            },
                        },
                        "required": [
                            "agent_name",
                            "agent_description",
                        ],
                    },
                }
            },
            ["agents"],
        ),
        _schema(
            "assign_task",
            "Assign tasks to sub-agents asynchronously.",
            {
                "assignments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "agent_id": s("Sub-agent ID"),
                            "task": s("Task description"),
                            "task_id": s("Optional task identifier"),
                        },
                        "required": ["agent_id", "task"],
                    },
                },
                "wait_for_completion": b(
                    "Wait for all tasks before returning "
                    "(default: true)"
                ),
            },
            ["assignments"],
        ),
        _schema(
            "check_sub_agent_status",
            "Inspect async task status for a sub-agent by name.",
            {"agent_name": s("Sub-agent name")},
            ["agent_name"],
        ),
        _schema(
            "cancel_sub_agent_tasks",
            "Cancel pending or running async tasks for a sub-agent.",
            {"agent_name": s("Sub-agent name")},
            ["agent_name"],
        ),
    ]


def get_autonomous_loop_tool_names() -> List[str]:
    """Return the names of all autonomous loop tools.

    Returns:
        List[str]: Tool name strings.
    """
    return [
        t["function"]["name"]
        for t in get_autonomous_planning_tools()
        if t.get("type") == "function" and "function" in t
    ]


def read_tool(
    agent: Any,
    file_path: str,
    offset: Optional[int] = None,
    limit: Optional[int] = None,
    **kwargs,
) -> str:
    """Read a file, optionally paginated with 1-indexed line numbers.

    Args:
        agent: The owning agent instance.
        file_path: Target path (relative to root or absolute).
        offset: Optional 1-indexed start line.
        limit: Optional maximum number of lines.
        **kwargs: Unused extra arguments.

    Returns:
        str: File contents or error string.
    """
    try:
        full_path = _resolve_path(agent, file_path)
        if not os.path.exists(full_path):
            return f"Error: File does not exist at {full_path}"
        with open(
            full_path, "r", encoding="utf-8", errors="replace"
        ) as f:
            raw = f.read()
        if offset is not None or limit is not None:
            lines = raw.splitlines()
            start = max(1, int(offset or 1))
            end = (
                min(len(lines), start - 1 + int(limit))
                if limit is not None
                else len(lines)
            )
            numbered = [
                f"{idx}| {line}"
                for idx, line in enumerate(
                    lines[start - 1 : end], start=start
                )
            ]
            raw = (
                f"Showing lines {start}-{end} of {len(lines)}:\n"
                + "\n".join(numbered)
            )
        return truncate_tool_output(
            raw,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except Exception as e:
        return f"Error reading file {file_path}: {e}"


def write_tool(
    agent: Any, file_path: str, content: str, **kwargs
) -> str:
    """Create a new file or overwrite an existing file.

    Args:
        agent: The owning agent instance.
        file_path: Target path (relative to root or absolute).
        content: Content to write.
        **kwargs: Unused extra arguments.

    Returns:
        str: Confirmation or error string.
    """
    try:
        full_path = _resolve_path(agent, file_path)
        parent = os.path.dirname(full_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote file: {full_path}"
    except Exception as e:
        return f"Error writing file {file_path}: {e}"


def edit_tool(
    agent: Any,
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    **kwargs,
) -> str:
    """Replace an exact substring in a file and return a unified diff.

    Args:
        agent: The owning agent instance.
        file_path: Target path (relative to root or absolute).
        old_string: Exact text to find.
        new_string: Replacement text.
        replace_all: When True, replace every occurrence.
        **kwargs: Unused extra arguments.

    Returns:
        str: Unified diff summary or error message.
    """
    try:
        full_path = _resolve_path(agent, file_path)
        if not os.path.exists(full_path):
            return (
                f"Error: File does not exist at {full_path}. "
                "Use write to create new files."
            )
        if not old_string:
            return "Error: old_string must not be empty."
        with open(full_path, "r", encoding="utf-8") as f:
            original = f.read()
        count = original.count(old_string)
        if count == 0:
            return (
                f"Error: old_string not found in {full_path}. "
                "Use read first to verify exact text."
            )
        if count > 1 and not replace_all:
            return (
                f"Error: old_string matched {count} times in "
                f"{full_path}. Provide more surrounding context or "
                "set replace_all=True."
            )
        updated = (
            original.replace(old_string, new_string)
            if replace_all
            else original.replace(old_string, new_string, 1)
        )
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(updated)
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{file_path}",
                tofile=f"b/{file_path}",
                n=2,
            )
        )
        return truncate_tool_output(
            f"Successfully edited {full_path}:\n{diff or '(no diff)'}",
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except Exception as e:
        return f"Error editing file {file_path}: {e}"


def patch_tool(agent: Any, patch_text: str, **kwargs) -> str:
    """Apply a unified diff patch in the agent's root directory.

    Args:
        agent: The owning agent instance.
        patch_text: Unified diff text.
        **kwargs: Unused extra arguments.

    Returns:
        str: Application result or error string.
    """
    try:
        root = _resolve_root(agent)
        cmd = (
            ["git", "apply", "--whitespace=nowarn", "-"]
            if shutil.which("git")
            and os.path.isdir(os.path.join(root, ".git"))
            else ["patch", "-p1"]
        )
        result = subprocess.run(
            cmd,
            input=patch_text,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return "Successfully applied patch."
        err = (result.stderr or result.stdout or "").strip()
        return (
            f"Error applying patch (exit {result.returncode}): {err}"
        )
    except Exception as e:
        return f"Error applying patch: {e}"


def list_tool(agent: Any, path: str = "", **kwargs) -> str:
    """List files and directories at a path.

    Args:
        agent: The owning agent instance.
        path: Relative or absolute directory path.
        **kwargs: Unused extra arguments.

    Returns:
        str: Formatted directory listing or error string.
    """
    try:
        full_path = _resolve_path(agent, path)
        if not os.path.exists(full_path):
            return f"Error: Directory does not exist at {full_path}"
        if not os.path.isdir(full_path):
            return f"Error: Path is not a directory: {full_path}"
        items = []
        for item in sorted(os.listdir(full_path)):
            item_path = os.path.join(full_path, item)
            is_dir = os.path.isdir(item_path)
            # Measure the link itself when its target can't be reached.
            follow = os.path.exists(item_path)
            size = (
                0
                if is_dir
                else os.stat(
                    item_path, follow_symlinks=follow
                ).st_size
            )
            kind = "DIR" if is_dir else "FILE"
            items.append(f"{kind:4} {item:50} {size:>10} bytes")
        body = "\n".join(items) if items else "Directory is empty"
        return f"Directory listing for: {full_path}\n\n{body}"
    except Exception as e:
        return f"Error listing directory {path}: {e}"


def glob_tool(
    agent: Any, pattern: str, path: str = "", **kwargs
) -> str:
    """Find files matching a glob pattern, newest first.

    Args:
        agent: The owning agent instance.
        pattern: Glob pattern matched recursively under path.
        path: Directory to search (defaults to root).
        **kwargs: Unused extra arguments.

    Returns:
        str: Matching paths joined onto path, or a no-matches note.
    """
    try:
        full_path = _resolve_path(agent, path)
        root = Path(full_path)
        if not root.is_dir():
            return f"Error: Directory does not exist at {full_path}"
        matches = [
            m
            for m in root.rglob(pattern)
            if m.is_file()
            and not any(
                part in _IGNORED_DIRS
                for part in m.relative_to(root).parts[:-1]
            )
        ]
        if not matches:
            return (
                f"(no files matching {pattern!r} under {full_path})"
            )
        matches.sort(key=lambda m: m.stat().st_mtime, reverse=True)
        listing = "\n".join(
            str(Path(path) / m.relative_to(root)) for m in matches
        )
        return truncate_tool_output(
            listing,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except Exception as e:
        return f"Error running glob {pattern!r}: {e}"


def grep_tool(
    agent: Any,
    pattern: str,
    path: str = "",
    recursive: bool = True,
    case_insensitive: bool = False,
    include_line_numbers: bool = True,
    file_pattern: str = "",
    context_lines: int = 0,
    **kwargs,
) -> str:
    """Search for a pattern in files, preferring ripgrep.

    Args:
        agent: The owning agent instance.
        pattern: Regex or literal search pattern.
        path: File or directory to search.
        recursive: Recurse into subdirectories.
        case_insensitive: Ignore case when True.
        include_line_numbers: Include line numbers when True.
        file_pattern: Optional glob filter such as *.py.
        context_lines: Context lines around each match.
        **kwargs: Unused extra arguments.

    Returns:
        str: Matching lines or error string.
    """
    try:
        full_path = _resolve_path(agent, path)
        if not os.path.exists(full_path):
            return f"Error: Path does not exist: {full_path}"
        rg = shutil.which("rg")
        if rg:
            args = [rg, "--color=never"]
            if not recursive and os.path.isdir(full_path):
                args.extend(["--max-depth", "1"])
            if case_insensitive:
                args.append("-i")
            args.append("-n" if include_line_numbers else "-N")
            if context_lines > 0:
                args.extend(["-C", str(int(context_lines))])
            if file_pattern and os.path.isdir(full_path):
                args.extend(["-g", file_pattern])
            args.extend(["--", pattern, full_path])
        else:
            args = ["grep", "-E"]
            if recursive and os.path.isdir(full_path):
                args.append("-r")
                for ignored in sorted(_IGNORED_DIRS):
                    args.extend(["--exclude-dir", ignored])
            if case_insensitive:
                args.append("-i")
            if include_line_numbers:
                args.append("-n")
            if context_lines > 0:
                args.extend(["-C", str(int(context_lines))])
            if file_pattern and os.path.isdir(full_path):
                args.extend(["--include", file_pattern])
            args.extend(["--", pattern, full_path])

        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        stdout = truncate_tool_output(
            result.stdout or "",
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
        if result.returncode == 0:
            return stdout.strip() or "(no matches)"
        if result.returncode == 1:
            return "(no matches found)"
        err = (result.stderr or "").strip()
        return f"grep error (exit {result.returncode})" + (
            f": {err}" if err else ""
        )
    except subprocess.TimeoutExpired:
        return "Error: grep timed out after 30 seconds"
    except Exception as e:
        return f"Error running grep: {e}"


_BASH_BLOCKLIST = [
    ("rm", "-rf"),
    ("rm", "-fr"),
    ("rm", "-r"),
    ("| sh",),
    ("| bash",),
    ("| zsh",),
    ("| python",),
    ("| python3",),
    ("| perl",),
    ("| ruby",),
    ("| node",),
    ("| php",),
    ("dd", "if="),
    ("mkfs",),
    ("> /dev/sd",),
    ("> /dev/nvme",),
    ("> /dev/mem",),
    (":(){",),
    ("shutdown",),
    ("reboot",),
    ("halt",),
    ("poweroff",),
    ("chmod 777 /",),
    ("chown", "/etc"),
    ("chown", "/bin"),
    ("sudo",),
    ("su -",),
    ("pkexec",),
    ("/etc/passwd",),
    ("/etc/shadow",),
    ("/etc/sudoers",),
    ("curl", "-d"),
    ("wget", "--post"),
    ("nc ", "-e"),
    ("ncat", "-e"),
    ("printenv",),
    ("env |",),
    ("set |",),
    ("history -c",),
    ("unset histfile",),
]

_BASH_BLOCKLIST_REGEX = [
    _re.compile(r"\$\([^)]*\)\s*\|"),
    _re.compile(r"base64\s+(-d|--decode).*\|\s*(ba)?sh"),
    _re.compile(r">\s*/etc/"),
    _re.compile(r">\s*/bin/"),
    _re.compile(r">\s*/usr/"),
    _re.compile(r">\s*/root/"),
]

_BASH_MAX_LENGTH = 512


def _check_bash_command(command: str) -> Optional[str]:
    """Return a rejection reason if command matches a blocked pattern.

    Args:
        command: Shell command string.

    Returns:
        Optional[str]: Rejection message, or None when allowed.
    """
    if len(command) > _BASH_MAX_LENGTH:
        if "<<" in command or ">" in command:
            return (
                f"Command blocked: {len(command)} characters, over "
                f"the {_BASH_MAX_LENGTH} limit. Bash is not for "
                "writing files: use write or edit instead."
            )
        return (
            f"Command blocked: {len(command)} characters, over the "
            f"{_BASH_MAX_LENGTH} limit. Split it into shorter "
            "commands."
        )
    cmd_lower = command.lower()
    for pattern in _BASH_BLOCKLIST:
        if all(token in cmd_lower for token in pattern):
            return (
                "Command blocked: matches dangerous pattern "
                f"{pattern!r}."
            )
    for regex in _BASH_BLOCKLIST_REGEX:
        if regex.search(command):
            return "Command blocked: matches dangerous regex pattern."
    return None


def bash_tool(
    agent: Any, command: str, timeout_seconds: int = 60, **kwargs
) -> str:
    """Execute a shell command in the agent's working directory.

    Args:
        agent: The owning agent instance.
        command: Shell command to run.
        timeout_seconds: Maximum runtime in seconds.
        **kwargs: Unused extra arguments.

    Returns:
        str: Exit code with stdout/stderr, or error string.
    """
    rejection = _check_bash_command(command)
    if rejection:
        logger.warning(
            f"bash_tool blocked command: {command!r} - {rejection}"
        )
        return f"Error: {rejection}"
    try:
        result = subprocess.run(
            command,
            shell=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=getattr(agent, "working_dir", None),
            encoding="utf-8",
            errors="replace",
        )
        parts = []
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.stderr:
            parts.append(f"stderr:\n{result.stderr}")
        body = "\n".join(parts) or "(no output)"
        msg = f"Command exited with code {result.returncode}\n{body}"
        return truncate_tool_output(
            msg.strip(),
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout_seconds} seconds"
    except Exception as e:
        return f"Error executing command: {e}"


def lsp_tool(
    agent: Any,
    operation: str,
    file_path: str,
    symbol: Optional[str] = None,
    **kwargs,
) -> str:
    """Provide code intelligence: diagnostics, symbols, or references.

    Args:
        agent: The owning agent instance.
        operation: One of diagnostics, symbols, or references.
        file_path: Target file path.
        symbol: Optional symbol name for references.
        **kwargs: Unused extra arguments.

    Returns:
        str: Diagnostics, symbol list, or reference matches.
    """
    full_path = _resolve_path(agent, file_path)
    if not os.path.exists(full_path):
        return f"Error: File does not exist at {full_path}"

    if operation == "diagnostics":
        issues: List[str] = []
        if full_path.endswith(".py"):
            try:
                py_compile.compile(full_path, doraise=True)
            except py_compile.PyCompileError as exc:
                issues.append(str(exc))
            ruff = shutil.which("ruff")
            if ruff:
                res = subprocess.run(
                    [ruff, "check", "--select", "E,F", full_path],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode != 0 and res.stdout.strip():
                    issues.append(res.stdout.strip())
        return (
            "\n".join(issues) if issues else "No diagnostics found."
        )

    if operation == "symbols":
        if not full_path.endswith(".py"):
            return "Symbol listing currently supports Python files."
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=full_path)
            lines = []
            for node in ast.walk(tree):
                if isinstance(
                    node,
                    (
                        ast.ClassDef,
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                ):
                    kind = (
                        "class"
                        if isinstance(node, ast.ClassDef)
                        else "def"
                    )
                    lines.append(f"{node.lineno}| {kind} {node.name}")
            lines.sort(key=lambda x: int(x.split("|", 1)[0]))
            return "\n".join(lines) or "(no symbols found)"
        except Exception as e:
            return f"Error parsing symbols in {file_path}: {e}"

    if operation == "references":
        if not symbol:
            return "Error: symbol is required for references."
        return grep_tool(agent, rf"\b{_re.escape(symbol)}\b")

    return f"Error: Unknown lsp operation {operation!r}"


def _web_host_allowed(host: Optional[str]) -> bool:
    """Return True if the user lists the host as one webfetch may open.

    Args:
        host: Host name or address from the URL.

    Returns:
        bool: True if SWARMS_WEBFETCH_ALLOWED_HOSTS has the host or *.
    """
    allowed = os.environ.get("SWARMS_WEBFETCH_ALLOWED_HOSTS", "")
    names = allowed.lower().replace(",", " ").split()
    return "*" in names or str(host).lower() in names


def _blocked_web_address(address: str) -> ValueError:
    """Build the error for an address that webfetch may not open."""
    return ValueError(
        f"{address} is blocked, or its host could not be found. Only "
        "http and https addresses on the public internet can be "
        "opened. The user can allow other hosts in "
        "SWARMS_WEBFETCH_ALLOWED_HOSTS."
    )


def _check_web_url(url: str) -> None:
    """Raise ValueError unless webfetch may open the URL."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme in ("http", "https") and _web_host_allowed(
        parts.hostname
    ):
        return
    if not _is_safe_url(url):
        raise _blocked_web_address(url)


class _CheckedConnection(http.client.HTTPConnection):
    """Send nothing until the address that was reached is checked.

    The name can resolve to another address than it did for the URL check.
    """

    def connect(self) -> None:
        super().connect()
        peer = self.sock.getpeername()[0]
        if not _web_host_allowed(self.host) and _ip_is_blocked(
            ipaddress.ip_address(peer)
        ):
            self.close()
            raise _blocked_web_address(f"{self.host} ({peer})")


class _CheckedTLSConnection(
    http.client.HTTPSConnection, _CheckedConnection
):
    """Check the address before the TLS handshake."""


class _CheckedWebHandler(
    urllib.request.HTTPHandler,
    urllib.request.HTTPSHandler,
    urllib.request.HTTPRedirectHandler,
):
    """Open and redirect only to what webfetch may open.

    A proxy is the user's own choice and may be private, so only the URL
    is checked when a request goes through one.
    """

    def _is_direct(self, req: urllib.request.Request) -> bool:
        return req.host == urllib.request.Request(req.full_url).host

    def http_open(self, req):
        if self._is_direct(req):
            return self.do_open(_CheckedConnection, req)
        return super().http_open(req)

    def https_open(self, req):
        if self._is_direct(req):
            return self.do_open(_CheckedTLSConnection, req)
        return super().https_open(req)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_web_url(newurl)
        return super().redirect_request(
            req, fp, code, msg, headers, newurl
        )


def webfetch_tool(
    agent: Any, url: str, timeout_seconds: int = 20, **kwargs
) -> str:
    """Fetch a URL and return readable text content.

    Args:
        agent: The owning agent instance.
        url: Public HTTP/HTTPS URL. SWARMS_WEBFETCH_ALLOWED_HOSTS lists
            other hosts that may be opened.
        timeout_seconds: Request timeout in seconds.
        **kwargs: Unused extra arguments.

    Returns:
        str: Cleaned text content or error message.
    """
    try:
        _check_web_url(url)
        req = urllib.request.Request(
            url, headers={"User-Agent": "swarms-agent/1.0"}
        )
        opener = urllib.request.build_opener(_CheckedWebHandler)
        with opener.open(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        cleaned = _re.sub(
            r"(?is)<(script|style).*?>.*?</\1>", " ", raw
        )
        cleaned = _re.sub(r"(?s)<[^>]+>", " ", cleaned)
        cleaned = _re.sub(
            r"\s+", " ", _html.unescape(cleaned)
        ).strip()
        return truncate_tool_output(
            cleaned,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except Exception as e:
        return f"Error fetching {url}: {e}"


def websearch_tool(
    agent: Any, query: str, num_results: int = 5, **kwargs
) -> str:
    """Search the web via Exa (if configured) or DuckDuckGo.

    Args:
        agent: The owning agent instance.
        query: Search query string.
        num_results: Maximum number of results.
        **kwargs: Unused extra arguments.

    Returns:
        str: Formatted search results or error string.
    """
    try:
        exa_key = os.environ.get("EXA_API_KEY")
        if exa_key:
            payload = json.dumps(
                {"query": query, "numResults": int(num_results)}
            ).encode()
            req = urllib.request.Request(
                "https://api.exa.ai/search",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": exa_key,
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = [
                f"- {r.get('title', 'Untitled')}: {r.get('url', '')}"
                for r in data.get("results", [])[:num_results]
            ]
            return "\n".join(items) or "(no results)"

        encoded = urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(
            f"https://html.duckduckgo.com/html/?{encoded}",
            headers={"User-Agent": "swarms-agent/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            page = resp.read().decode("utf-8", errors="replace")
        matches = _re.findall(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            page,
        )
        items = []
        for href, title in matches[:num_results]:
            clean_title = _html.unescape(
                _re.sub(r"<[^>]+>", "", title)
            )
            items.append(f"- {clean_title.strip()}: {href}")
        return "\n".join(items) or "(no results)"
    except Exception as e:
        return f"Error searching web for {query!r}: {e}"


def _loop_display(agent: Any) -> Any:
    """Return the display showing the agent's run, if there is one."""
    loop = getattr(agent, "_autonomous_loop", None)
    return getattr(loop, "display", None)


def question_tool(
    agent: Any,
    question: str,
    options: Optional[List[str]] = None,
    **kwargs,
) -> str:
    """Ask the user a clarifying question.

    Args:
        agent: The owning agent instance.
        question: Question text.
        options: Optional list of answer choices.
        **kwargs: Unused extra arguments.

    Returns:
        str: User reply in interactive mode or confirmation note.
    """
    formatted = question
    if options:
        opts = "\n".join(
            f"  {idx}. {o}" for idx, o in enumerate(options, 1)
        )
        formatted = f"{question}\n{opts}"
    if getattr(agent, "interactive", False):
        display = _loop_display(agent)
        if display is not None:
            return display.ask(formatted)
        return input(f"{formatted}\n> ")
    return f"Question presented to user: {formatted}"


def skill_tool(agent: Any, name: str = "", **kwargs) -> str:
    """List available skills or load full SKILL.md content by name.

    Args:
        agent: The owning agent instance.
        name: Skill name to load, or empty string to list skills.
        **kwargs: Unused extra arguments.

    Returns:
        str: Skill listing, loaded SKILL.md text, or error string.
    """
    manager = getattr(agent, "skills", None)
    if manager is None:
        return "No skills configured (set skills_dir on Agent)."
    if not name:
        skills = getattr(manager, "skills", None) or {}
        if not skills:
            return "(no skills loaded)"
        return "\n".join(
            f"- {k}: {getattr(v, 'description', '')}"
            for k, v in skills.items()
        )
    loader = getattr(manager, "load_full_skill", None)
    if loader is not None:
        content = loader(name)
        if content:
            return truncate_tool_output(
                str(content),
                context_window=agent.context_length,
                model_name=agent.model_name,
            )
    return f"Error: Skill {name!r} not found."


def create_sub_agent_tool(
    agent: Any, agents: List[Dict[str, str]], **kwargs
) -> str:
    """Create and cache one or more specialized sub-agents.

    Args:
        agent: The owning agent instance.
        agents: List of sub-agent specs.
        **kwargs: Unused extra arguments.

    Returns:
        str: Summary of created sub-agents or error string.
    """
    try:
        if not hasattr(agent, "sub_agents"):
            agent.sub_agents = {}
        from swarms.structs.agent import Agent

        parent_tools = list(getattr(agent, "tools", None) or [])
        display = _loop_display(agent)
        created = []
        for spec in agents:
            name = spec.get("agent_name")
            desc = spec.get("agent_description")
            sys_prompt = spec.get("system_prompt")
            profile = spec.get("tool_profile", "none")
            if not name or not desc:
                return (
                    "Error: Each agent must have agent_name and "
                    "agent_description"
                )
            agent_id = f"sub-agent-{uuid.uuid4().hex[:8]}"
            sub_kwargs: Dict[str, Any] = {
                "id": agent_id,
                "agent_name": name,
                "agent_description": desc,
                "model_name": agent.model_name,
                "tools": parent_tools,
                "output_type": "final",
                # The parent's display shows what a sub-agent does.
                "print_on": False,
                "event_callback": display and display.child(name),
                "verbose": agent.verbose,
                "working_dir": getattr(agent, "working_dir", None),
            }
            if sys_prompt is not None:
                sub_kwargs["system_prompt"] = sys_prompt
            if profile == "readonly":
                sub_kwargs["max_loops"] = "auto"
                sub_kwargs["selected_tools"] = list(READ_ONLY_TOOLS)
                sub_kwargs["max_subtask_iterations"] = 15
            elif profile == "coder":
                sub_kwargs["max_loops"] = "auto"
                sub_kwargs["selected_tools"] = [
                    "read",
                    "edit",
                    "write",
                    "patch",
                    "grep",
                    "glob",
                    "list",
                    "bash",
                    "lsp",
                ]
                sub_kwargs["max_subtask_iterations"] = 25
            else:
                sub_kwargs["max_loops"] = 5 if parent_tools else 1
            sub_agent = Agent(**sub_kwargs)
            agent.sub_agents[agent_id] = {
                "agent": sub_agent,
                "name": name,
                "description": desc,
                "system_prompt": sys_prompt,
                "created_at": str(datetime.now()),
            }
            created.append(f"{name} (ID: {agent_id})")
        return (
            f"Successfully created {len(created)} sub-agent(s): "
            + ", ".join(created)
        )
    except Exception as e:
        return f"Error creating sub-agents: {e}"


def assign_task_tool(
    agent: Any,
    assignments: List[Dict[str, str]],
    wait_for_completion: bool = True,
    **kwargs,
) -> str:
    """Assign tasks to sub-agents via the agent's SubagentRegistry.

    Args:
        agent: The owning agent instance.
        assignments: List of agent_id/task assignment dicts.
        wait_for_completion: Wait for all tasks when True.
        **kwargs: Unused extra arguments.

    Returns:
        str: Aggregated sub-agent results or spawned task IDs.
    """
    try:
        registry = _find_registry(agent)
        if not getattr(agent, "sub_agents", None):
            return (
                "Error: No sub-agents have been created. "
                "Use create_sub_agent first."
            )
        for item in assignments:
            aid = item.get("agent_id")
            if aid not in agent.sub_agents:
                return (
                    f"Error: Sub-agent with ID '{aid}' not found. "
                    f"Available agents: "
                    f"{list(agent.sub_agents.keys())}"
                )
        mappings = []
        for idx, item in enumerate(assignments):
            aid = item["agent_id"]
            data = agent.sub_agents[aid]
            spawned = registry.spawn(
                agent=data["agent"],
                task=item["task"],
                parent_id=getattr(agent, "id", None),
                depth=0,
                max_retries=0,
                retry_on=None,
                fail_fast=False,
            )
            mappings.append(
                {
                    "spawned": spawned,
                    "user_task_id": item.get(
                        "task_id", f"task-{idx + 1}"
                    ),
                    "agent_name": data.get("name", "Unknown"),
                }
            )
        if not wait_for_completion:
            lines = [
                f"Dispatched {len(mappings)} task(s) to sub-agents.",
                "Spawned task IDs:",
            ] + [
                f"- [{m['agent_name']}] {m['user_task_id']} -> "
                f"{m['spawned']}"
                for m in mappings
            ]
            return "\n".join(lines)
        registry.gather(strategy="wait_all", timeout=None)
        results = registry.get_results()
        lines = [f"Completed {len(mappings)} task assignment(s):\n"]
        for m in mappings:
            val = results.get(m["spawned"])
            if isinstance(val, Exception):
                lines.append(
                    f"\n[{m['agent_name']}] Task "
                    f"{m['user_task_id']} FAILED:\nError: {val}\n"
                )
            else:
                lines.append(
                    f"\n[{m['agent_name']}] Task "
                    f"{m['user_task_id']}:\nResult: {val}\n"
                )
        return "\n".join(lines)
    except Exception as e:
        return f"Error assigning tasks to sub-agents: {e}"


def _find_registry(agent: Any) -> SubagentRegistry:
    """Return or lazily create the agent's SubagentRegistry."""
    existing = getattr(agent, "_subagent_registry", None)
    if isinstance(existing, SubagentRegistry):
        return existing
    registry = SubagentRegistry(
        max_depth=getattr(agent, "max_subagent_depth", 3)
    )
    agent._subagent_registry = registry
    return registry


def _resolve_sub_agents_by_name(agent: Any, agent_name: str):
    """Find sub-agent entries matching a given name."""
    if not getattr(agent, "sub_agents", None):
        return []
    return [
        (sub_id, data)
        for sub_id, data in agent.sub_agents.items()
        if (
            data.get("name")
            or getattr(data.get("agent"), "agent_name", None)
        )
        == agent_name
    ]


def check_sub_agent_status_tool(
    agent: Any, agent_name: str, **kwargs
) -> str:
    """Inspect async task status for a sub-agent by name.

    Args:
        agent: The owning agent instance.
        agent_name: Target sub-agent name.
        **kwargs: Unused extra arguments.

    Returns:
        str: Formatted task status report.
    """
    registry = _find_registry(agent)
    matches = _resolve_sub_agents_by_name(agent, agent_name)
    if not matches:
        return (
            f"Error: No sub-agents found with name '{agent_name}'. "
            "Use create_sub_agent first."
        )
    sub_objs = {d["agent"] for _, d in matches if "agent" in d}
    tasks = [
        (tid, st)
        for tid, st in registry.tasks.items()
        if getattr(st, "agent", None) in sub_objs
        or getattr(getattr(st, "agent", None), "agent_name", None)
        == agent_name
    ]
    if not tasks:
        return (
            f"No async tasks found in registry for sub-agent "
            f"'{agent_name}'."
        )
    lines = [f"Async status for sub-agent '{agent_name}':"]
    for tid, st in tasks:
        dur = (
            f"{st.completed_at - st.created_at:.2f}s"
            if st.completed_at is not None
            else "in-progress"
        )
        lines.append(
            f"- Task ID: {tid} | status={st.status.value} | "
            f"depth={st.depth} | "
            f"retries={st.retries}/{st.max_retries} | duration={dur}"
        )
    return "\n".join(lines)


def cancel_sub_agent_tasks_tool(
    agent: Any, agent_name: str, **kwargs
) -> str:
    """Cancel pending or running async tasks for a sub-agent.

    Args:
        agent: The owning agent instance.
        agent_name: Target sub-agent name.
        **kwargs: Unused extra arguments.

    Returns:
        str: Summary of cancelled and skipped tasks.
    """
    registry = _find_registry(agent)
    matches = _resolve_sub_agents_by_name(agent, agent_name)
    if not matches:
        return (
            f"Error: No sub-agents found with name '{agent_name}'. "
            "Use create_sub_agent first."
        )
    sub_objs = {d["agent"] for _, d in matches if "agent" in d}
    terminal = (
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    )
    cancelled = 0
    skipped = 0
    for tid, st in registry.tasks.items():
        task_agent = getattr(st, "agent", None)
        if (
            task_agent in sub_objs
            or getattr(task_agent, "agent_name", None) == agent_name
        ):
            if st.status in terminal or not registry.cancel(tid):
                skipped += 1
            else:
                cancelled += 1
    if cancelled == 0 and skipped == 0:
        return (
            f"No async tasks are currently registered for sub-agent "
            f"'{agent_name}'."
        )
    return (
        f"Cancelled {cancelled} async task(s) and skipped {skipped} "
        f"already finished or non-cancellable task(s) for sub-agent "
        f"'{agent_name}'."
    )
