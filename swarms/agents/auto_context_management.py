"""AutoContextManagement: Context Language Model (CLM) context-as-a-file engine.

Mirrors an agent's live conversation context to an editable file on disk using
turn delimiters and syncs any model edits back into the live LLM context.

Tools provided to the agent:
    - read_context(start_line, end_line): Read numbered lines and token stats.
    - edit_context(old_text, new_text, replace_all): Edit text in place.
    - write_context(content, backup): Atomically overwrite the live file.
    - context_exec(command, timeout_seconds): Run shell or Python commands in
      the workspace when allow_shell=True.
    - offload_to_file(filename, content): Save text to ctx_offload when
      allow_shell=False.
    - read_offloaded_file(filename, pattern): Read or search ctx_offload when
      allow_shell=False.

Reference:
    Rulin Shao, Shannon Zejiang Shen, Junjie Oscar Yin, Yuetai Li,
    Minheng Wang, Hamish Ivison, Radha Poovendran, Nathan Lambert,
    Teng Xiao, Mike Lewis, Wen-tau Yih, Luke Zettlemoyer, and
    Pang Wei Koh. "Context Language Models." arXiv:2609.37725 [cs.AI],
    September 29, 2026.
    URL: https://arxiv.org/abs/2609.37725
    DOI: https://doi.org/10.48550/arXiv.2609.37725
"""

import copy
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger

from swarms.utils.litellm_tokenizer import count_tokens

CTX_TURN_HEADER_RE = re.compile(
    r"^\[\[CTX_TURN(?:\s+([^\]]+))?\]\]\s*$", re.MULTILINE
)

DEFAULT_REMINDER_RESERVE_TOKENS = 2048
DEFAULT_MAX_ROLLBACKS = 6
DEFAULT_SHELL_TIMEOUT = 30
DEFAULT_SHELL_MAX_COMMAND_CHARS = 32768
DEFAULT_SHELL_MAX_OUTPUT_CHARS = 16000

CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "too many tokens",
    "exceeds the context",
)

_DANGEROUS_SHELL_PATTERNS: Tuple[Tuple[str, ...], ...] = (
    ("rm", "-rf", "/"),
    ("rm", "-fr", "/"),
    ("mkfs",),
    ("dd ", "of=/dev/"),
    (":(){", ":|:&"),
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
)

_DANGEROUS_SHELL_REGEX = tuple(
    re.compile(p)
    for p in (r">\s*/etc/", r">\s*/bin/", r">\s*/usr/", r">\s*/root/")
)
_STANDARD_CHAT_ROLES = frozenset(
    {"system", "user", "assistant", "tool"}
)


@dataclass
class ContextTurn:
    """Single turn parsed from or serialized to a live context file."""

    turn_id: str
    role: str
    content: str
    call_id: Optional[str] = None
    name: Optional[str] = None


@dataclass
class ContextEditRecord:
    """Summary of one synchronized edit to the live context file."""

    step: int
    tokens_before: int
    tokens_after: int
    turns_before: int
    turns_after: int
    preserved_prefix_turns: int


@dataclass
class PrefixReuseStats:
    """Cumulative context-management and prefix-reuse metrics."""

    total_turns: int = 0
    total_prompt_tokens: int = 0
    total_reused_prefix_tokens: int = 0
    total_reprefilled_tokens: int = 0
    edits_count: int = 0
    rollbacks_count: int = 0
    tokens_reclaimed: int = 0
    edit_history: List[ContextEditRecord] = field(
        default_factory=list
    )


def _safe_slug(name: str) -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", str(name or "agent")
    ).strip("_.")
    return cleaned or "agent"


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _now_iso() -> str:
    return datetime.datetime.now().isoformat()


def _invalidate_cache(conversation: Any) -> None:
    if hasattr(conversation, "_str_cache"):
        conversation._str_cache = None


def _check_shell_command(command: str) -> Optional[str]:
    if not command or not command.strip():
        return "Command cannot be empty."
    if len(command) > DEFAULT_SHELL_MAX_COMMAND_CHARS:
        return (
            f"Command blocked: {len(command)} characters exceeds the "
            f"{DEFAULT_SHELL_MAX_COMMAND_CHARS} character limit."
        )
    lowered = command.lower()
    for tokens in _DANGEROUS_SHELL_PATTERNS:
        if all(tok in lowered for tok in tokens):
            return f"Command blocked: matches dangerous pattern {tokens!r}."
    if any(pat.search(command) for pat in _DANGEROUS_SHELL_REGEX):
        return "Command blocked: matches dangerous path write."
    return None


def _estimate_tokens(text: str, model_name: str = "gpt-5.4") -> int:
    if not text or not text.strip():
        return 0
    try:
        return count_tokens(text, model=model_name)
    except Exception:
        return max(1, len(text) // 4)


def _format_tool_calls(tool_calls: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        func = call.get("function") or {}
        args = func.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, default=str)
        lines.append(
            f"[tool_call id={call.get('id', '')} "
            f"name={func.get('name', 'unknown')}] {args}"
        )
    return "\n".join(lines)


def serialize_messages_to_context(
    messages: List[Dict[str, Any]],
) -> str:
    """Serialize chat messages into the editable CTX_TURN file format.

    Args:
        messages: Ordered message dicts with role and content keys.

    Returns:
        UTF-8 text document delimited by CTX_TURN headers.
    """
    blocks: List[str] = []
    for index, msg in enumerate(messages, start=1):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip() or "user"
        attrs = [f"role={role}"]
        if msg.get("tool_call_id"):
            attrs.append(f"call_id={msg['tool_call_id']}")
        if msg.get("name"):
            attrs.append(f"name={msg['name']}")

        parts: List[str] = []
        content = msg.get("content")
        if content is not None and str(content) != "":
            parts.append(str(content))
        if msg.get("tool_calls"):
            rendered = _format_tool_calls(msg["tool_calls"])
            if rendered:
                parts.append(rendered)

        header = f"[[CTX_TURN {index} {' '.join(attrs)}]]"
        blocks.append(f"{header}\n" + "\n".join(parts))

    return ("\n\n".join(blocks) + "\n") if blocks else ""


def _parse_header_metadata(
    raw_header: Optional[str], default_index: int
) -> Tuple[str, str, Optional[str], Optional[str]]:
    turn_id, role = str(default_index), "user"
    call_id: Optional[str] = None
    name: Optional[str] = None
    saw_id = False

    for token in (raw_header or "").strip().split():
        if "=" in token:
            key, value = (
                part.strip() for part in token.split("=", 1)
            )
            key_low = key.lower()
            if key_low == "role" and value:
                role = value
            elif key_low in ("call_id", "tool_call_id") and value:
                call_id = value
            elif key_low == "name" and value:
                name = value
        elif not saw_id:
            turn_id, saw_id = token, True

    return turn_id, role, call_id, name


def parse_context_file(text: str) -> List[ContextTurn]:
    """Parse an editable live context file into ContextTurn objects.

    Args:
        text: Full text content read from the live context file.

    Returns:
        Ordered list of parsed ContextTurn instances.
    """
    if not text or not text.strip():
        return []

    matches = list(CTX_TURN_HEADER_RE.finditer(text))
    if not matches:
        return [
            ContextTurn(
                turn_id="1", role="user", content=text.strip()
            )
        ]

    turns: List[ContextTurn] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        turns.append(
            ContextTurn(turn_id="0", role="user", content=preamble)
        )

    for idx, match in enumerate(matches):
        end = (
            matches[idx + 1].start()
            if idx + 1 < len(matches)
            else len(text)
        )
        body = text[match.end() : end].strip("\n")
        turn_id, role, call_id, name = _parse_header_metadata(
            match.group(1), len(turns) + 1
        )
        turns.append(ContextTurn(turn_id, role, body, call_id, name))

    return turns


def turns_to_conversation_rows(
    turns: List[ContextTurn],
    agent_name: str,
    user_name: str = "Human",
) -> List[Dict[str, Any]]:
    """Convert parsed ContextTurn objects into provider-safe Conversation rows.

    Args:
        turns: Parsed turns from the edited context file.
        agent_name: Owning agent name.
        user_name: Owning agent user label.

    Returns:
        List of row dicts suitable for Conversation.conversation_history.
    """
    rows: List[Dict[str, Any]] = []
    timestamp = _now_iso()

    for turn in turns:
        raw_role = (turn.role or "user").strip()
        role_low = raw_role.lower()
        content = turn.content

        if role_low == "tool":
            prefix = (
                f"[tool call_id={turn.call_id}]"
                if turn.call_id
                else "[tool]"
            )
            role = "user"
            content = f"{prefix}\n{content}" if content else prefix
        elif role_low in ("user", "assistant", "system"):
            role = role_low
        elif raw_role == agent_name:
            role = "assistant"
        elif raw_role == user_name:
            role = "user"
        else:
            # Avoid exact names Conversation.to_messages() skips.
            role = (
                raw_role.lower().replace(" ", "_")
                if raw_role in ("System", "Tool Executor")
                else raw_role
            )
            tag = f"[{role}]"
            if content and not content.startswith(tag):
                content = f"{tag}\n{content}"
            elif not content:
                content = tag

        rows.append(
            {"role": role, "content": content, "timestamp": timestamp}
        )

    return rows


class AutoContextManagement:
    """Context Language Model (CLM) file-based context manager for Agent.

    Tools exposed to the agent:
        - read_context(start_line, end_line): Read numbered lines and token stats.
        - edit_context(old_text, new_text, replace_all): Edit text in place.
        - write_context(content, backup): Overwrite the live context file.
        - context_exec(command, timeout_seconds): Run workspace shell/Python
          commands (when allow_shell=True).
        - offload_to_file(filename, content): Write to offload dir
          (when allow_shell=False).
        - read_offloaded_file(filename, pattern): Read or search offload dir
          (when allow_shell=False).

    Args:
        context_dir: Directory for live context, offload, and backup files.
        context_filename: Optional filename for the live context file.
        steering_prompt: Optional extra guidance appended to CLM instructions.
        reminder_reserve_tokens: Warn to compact when remaining budget drops
            below this threshold.
        max_rollbacks: Maximum automatic rollbacks on budget overflow.
        allow_shell: Expose context_exec when True, offload tools when False.
        shell_timeout: Default timeout in seconds for context_exec.
        include_token_gauge: Append token-usage gauge to tool outputs.
        cleanup_on_exit: Remove temporary files on cleanup.
    """

    def __init__(
        self,
        context_dir: Optional[str] = None,
        context_filename: Optional[str] = None,
        steering_prompt: Optional[str] = None,
        reminder_reserve_tokens: int = DEFAULT_REMINDER_RESERVE_TOKENS,
        max_rollbacks: int = DEFAULT_MAX_ROLLBACKS,
        allow_shell: bool = True,
        shell_timeout: int = DEFAULT_SHELL_TIMEOUT,
        include_token_gauge: bool = True,
        cleanup_on_exit: bool = False,
    ):
        if reminder_reserve_tokens < 0:
            raise ValueError(
                f"reminder_reserve_tokens must be non-negative, got {reminder_reserve_tokens}"
            )
        if max_rollbacks < 0:
            raise ValueError(
                f"max_rollbacks must be non-negative, got {max_rollbacks}"
            )
        if shell_timeout < 1:
            raise ValueError(
                f"shell_timeout must be at least 1, got {shell_timeout}"
            )

        self._custom_context_dir = context_dir
        self._custom_context_filename = context_filename
        self.steering_prompt = steering_prompt
        self.reminder_reserve_tokens = reminder_reserve_tokens
        self.max_rollbacks = max_rollbacks
        self.allow_shell = allow_shell
        self.shell_timeout = shell_timeout
        self.include_token_gauge = include_token_gauge
        self.cleanup_on_exit = cleanup_on_exit

        self.agent: Any = None
        self._context_dir: Optional[str] = None
        self._context_file_path: Optional[str] = None
        self._offload_dir: Optional[str] = None
        self._backup_dir: Optional[str] = None
        self._last_synced_hash: Optional[str] = None
        self._last_synced_turns: List[ContextTurn] = []
        self._last_prompt_messages: List[Dict[str, Any]] = []
        self._last_token_count: int = 0
        self._snapshot_history: Optional[List[Dict[str, Any]]] = None
        self._snapshot_start: int = 0
        self._overflow_counter: int = 0
        self.stats = PrefixReuseStats()

    def bind_agent(self, agent: Any) -> None:
        """Bind this manager to an Agent and compute lazy workspace paths.

        Args:
            agent: Owning Agent instance.
        """
        self.agent = agent
        slug = _safe_slug(getattr(agent, "agent_name", "agent"))
        short_id = _safe_slug(str(getattr(agent, "id", "default")))[
            -12:
        ]

        base = self._custom_context_dir or os.path.join(
            tempfile.gettempdir(),
            "swarms_live_ctx",
            f"{slug}_{short_id}",
        )
        self._context_dir = os.path.abspath(base)
        filename = (
            self._custom_context_filename
            or f"LIVE_CTX_{slug}_{short_id}.txt"
        )
        self._context_file_path = os.path.join(
            self._context_dir, filename
        )
        self._offload_dir = os.path.join(
            self._context_dir, "ctx_offload"
        )
        self._backup_dir = os.path.join(
            self._context_dir, "compaction_backup"
        )

    @property
    def context_dir(self) -> str:
        """Directory holding the live context file and offload folder."""
        if self._context_dir is None:
            default = os.path.join(
                tempfile.gettempdir(), "swarms_live_ctx", "standalone"
            )
            self._context_dir = os.path.abspath(
                self._custom_context_dir or default
            )
        return self._context_dir

    @property
    def context_file_path(self) -> str:
        """Absolute path to this agent's editable live context file."""
        if self._context_file_path is None:
            name = (
                self._custom_context_filename or "LIVE_CTX_MAIN.txt"
            )
            self._context_file_path = os.path.join(
                self.context_dir, name
            )
        return self._context_file_path

    @property
    def offload_dir(self) -> str:
        """Absolute path to the offload directory for large blocks."""
        if self._offload_dir is None:
            self._offload_dir = os.path.join(
                self.context_dir, "ctx_offload"
            )
        return self._offload_dir

    @property
    def backup_dir(self) -> str:
        """Absolute path to the backup directory used before compactions."""
        if self._backup_dir is None:
            self._backup_dir = os.path.join(
                self.context_dir, "compaction_backup"
            )
        return self._backup_dir

    @property
    def context_length(self) -> int:
        """Effective token budget from the owning agent."""
        raw = getattr(self.agent, "context_length", None)
        return int(raw) if raw and int(raw) > 0 else 128000

    @property
    def model_name(self) -> str:
        """Tokenizer model name from the owning agent."""
        return getattr(self.agent, "model_name", None) or "gpt-5.4"

    @property
    def agent_name(self) -> str:
        """Name of the owning agent."""
        return getattr(self.agent, "agent_name", None) or "Agent"

    @property
    def user_name(self) -> str:
        """User label of the owning agent."""
        return getattr(self.agent, "user_name", None) or "Human"

    def _ensure_dirs(self) -> None:
        os.makedirs(self.context_dir, exist_ok=True)
        os.makedirs(self.offload_dir, exist_ok=True)

    def _write_atomic(self, path: str, content: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=parent, prefix=".ctx_tmp_", suffix=".txt"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _effective_reminder_reserve(self) -> int:
        return min(
            self.reminder_reserve_tokens,
            max(1, self.context_length // 4),
        )

    def _tokens(self, text: str) -> int:
        return _estimate_tokens(text, self.model_name)

    def build_system_prompt(self) -> str:
        """Build the CLM instructions describing the live context file.

        Returns:
            System prompt block explaining how to inspect and edit context.
        """
        tool_guidance = (
            "You can inspect or edit this file with read_context, "
            "edit_context, write_context, or run arbitrary Python and "
            "shell scripts via context_exec (where LIVE_CTX_PATH and "
            "CTX_OFFLOAD_DIR are set in the environment)."
            if self.allow_shell
            else "You can inspect or edit this file with read_context, "
            "edit_context, and write_context, and move large payloads "
            "to disk with offload_to_file and read_offloaded_file."
        )

        lines = [
            "## Auto Context Management (Context as a File)",
            f"Your live conversation context is mirrored to the editable file: {self.context_file_path}",
            f"Your context budget is {self.context_length:,} tokens. Use {self.offload_dir} to offload large outputs you may need later.",
            "Format: turns are separated by headers like [[CTX_TURN 1 role=user]], [[CTX_TURN 2 role=assistant]], or custom roles such as [[CTX_TURN 3 role=notes]].",
            "Synchronization: any edit you save to the live context file is immediately synchronized into your live context for the next turn. After editing, continue from your updated context without repeating already-completed tool calls. When you do not edit the file, new turns append normally and preserve prefix cache.",
            tool_guidance,
            "Timing: tool outputs are appended to the live context file after a tool batch finishes, so call read_context on a separate turn after other tools complete rather than in the same parallel batch.",
            "You have full freedom over how to manage your context: remove stale or verbose tool output, keep verbatim key facts, maintain compact progress trackers or ledgers, perform surgical in-place edits, or offload large blocks to disk and retrieve them on demand. Tool outputs report your current token usage as [context: ~used/budget tokens].",
        ]
        if self.steering_prompt and self.steering_prompt.strip():
            lines.append(
                "\n### Context Management Guidance\n"
                + self.steering_prompt.strip()
            )
        return "\n".join(lines)

    def _extract_active_messages(
        self, conversation: Any, start: int = 0
    ) -> List[Dict[str, Any]]:
        history = (
            getattr(conversation, "conversation_history", None) or []
        )
        messages: List[Dict[str, Any]] = []

        for row in history[start:]:
            if not isinstance(row, dict):
                continue
            role, content = row.get("role"), row.get("content")

            if "tool_results" in row:
                calls = row.get("tool_calls", [])
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": calls,
                    }
                )
                for call in calls:
                    cid = call.get("id", "")
                    fname = (call.get("function") or {}).get(
                        "name", "tool"
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": row["tool_results"].get(
                                cid,
                                f"(no result recorded for {fname})",
                            ),
                        }
                    )
            elif role in ("System", "Tool Executor"):
                continue
            elif role in _STANDARD_CHAT_ROLES:
                merged = {**(row.get("metadata") or {}), **row}
                entry: Dict[str, Any] = {
                    "role": merged["role"],
                    "content": merged.get("content"),
                }
                for key in ("name", "tool_calls", "tool_call_id"):
                    if merged.get(key) is not None:
                        entry[key] = merged[key]
                messages.append(entry)
            elif content is not None:
                text = str(content)
                if role == self.agent_name:
                    mapped = "assistant"
                elif role in (self.user_name, "User", "Human"):
                    mapped = "user"
                else:
                    mapped = str(role)
                    prefix = f"[{mapped}]\n"
                    if text.startswith(prefix):
                        text = text[len(prefix) :]
                messages.append({"role": mapped, "content": text})

        return messages

    def count_active_tokens(
        self, conversation: Any, start: int = 0
    ) -> int:
        """Count tokens in the active conversation slice.

        Args:
            conversation: Conversation holding the active turns.
            start: First row index to include.

        Returns:
            Estimated token count of the active context.
        """
        text = serialize_messages_to_context(
            self._extract_active_messages(conversation, start=start)
        )
        self._last_token_count = self._tokens(text)
        return self._last_token_count

    def sync_to_file(self, conversation: Any, start: int = 0) -> str:
        """Mirror the active conversation context to the live context file.

        Args:
            conversation: Conversation to serialize.
            start: First row index to include in the live context.

        Returns:
            Serialized file text written to disk.
        """
        self._ensure_dirs()
        text = serialize_messages_to_context(
            self._extract_active_messages(conversation, start=start)
        )
        self._write_atomic(self.context_file_path, text)
        self._last_synced_hash = _hash_text(text)
        self._last_synced_turns = parse_context_file(text)
        self._last_token_count = self._tokens(text)
        return text

    def _read_changed_text(self) -> Optional[str]:
        path = self.context_file_path
        last = self._last_synced_hash
        if last is None or not os.path.exists(path):
            return None
        try:
            text = _read_text(path)
        except OSError:
            return None
        return text if _hash_text(text) != last else None

    def has_file_changed(self) -> bool:
        """Return True if the live context file differs from the last sync.

        Returns:
            True when the file exists on disk and its hash changed.
        """
        return self._read_changed_text() is not None

    @staticmethod
    def _count_preserved_prefix(
        old_turns: List[ContextTurn], new_turns: List[ContextTurn]
    ) -> int:
        preserved = 0
        for old_t, new_t in zip(old_turns, new_turns):
            if (
                old_t.role == new_t.role
                and old_t.content == new_t.content
            ):
                preserved += 1
            else:
                break
        return preserved

    def sync_from_file(
        self,
        conversation: Any,
        start: int = 0,
        tool_observation: Optional[str] = None,
    ) -> Optional[ContextEditRecord]:
        """Synchronize edits from the live context file back into memory.

        Args:
            conversation: Conversation to update in place.
            start: Starting index of the active slice inside conversation.
            tool_observation: Optional tool output appended after sync.

        Returns:
            ContextEditRecord describing the sync, or None if unchanged.
        """
        edited_text = self._read_changed_text()
        if edited_text is None:
            return None

        tokens_before = self._last_token_count
        old_turns = list(self._last_synced_turns)
        new_turns = parse_context_file(edited_text) or [
            ContextTurn("1", "user", "[Context cleared by agent.]")
        ]
        preserved = self._count_preserved_prefix(old_turns, new_turns)
        new_rows = turns_to_conversation_rows(
            new_turns, self.agent_name, self.user_name
        )

        tokens_after = self._tokens(edited_text)
        budget = self.context_length
        pct = (
            (tokens_after / float(budget) * 100.0) if budget else 0.0
        )
        note = (
            f"[AutoContextManagement] Context synced: {tokens_before:,} -> "
            f"{tokens_after:,} / {budget:,} tokens ({pct:.1f}%). Continue "
            f"from your updated context without repeating already-completed "
            f"tool calls."
        )
        if (
            budget - tokens_after
            <= self._effective_reminder_reserve()
        ):
            note += (
                f" Still near budget ({tokens_after:,}/{budget:,}): "
                f"compact or offload more from {self.context_file_path}."
            )

        if tool_observation is not None:
            obs = (
                f"{note}\n{tool_observation}"
                if tool_observation.strip()
                else note
            )
            new_rows.append(
                {
                    "role": "user",
                    "content": obs,
                    "timestamp": _now_iso(),
                }
            )

        history = conversation.conversation_history
        prefix = (
            [
                row
                for row in history[:1]
                if isinstance(row, dict)
                and row.get("role") == "System"
            ]
            if start == 0
            else history[:start]
        )
        conversation.conversation_history = prefix + new_rows
        _invalidate_cache(conversation)

        self.stats.edits_count += 1
        self.stats.tokens_reclaimed += tokens_before - tokens_after
        record = ContextEditRecord(
            step=self.stats.edits_count,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            turns_before=len(old_turns),
            turns_after=len(new_turns),
            preserved_prefix_turns=preserved,
        )
        self.stats.edit_history.append(record)

        # Re-mirror so disk state and hash match the synced conversation.
        self.sync_to_file(conversation, start=start)
        logger.info(
            f"[AutoContextManagement] Synced edit #{record.step} for "
            f"'{self.agent_name}': {tokens_before} -> {tokens_after} tokens"
        )
        return record

    def format_context_gauge(
        self, conversation: Any, start: int = 0
    ) -> str:
        """Format the token-usage readout and optional near-budget reminder.

        Args:
            conversation: Conversation to measure.
            start: Starting row index of the active slice.

        Returns:
            Compact gauge string for appending to tool outputs.
        """
        used = self.count_active_tokens(conversation, start=start)
        budget = self.context_length
        pct = (used / float(budget) * 100.0) if budget else 0.0
        gauge = f"[context: ~{used:,}/{budget:,} tokens ({pct:.1f}%)]"
        remaining = budget - used
        if remaining <= self._effective_reminder_reserve():
            gauge += (
                f"\n[context budget reminder: only ~{max(0, remaining):,} "
                f"tokens left before the {budget:,}-token limit. Edit "
                f"{self.context_file_path} to compact or offload old "
                f"context to {self.offload_dir} before continuing.]"
            )
        return gauge

    def snapshot(self, conversation: Any, start: int = 0) -> None:
        """Capture a pre-turn snapshot so an overflowing turn can roll back.

        Args:
            conversation: Conversation to snapshot.
            start: Active slice start index.
        """
        self._snapshot_history = copy.deepcopy(
            conversation.conversation_history
        )
        self._snapshot_start = start

    def is_over_budget(
        self, conversation: Any, start: int = 0
    ) -> bool:
        """Return True when active context tokens exceed context_length.

        Args:
            conversation: Conversation to measure.
            start: Active slice start index.

        Returns:
            True if active tokens exceed the configured budget.
        """
        return (
            self.count_active_tokens(conversation, start=start)
            > self.context_length
        )

    @staticmethod
    def is_overflow_error(error: BaseException) -> bool:
        """Return True if an exception indicates context window overflow.

        Args:
            error: Exception raised by a model call.

        Returns:
            True when the error message or chained cause signals overflow.
        """
        current: Optional[BaseException] = error
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            name = type(current).__name__.lower()
            msg = str(current).lower()
            if (
                "contextwindow" in name
                or "contextlength" in name
                or any(m in msg for m in CONTEXT_OVERFLOW_MARKERS)
            ):
                return True
            current = current.__cause__ or current.__context__
        return False

    def rollback_last_turn(
        self, conversation: Any, reason: str = ""
    ) -> bool:
        """Roll back the last turn after a context-budget overflow.

        Args:
            conversation: Conversation to roll back in place.
            reason: Optional short description of the overflow.

        Returns:
            True if the rollback succeeded, False if blocked by budget.
        """
        if (
            self._snapshot_history is None
            or self.stats.rollbacks_count >= self.max_rollbacks
        ):
            return False

        self._ensure_dirs()
        dropped = conversation.conversation_history[
            len(self._snapshot_history) :
        ]
        self._overflow_counter += 1
        offload_path = os.path.join(
            self.offload_dir,
            f"overflow_turn_{self._overflow_counter}.txt",
        )
        if dropped:
            self._write_atomic(
                offload_path,
                json.dumps(dropped, indent=2, default=str),
            )

        conversation.conversation_history = copy.deepcopy(
            self._snapshot_history
        )
        _invalidate_cache(conversation)
        self.stats.rollbacks_count += 1
        # Prevent repeated rollbacks to the exact same state without progress.
        self._snapshot_history = None

        parts = [
            f"[AutoContextManagement] The previous turn exceeded the "
            f"{self.context_length:,}-token context budget and was rolled "
            f"back (rollback {self.stats.rollbacks_count}/{self.max_rollbacks})."
        ]
        if dropped:
            parts.append(
                f"The dropped output was saved to {offload_path}."
            )
        if reason:
            parts.append(f"Details: {reason[:200]}")
        parts.append(
            f"Compact your live context file at {self.context_file_path} before continuing."
        )

        conversation.conversation_history.append(
            {
                "role": "user",
                "content": " ".join(parts),
                "timestamp": _now_iso(),
            }
        )
        self.sync_to_file(conversation, start=self._snapshot_start)
        logger.warning(
            f"[AutoContextManagement] Rolled back overflowing turn for "
            f"'{self.agent_name}' ({self.stats.rollbacks_count}/{self.max_rollbacks})"
        )
        return True

    def record_turn_metrics(
        self, messages: List[Dict[str, Any]]
    ) -> None:
        """Record prompt and prefix-reuse token counts for the upcoming call.

        Args:
            messages: Exact message list about to be sent to the model.
        """
        cur_ser = [
            json.dumps(m, sort_keys=True, default=str)
            for m in messages
        ]
        prev_ser = [
            json.dumps(m, sort_keys=True, default=str)
            for m in self._last_prompt_messages
        ]
        matched = 0
        for cur, prev in zip(cur_ser, prev_ser):
            if cur == prev:
                matched += 1
            else:
                break

        prompt_tok = sum(self._tokens(item) for item in cur_ser)
        reused_tok = sum(
            self._tokens(item) for item in cur_ser[:matched]
        )
        self.stats.total_turns += 1
        self.stats.total_prompt_tokens += prompt_tok
        self.stats.total_reused_prefix_tokens += reused_tok
        self.stats.total_reprefilled_tokens += max(
            0, prompt_tok - reused_tok
        )
        self._last_prompt_messages = copy.deepcopy(messages)

    def before_llm_call(
        self, conversation: Any, start: int = 0
    ) -> bool:
        """Sync file state, guard against overflow, and snapshot before a call.

        Args:
            conversation: Conversation holding the live history.
            start: Starting row index of the active slice.

        Returns:
            True if the conversation was modified by an edit or rollback.
        """
        modified = False
        if self.has_file_changed():
            modified = (
                self.sync_from_file(conversation, start=start)
                is not None
            )
        else:
            self.sync_to_file(conversation, start=start)

        if self.is_over_budget(
            conversation, start=start
        ) and self.rollback_last_turn(
            conversation,
            reason=f"active context exceeded {self.context_length} tokens",
        ):
            modified = True

        self.record_turn_metrics(
            self._extract_active_messages(conversation, start=start)
        )
        self.snapshot(conversation, start=start)
        return modified

    def after_tool_calls(
        self,
        conversation: Any,
        turn_calls: List[Dict[str, Any]],
        turn_results: Dict[str, Any],
        start: int = 0,
    ) -> bool:
        """Synchronize any model edits made during tool execution.

        Args:
            conversation: Conversation holding the live history.
            turn_calls: Tool calls executed in this turn.
            turn_results: Mapping from tool call id to tool result.
            start: Starting row index of the active slice.

        Returns:
            True if an edit was synced from the live context file.
        """
        if self.has_file_changed():
            obs = "\n".join(
                f"[{call.get('name', 'tool')}] {turn_results[call.get('id', '')]}"
                for call in turn_calls
                if call.get("id", "") in turn_results
            )
            self.sync_from_file(
                conversation, start=start, tool_observation=obs
            )
            return True

        if turn_calls:
            names = [call.get("name", "") for call in turn_calls]
            notes: List[str] = []
            if (
                len(names) > 1
                and "read_context" in names
                and any(n not in self.tool_names() for n in names)
            ):
                notes.append(
                    "[AutoContextManagement note: read_context ran "
                    "before the other tool calls in this batch were "
                    "appended to the context file; the file now "
                    "includes those new outputs.]"
                )
            if self.include_token_gauge:
                notes.append(
                    self.format_context_gauge(
                        conversation, start=start
                    )
                )
            if notes:
                suffix = "\n".join(notes)
                last_id = turn_calls[-1].get("id")
                for row in reversed(
                    conversation.conversation_history
                ):
                    if (
                        "tool_results" in row
                        and last_id in row["tool_results"]
                    ):
                        row["tool_results"][
                            last_id
                        ] = f"{row['tool_results'][last_id]}\n{suffix}"
                        _invalidate_cache(conversation)
                        break

        self.sync_to_file(conversation, start=start)
        return False

    def read_context(
        self,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> str:
        """Read lines from your live context file with line numbers and token stats.

        Args:
            start_line: Optional 1-based starting line number.
            end_line: Optional 1-based ending line number (inclusive).

        Returns:
            Numbered lines from the live context file.
        """
        path = self.context_file_path
        if not os.path.exists(path):
            return (
                f"Live context file does not exist yet at {path} "
                f"(0 / {self.context_length:,} tokens)."
            )

        text = _read_text(path)
        lines = text.splitlines()
        total = len(lines)
        first = (
            max(1, int(start_line)) if start_line is not None else 1
        )
        last = (
            min(total, int(end_line))
            if end_line is not None
            else total
        )
        selected = [
            f"{idx}: {lines[idx - 1]}"
            for idx in range(first, last + 1)
            if 1 <= idx <= total
        ]
        tokens = self._tokens(text)
        header = (
            f"File: {path} (lines {first}-{last} of {total}, "
            f"~{tokens:,}/{self.context_length:,} tokens)"
        )
        return header + "\n" + "\n".join(selected)

    def write_context(
        self, content: str, backup: bool = False
    ) -> str:
        """Overwrite your live context file with new content that syncs next turn.

        Args:
            content: Complete new content for the live context file.
            backup: Save a timestamped backup before overwriting when True.

        Returns:
            Confirmation with before and after token counts.
        """
        self._ensure_dirs()
        path = self.context_file_path
        old_tokens, backup_note = 0, ""

        if os.path.exists(path):
            old_text = _read_text(path)
            old_tokens = self._tokens(old_text)
            if backup:
                os.makedirs(self.backup_dir, exist_ok=True)
                stamp = datetime.datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )
                backup_path = os.path.join(
                    self.backup_dir, f"ctx_backup_{stamp}.txt"
                )
                self._write_atomic(backup_path, old_text)
                backup_note = f" Backup saved to {backup_path}."

        self._write_atomic(path, content)
        new_tokens = self._tokens(content)
        return (
            f"Updated {path}: ~{old_tokens:,} -> ~{new_tokens:,} / "
            f"{self.context_length:,} tokens.{backup_note}"
        )

    def edit_context(
        self,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        """Surgically replace text in your live context file in place.

        Args:
            old_text: Exact substring to replace in the live context file.
            new_text: Replacement text, or an empty string to delete it.
            replace_all: Replace every occurrence when True.

        Returns:
            Confirmation with before and after token counts.
        """
        path = self.context_file_path
        if not os.path.exists(path):
            return f"Error: live context file not found at {path}."
        if not old_text:
            return "Error: old_text cannot be empty."

        current = _read_text(path)
        count = current.count(old_text)
        if count == 0:
            return (
                "Error: old_text not found in the live context file. "
                "Call read_context to inspect the exact text."
            )
        if count > 1 and not replace_all:
            return (
                f"Error: old_text matched {count} locations. Provide "
                "more surrounding context or set replace_all=True."
            )

        updated = (
            current.replace(old_text, new_text)
            if replace_all
            else current.replace(old_text, new_text, 1)
        )
        old_tok = self._tokens(current)
        new_tok = self._tokens(updated)
        self._write_atomic(path, updated)
        replaced = count if replace_all else 1
        return (
            f"Replaced {replaced} occurrence(s) in {path}: "
            f"~{old_tok:,} -> ~{new_tok:,} / {self.context_length:,} tokens."
        )

    def context_exec(
        self, command: str, timeout_seconds: Optional[int] = None
    ) -> str:
        """Run a bash or Python command in your live context workspace.

        Environment variables LIVE_CTX_PATH, CTX_OFFLOAD_DIR, and
        CTX_BACKUP_DIR point to your live context file and folders.

        Args:
            command: Shell or python3 command to execute.
            timeout_seconds: Optional timeout override in seconds.

        Returns:
            Exit code and captured stdout or stderr.
        """
        rejection = _check_shell_command(command)
        if rejection:
            return f"Error: {rejection}"

        self._ensure_dirs()
        timeout = (
            max(1, int(timeout_seconds))
            if timeout_seconds is not None
            else self.shell_timeout
        )
        env = {
            **os.environ,
            "LIVE_CTX_PATH": self.context_file_path,
            "CTX_OFFLOAD_DIR": self.offload_dir,
            "CTX_BACKUP_DIR": self.backup_dir,
        }
        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.context_dir,
                env=env,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                f"Error: command timed out after {timeout} seconds."
            )
        except Exception as error:
            return f"Error executing command: {error}"

        parts = [f"exit_code: {proc.returncode}"]
        if proc.stdout:
            parts.append(f"stdout:\n{proc.stdout}")
        if proc.stderr:
            parts.append(f"stderr:\n{proc.stderr}")
        if not proc.stdout and not proc.stderr:
            parts.append("(no output)")

        output = "\n".join(parts)
        if len(output) > DEFAULT_SHELL_MAX_OUTPUT_CHARS:
            return (
                output[:DEFAULT_SHELL_MAX_OUTPUT_CHARS]
                + "\n...[output truncated]..."
            )
        return output

    def _resolve_offload_path(self, filename: str) -> str:
        self._ensure_dirs()
        safe = os.path.basename(str(filename or "").strip())
        if not safe or safe in (".", ".."):
            raise ValueError(
                f"Invalid offload filename: {filename!r}"
            )
        return os.path.join(self.offload_dir, safe)

    def offload_to_file(self, filename: str, content: str) -> str:
        """Store a large block of text in your offload directory on disk.

        Args:
            filename: Name of the file to write inside the offload folder.
            content: Text payload to store.

        Returns:
            Confirmation containing the saved file path.
        """
        try:
            target = self._resolve_offload_path(filename)
        except ValueError as error:
            return f"Error: {error}"
        self._write_atomic(target, content)
        return f"Offloaded {len(content)} characters to {target}."

    def read_offloaded_file(
        self, filename: str, pattern: Optional[str] = None
    ) -> str:
        """Read or regex-search a previously offloaded file from disk.

        Args:
            filename: Name of the file inside the offload folder.
            pattern: Optional regular expression to filter lines.

        Returns:
            Matching lines or full file content.
        """
        try:
            target = self._resolve_offload_path(filename)
        except ValueError as error:
            return f"Error: {error}"
        if not os.path.exists(target):
            return f"Error: offloaded file not found: {target}"

        text = _read_text(target)
        if not pattern:
            return text

        try:
            regex = re.compile(pattern)
        except re.error as error:
            return f"Error: invalid regex {pattern!r}: {error}"
        matches = [
            f"{idx}: {line}"
            for idx, line in enumerate(text.splitlines(), start=1)
            if regex.search(line)
        ]
        return (
            "\n".join(matches)
            if matches
            else f"No matches for {pattern!r} in {target}."
        )

    def get_tools(self) -> List[Callable[..., str]]:
        """Build the callable tool functions bound to this manager.

        Returns:
            List of Python tool callables for Agent registration.
        """
        tools: List[Callable[..., str]] = [
            self.read_context,
            self.edit_context,
            self.write_context,
        ]
        if self.allow_shell:
            tools.append(self.context_exec)
        else:
            tools.extend(
                [self.offload_to_file, self.read_offloaded_file]
            )
        return tools

    def tool_names(self) -> frozenset:
        """Return the set of tool function names exposed by this manager.

        Returns:
            Frozenset of tool names.
        """
        return frozenset(tool.__name__ for tool in self.get_tools())

    def list_workspace_context_files(self) -> List[str]:
        """List all live context files coexisting in context_dir.

        Returns:
            Sorted list of absolute paths matching LIVE_CTX_*.txt.
        """
        if not os.path.isdir(self.context_dir):
            return []
        return sorted(
            os.path.join(self.context_dir, name)
            for name in os.listdir(self.context_dir)
            if name.startswith("LIVE_CTX_") and name.endswith(".txt")
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return context-management and prefix-reuse telemetry.

        Returns:
            Dictionary of paths, token usage, edit counts, and prefix reuse.
        """
        budget = self.context_length
        used = self._last_token_count
        return {
            "context_file_path": self.context_file_path,
            "offload_dir": self.offload_dir,
            "context_length": budget,
            "current_tokens": used,
            "usage_ratio": (
                used / float(budget) if budget > 0 else 0.0
            ),
            "prefix_reuse_rate": (
                self.stats.total_reused_prefix_tokens
                / float(self.stats.total_prompt_tokens)
                if self.stats.total_prompt_tokens > 0
                else 0.0
            ),
            **asdict(self.stats),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration and stats for Agent.to_dict().

        Returns:
            JSON-serializable dictionary describing this manager.
        """
        return {
            "context_dir": self.context_dir,
            "context_file_path": self.context_file_path,
            "offload_dir": self.offload_dir,
            "steering_prompt": self.steering_prompt,
            "reminder_reserve_tokens": self.reminder_reserve_tokens,
            "max_rollbacks": self.max_rollbacks,
            "allow_shell": self.allow_shell,
            "shell_timeout": self.shell_timeout,
            "include_token_gauge": self.include_token_gauge,
            "stats": self.get_stats(),
        }

    def cleanup(self) -> None:
        """Remove this agent's live context file and temporary workspace."""
        if self._context_file_path and os.path.exists(
            self._context_file_path
        ):
            try:
                os.remove(self._context_file_path)
            except OSError:
                pass

        # Only delete the whole directory when we created the default temp dir.
        if (
            self._custom_context_dir is None
            and self._context_dir
            and os.path.isdir(self._context_dir)
        ):
            try:
                shutil.rmtree(self._context_dir)
            except OSError:
                pass

        self._last_synced_hash = None
        self._last_synced_turns = []
