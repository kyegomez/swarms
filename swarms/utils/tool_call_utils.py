import ast
import json
from collections.abc import Iterable
from contextlib import suppress
from typing import Any


class ToolCalls(list):
    """The tool calls of one reply, and the text written beside them.

    Args:
        calls: The tool calls.
        text: The text written beside them.
    """

    def __init__(
        self, calls: Iterable[Any] = (), text: str = ""
    ) -> None:
        super().__init__(calls)
        self.text = text


def attach_text(calls: Any, text: Any) -> Any:
    """Keep the text of a reply on the tool calls made beside it.

    Args:
        calls: A list of tool calls, or one tool call.
        text: The content of the reply.

    Returns:
        A ToolCalls list holding both, or the calls unchanged when the
        reply had no text.
    """
    if not isinstance(text, str) or not text.strip():
        return calls
    return ToolCalls(
        calls if isinstance(calls, list) else [calls], text
    )


def _as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        with suppress(Exception):
            dumped = value.model_dump()
            if isinstance(dumped, dict):
                return dumped
    raw = getattr(value, "__dict__", None)
    return dict(raw) if isinstance(raw, dict) else None


def _decode(value: str, literal: bool) -> Any:
    with suppress(json.JSONDecodeError):
        return json.loads(value)
    if literal:
        with suppress(ValueError, SyntaxError):
            return ast.literal_eval(value)
    return None


def _collect(item: Any, calls: list[dict[str, Any]]) -> None:
    mapping = _as_dict(item)
    if mapping is None:
        return
    nested = mapping.get("tool_calls") or mapping.get("toolCalls")
    if nested:
        for call in nested:
            _collect(call, calls)
        return
    fn = _as_dict(mapping.get("function")) or mapping
    name = fn.get("name") or mapping.get("name")
    if not name:
        return
    args = fn.get("arguments", fn.get("parameters", {}))
    if isinstance(args, str):
        args = _decode(args, False) if args else {}
    parsed = args if isinstance(args, dict) else {}
    calls.append({"name": name, "arguments": parsed})


def normalize_tool_calls(
    response: Any,
    allow_literal_eval: bool = False,
) -> list[dict[str, Any]]:
    """Flatten raw LLM tool-call output into name and arguments dicts.

    Args:
        response: Raw tool call, list, assistant message, JSON, or object.
        allow_literal_eval: Also accept Python repr strings.

    Returns:
        A list of dicts with name and arguments keys.
    """
    if isinstance(response, str):
        response = _decode(response, allow_literal_eval)
    if response is None:
        return []
    items = (
        response
        if isinstance(response, (list, tuple))
        else [response]
    )
    calls: list[dict[str, Any]] = []
    for item in items:
        _collect(item, calls)
    return calls


def first_tool_call_args(
    tool_output: Any,
    allow_literal_eval: bool = False,
) -> dict[str, Any]:
    """Return parsed arguments for the first tool call, or empty dict.

    Args:
        tool_output: Raw provider output from a tool invocation.
        allow_literal_eval: Also accept Python repr strings.

    Returns:
        The first call's arguments dict, or an empty dict if missing.
    """
    calls = normalize_tool_calls(
        tool_output, allow_literal_eval=allow_literal_eval
    )
    return calls[0]["arguments"] if calls else {}
