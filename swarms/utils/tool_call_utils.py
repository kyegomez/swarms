import ast
import json
from contextlib import suppress
from typing import Any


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
    with suppress(ValueError, RecursionError):
        return json.loads(value)
    if literal:
        with suppress(
            ValueError,
            TypeError,
            SyntaxError,
            MemoryError,
            RecursionError,
        ):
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
