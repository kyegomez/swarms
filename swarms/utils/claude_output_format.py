import re
from typing import Any

from pydantic import BaseModel

_CLAUDE_MODEL = re.compile(
    r"^(?:anthropic/|vertex_ai/)?claude-(?!haiku)[a-z]+-(\d+)-(\d{1,2})(?!\d)"
)

_STRING_FORMATS = {
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
}

_UNSUPPORTED = {
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
}


def rejects_forced_tool(model: str) -> bool:
    """Return whether the model answers a forced tool choice with a 400.

    Anthropic documents this for Opus, Sonnet, Fable and Mythos from 5.1 on.

    Args:
        model: The model name, bare or on the anthropic or vertex_ai route.

    Returns:
        True if a tool cannot be forced on the model.
    """
    match = _CLAUDE_MODEL.match(model.lower())
    return match is not None and tuple(map(int, match.groups())) >= (
        5,
        1,
    )


def _supported_schema(schema: Any) -> Any:
    """Rewrite a JSON schema into the subset Claude accepts.

    A constraint Claude rejects moves into the description, as in Anthropic's
    own SDKs.

    Args:
        schema: The schema, or a boolean schema, which is returned as it is.

    Returns:
        A new schema.
    """
    if not isinstance(schema, dict):
        return schema

    result, moved = {}, []
    for key, value in schema.items():
        if key in ("properties", "$defs", "definitions"):
            result[key] = {
                name: _supported_schema(part)
                for name, part in value.items()
            }
        elif key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            target = "anyOf" if key == "oneOf" else key
            result[target] = [
                _supported_schema(part) for part in value
            ]
        elif key == "items":
            result[key] = _supported_schema(value)
        elif (
            key in _UNSUPPORTED
            or (key == "minItems" and value > 1)
            or (key == "format" and value not in _STRING_FORMATS)
        ):
            moved.append(f"{key}: {value}")
        elif key != "discriminator":
            result[key] = value

    if result.get("type") == "object":
        result["additionalProperties"] = False
    if moved:
        note = "{" + ", ".join(moved) + "}"
        result["description"] = (
            f"{result.get('description', '')} {note}".strip()
        )
    return result


def use_native_output_format(params: dict) -> None:
    """Send response_format as output_config.format where a forced tool fails.

    litellm turns response_format into a forced tool call for Claude, which
    these models reject. A format without a schema is left alone.

    Args:
        params: Completion parameters, changed in place.
    """
    response_format = params.get("response_format")
    if isinstance(response_format, type) and issubclass(
        response_format, BaseModel
    ):
        schema = response_format.model_json_schema()
    elif isinstance(response_format, dict):
        schema = (response_format.get("json_schema") or {}).get(
            "schema"
        )
    else:
        schema = None

    if schema is None or not rejects_forced_tool(
        params.get("model") or ""
    ):
        return

    del params["response_format"]
    params["output_config"] = {
        **(params.get("output_config") or {}),
        "format": {
            "type": "json_schema",
            "schema": _supported_schema(schema),
        },
    }
