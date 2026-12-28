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

_PLAIN_KEYWORDS = {
    "type",
    "title",
    "description",
    "default",
    "required",
    "enum",
    "const",
    "$ref",
}

_NOT_BESIDE_ANY_OF = {
    "properties",
    "required",
    "items",
    "allOf",
    "enum",
    "const",
    "format",
    "pattern",
    "minItems",
    "$ref",
}

_UNSUPPORTED_REGEX = re.compile(r"\(\?|\\[bB1-9]")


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


def _is_supported(keyword: str, value: Any) -> bool:
    """Return whether Claude accepts a keyword that holds no other schema.

    Args:
        keyword: The JSON schema keyword.
        value: Its value.

    Returns:
        True if it can be sent as it is.
    """
    if keyword == "format":
        return value in _STRING_FORMATS
    if keyword == "minItems":
        return value <= 1
    if keyword == "pattern":
        return _UNSUPPORTED_REGEX.search(value) is None
    return keyword in _PLAIN_KEYWORDS


def _supported_schema(schema: Any) -> Any:
    """Rewrite a JSON schema into the subset Claude accepts.

    A keyword Claude rejects moves into the description, as in Anthropic's own
    SDKs. An object with fixed fields takes no others, because Claude allows
    none.

    Args:
        schema: The schema, or a boolean schema, which is returned as it is.

    Returns:
        A new schema.

    Raises:
        ValueError: If an object has no fixed fields, such as a dict field.
    """
    if not isinstance(schema, dict):
        return schema

    if "type" not in schema and (
        "properties" in schema or "additionalProperties" in schema
    ):
        schema = {"type": "object", **schema}

    result, moved = {}, []
    for key, value in schema.items():
        if key in ("properties", "$defs", "definitions"):
            result[key] = {
                name: _supported_schema(part)
                for name, part in value.items()
            }
        elif key == "allOf":
            result[key] = [_supported_schema(part) for part in value]
        elif key in (
            "anyOf",
            "oneOf",
        ) and _NOT_BESIDE_ANY_OF.isdisjoint(schema):
            result["anyOf"] = [
                _supported_schema(
                    part
                    if "type" not in schema or "$ref" in part
                    else {"type": schema["type"], **part}
                )
                for part in value
            ]
        elif key == "items":
            result[key] = _supported_schema(value)
        elif _is_supported(key, value):
            result[key] = value
        elif key not in ("additionalProperties", "discriminator"):
            moved.append(f"{key}: {value}")

    if "anyOf" in result:
        result.pop("type", None)

    kind = result.get("type")
    if kind == "object" or (
        isinstance(kind, list) and "object" in kind
    ):
        is_open = schema.get(
            "additionalProperties", "properties" not in schema
        )
        if (
            is_open is not False
            and not schema.get("properties")
            and "allOf" not in schema
        ):
            raise ValueError(
                "Claude cannot return an object without fixed fields, "
                "such as a dict. Use a list of key and value pairs. "
                f"Schema: {schema}"
            )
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

    Raises:
        ValueError: If the schema holds an object without fixed fields.
    """
    if not rejects_forced_tool(params.get("model") or ""):
        return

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

    if schema is None:
        return

    del params["response_format"]
    params["output_config"] = {
        **(params.get("output_config") or {}),
        "format": {
            "type": "json_schema",
            "schema": _supported_schema(schema),
        },
    }
