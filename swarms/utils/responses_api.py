import os
from collections import OrderedDict
from typing import Any, List, Union

from swarms.utils.tool_call_utils import _as_dict

# RouteHub's completion never sends these, so neither does this.
_NOT_SENT = frozenset(
    "background context_management conversation include "
    "instructions max_tool_calls metadata previous_response_id "
    "prompt reasoning text truncation".split()
)

# Options and variables that pick the model, account and host.
_ACCOUNT = (
    "model api_key api_base base_url organization headers "
    "extra_headers OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE "
    "OPENAI_ORG_ID OPENAI_PROJECT_ID".split()
)

# Replies that called tools, to send back with the tools' results.
_TURNS = OrderedDict()
_MAX_TURNS = 1024


def _tool_calls(message: dict) -> List[dict]:
    """Return a message's tool calls as dicts."""
    return [_as_dict(c) for c in message.get("tool_calls") or []]


def can_convert(params: dict) -> bool:
    """Tell whether this module can convert a chat call.

    Args:
        params (dict): Chat completion parameters.

    Returns:
        bool: False for streams, background calls, mocks, other
            providers, and tools or messages of other kinds.
    """
    extra_body = params.get("extra_body") or {}
    messages = [_as_dict(m) for m in params.get("messages") or []]
    calls = [call for m in messages for call in _tool_calls(m)]
    return (
        bool(messages)
        and not params.get("stream")
        and not params.get("functions")
        and not extra_body.get("stream")
        and not extra_body.get("background")
        and params.get("mock_response") is None
        and params.get("custom_llm_provider") in (None, "openai")
        and all(
            tool.get("type", "function") == "function"
            for tool in [*(params.get("tools") or []), *calls]
        )
        and not any(
            message["role"] == "function"
            or message.get("function_call")
            for message in messages
        )
    )


def flatten_tools(params: dict) -> None:
    """Put chat tools and a forced tool choice in Responses API form.

    Args:
        params (dict): Call parameters, changed in place.
    """
    params["tools"] = [
        (
            {"type": "function", **tool["function"]}
            if isinstance(tool.get("function"), dict)
            else tool
        )
        for tool in params["tools"]
    ]

    choice = params.get("tool_choice")
    if isinstance(choice, dict) and isinstance(
        choice.get("function"), dict
    ):
        name = choice["function"].get("name")
        params["tools"] = [
            tool
            for tool in params["tools"]
            if tool.get("name") == name
        ]
        params["tool_choice"] = "required"


def _content(message: dict) -> Union[str, List[dict]]:
    """Convert a chat message's content to Responses API parts."""
    content = message.get("content") or ""
    if message["role"] == "assistant":
        if not isinstance(content, str):
            content = "".join(
                part.get("text") or part.get("refusal") or ""
                for part in content
            )
        return content + (message.get("refusal") or "")
    if isinstance(content, str):
        return content

    parts = []
    for part in content:
        kind = part.get("type")
        value = part.get(kind)
        if kind == "text":
            parts.append({"type": "input_text", "text": value})
        elif kind == "image_url":
            image = (
                {"url": value} if isinstance(value, str) else value
            )
            parts.append(
                {
                    "type": "input_image",
                    "image_url": image["url"],
                    "detail": image.get("detail", "auto"),
                }
            )
        elif kind == "file":
            parts.append({"type": "input_file", **value})
        else:
            parts.append(part)
    return parts


def _turn_key(params: dict, calls: List[dict]) -> tuple:
    """Name a turn by its account, host and exact tool calls."""
    return (
        params.get("client"),
        *(
            str(params.get(name) or os.environ.get(name))
            for name in _ACCOUNT
        ),
        *(
            (
                call["id"],
                call["function"]["name"],
                call["function"]["arguments"],
            )
            for call in calls
        ),
    )


def _input_items(params: dict) -> List[dict]:
    """Convert chat messages to Responses API input items."""
    items = []
    for message in map(_as_dict, params["messages"]):
        content = _content(message)
        calls = _tool_calls(message)
        text, turn = _TURNS.get(_turn_key(params, calls), ("", None))

        # Reasoning only counts in the turn it came from, unchanged.
        if turn and content in ("", text):
            items.extend(turn)
            continue

        if message["role"] == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": content,
                }
            )
        elif content or not calls:
            items.append(
                {"role": message["role"], "content": content}
            )

        for call in calls:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
    return items


def _text_format(response_format: Any) -> dict:
    """Convert a chat response_format to a text format."""
    if isinstance(response_format, type):
        from openai import pydantic_function_tool

        # The SDK's public way to a strict schema for a model class.
        tool = pydantic_function_tool(response_format)["function"]
        return {
            "type": "json_schema",
            "name": tool["name"],
            "strict": True,
            "schema": tool["parameters"],
        }

    schema = response_format.get("json_schema") or {}
    return {"type": response_format["type"], **schema}


def responses_request(params: dict) -> dict:
    """Convert chat completion parameters to Responses API parameters.

    Args:
        params (dict): Chat completion parameters.

    Returns:
        dict: Parameters for the Responses API.
    """
    request = {
        name: value
        for name, value in params.items()
        if name not in _NOT_SENT
    }
    request["input"] = _input_items(params)
    del request["messages"]

    max_tokens = request.pop("max_tokens", None)
    limit = request.pop("max_completion_tokens", None)
    request["max_output_tokens"] = (
        max_tokens if limit is None else limit
    )

    # Left out, store and strict are on here, unlike in chat.
    if request.get("store") is None:
        request["store"] = False
    if request.get("tools"):
        flatten_tools(request)
        request["tools"] = [
            {"strict": False, **tool} for tool in request["tools"]
        ]

    effort = request.pop("reasoning_effort", None)
    if effort not in (None, "None"):
        request["reasoning"] = {"effort": effort}

    response_format = request.pop("response_format", None)
    if response_format is not None:
        request["text"] = {"format": _text_format(response_format)}

    return request


def chat_completion(response: Any, request: dict) -> Any:
    """Convert a Responses API reply to a chat completion.

    Args:
        response (Any): The Response object.
        request (dict): The parameters the call was made with.

    Returns:
        Any: A ChatCompletion with the text, tool calls and usage.

    Raises:
        RuntimeError: If the reply failed or isn't finished.
    """
    from openai.types.chat import ChatCompletion

    finished = response.status in (None, "completed", "incomplete")
    if response.error is not None or not finished:
        raise RuntimeError(
            f"The model's reply is {response.status}: "
            f"{response.error}"
        )

    calls = [
        {
            "id": item.call_id,
            "type": "function",
            "function": {
                "name": item.name,
                "arguments": item.arguments,
            },
        }
        for item in response.output
        if item.type == "function_call"
    ]
    if calls:
        _TURNS[_turn_key(request, calls)] = (
            response.output_text,
            [
                i.model_dump(exclude_none=True)
                for i in response.output
            ],
        )
        while len(_TURNS) > _MAX_TURNS:
            _TURNS.popitem(last=False)

    refusals = [
        part.refusal
        for item in response.output
        if item.type == "message"
        for part in item.content
        if part.type == "refusal"
    ]

    finish_reason = "tool_calls" if calls else "stop"
    if response.incomplete_details is not None:
        is_filtered = (
            response.incomplete_details.reason == "content_filter"
        )
        finish_reason = "content_filter" if is_filtered else "length"

    usage = response.usage
    if usage is not None:
        counts = usage.model_dump()
        usage = {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "prompt_tokens_details": counts.get(
                "input_tokens_details"
            ),
            "completion_tokens_details": counts.get(
                "output_tokens_details"
            ),
        }

    message = {
        "role": "assistant",
        "content": response.output_text or None,
        "refusal": "".join(refusals) or None,
        "tool_calls": calls or None,
    }
    return ChatCompletion.model_validate(
        {
            "id": response.id,
            "object": "chat.completion",
            "created": int(response.created_at),
            "model": response.model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": message,
                }
            ],
            "usage": usage,
        }
    )
