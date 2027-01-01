"""Claude reasoning settings must reach the API in the form each model accepts."""

import json

import httpx
import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from swarms import Agent
from swarms.utils import llm_backend
from swarms.utils.litellm_wrapper import LiteLLM

ADAPTIVE = {"thinking": {"type": "adaptive"}}
REPLY = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _budget(tokens: int) -> dict:
    """Build the thinking fields older Claude models take."""
    return {
        "thinking": {"type": "enabled", "budget_tokens": tokens},
        "temperature": 1,
    }


@pytest.mark.parametrize(
    "model, settings, expected",
    [
        (
            "claude-opus-5-6",
            {"reasoning_effort": "high", "top_p": 0.9},
            {**ADAPTIVE, "output_config": {"effort": "high"}},
        ),
        (
            "claude-sonnet-5-6",
            {"reasoning_effort": "xhigh", "temperature": 0.2},
            {**ADAPTIVE, "output_config": {"effort": "xhigh"}},
        ),
        ("claude-opus-5-6", {"reasoning_enabled": True}, ADAPTIVE),
        (
            "claude-sonnet-5-6",
            {"reasoning_enabled": True, "thinking_tokens": 2048},
            ADAPTIVE,
        ),
        (
            "claude-opus-4-7",
            {"reasoning_enabled": True, "reasoning_effort": "low"},
            {**ADAPTIVE, "output_config": {"effort": "low"}},
        ),
        (
            "claude-haiku-4-5",
            {"reasoning_effort": "high"},
            _budget(4096),
        ),
        (
            "claude-sonnet-4-6",
            {"reasoning_enabled": True},
            _budget(1024),
        ),
        (
            "claude-sonnet-4-20250514",
            {"reasoning_enabled": True},
            _budget(1024),
        ),
    ],
)
def test_claude_request_body(monkeypatch, model, settings, expected):
    bodies = []

    def post(self, url, data=None, **kwargs):
        bodies.append(json.loads(data))
        return httpx.Response(
            200, json=REPLY, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(HTTPHandler, "post", post)
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "anthropic", "supports_reasoning": True},
    )

    Agent(
        model_name=f"anthropic/{model}",
        llm_args={"api_key": "test"},
        print_on=False,
        **settings,
    ).run("hi")

    sent = {
        key: bodies[0][key]
        for key in (
            "thinking",
            "output_config",
            "temperature",
            "top_p",
        )
        if key in bodies[0]
    }
    assert sent == expected


@pytest.mark.parametrize(
    "backend, model",
    [
        ("litellm", "openrouter/anthropic/claude-opus-5.6"),
        ("routehub", "claude-opus-5-6"),
    ],
)
def test_effort_is_left_to_a_backend_or_route_that_maps_it(
    monkeypatch, backend, model
):
    monkeypatch.setattr(llm_backend, "BACKEND", backend)
    llm = LiteLLM(model_name=model, reasoning_effort="high")

    params = llm._build_completion_params("hi")

    assert params["reasoning_effort"] == "high"
    assert "output_config" not in params
    assert "temperature" not in params


def test_effort_none_does_not_turn_thinking_on():
    llm = LiteLLM(
        model_name="claude-opus-5-6", reasoning_effort="none"
    )

    params = llm._build_completion_params("hi")

    assert params["reasoning_effort"] == "none"
    assert "thinking" not in params
    assert "output_config" not in params
