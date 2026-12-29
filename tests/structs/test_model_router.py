import json
import threading

import pytest
from pydantic import ValidationError

from swarms.structs.model_router import (
    LiteLLM,
    ModelOutput,
    ModelRouter,
    model_recommendations,
    providers,
)
from swarms.structs.usage_utils import total_usage
from swarms.utils import llm_backend
from swarms.utils.litellm_wrapper import empty_usage


def _route_reply(
    model: str = "gpt-6-luna",
    provider: str = "openai",
    task: str = "Write a haiku about rain",
    rationale: str = "short creative task",
) -> str:
    return json.dumps(
        {
            "model": model,
            "rationale": rationale,
            "provider": provider,
            "task": task,
        }
    )


def test_run_executes_the_task_on_the_model_the_router_picked(
    monkeypatch,
):
    calls = []

    def fake_run(self, task):
        calls.append(
            (
                self.model_name,
                self.max_tokens,
                self.system_prompt,
                task,
            )
        )
        if self.response_format is ModelOutput:
            return _route_reply()
        return "rain on the window"

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    router = ModelRouter(system_prompt="Pick a model", max_tokens=500)
    assert router.run("write a haiku") == "rain on the window"
    assert calls[0][2:] == ("Pick a model", "write a haiku")
    assert calls[-1] == (
        "openai/gpt-6-luna",
        500,
        None,
        "write a haiku",
    )


def test_run_returns_selected_model_when_run_chosen_model_is_false(
    monkeypatch,
):
    calls = []

    def fake_run(self, task):
        calls.append(self.model_name)
        return _route_reply(
            model="claude-sonnet-5-6", provider="anthropic"
        )

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    router = ModelRouter(run_chosen_model=False)
    assert router.run("write a haiku") == "claude-sonnet-5-6"
    assert len(calls) == 1


@pytest.mark.parametrize("output_type", ["final", "list"])
def test_run_formats_conversation_with_output_type(
    monkeypatch, output_type
):
    def fake_run(self, task):
        if self.response_format is ModelOutput:
            return _route_reply(task=task)
        return "rain on the window"

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    result = ModelRouter(output_type=output_type).run("write a haiku")
    if output_type == "final":
        assert result == "rain on the window"
    else:
        assert isinstance(result, list)
        assert result[-1]["content"] == "rain on the window"


def test_batch_run_handles_empty_sequential_and_concurrent_modes(
    monkeypatch,
):
    both_running = threading.Barrier(2, timeout=5)

    def fake_run(self, task):
        if self.response_format is ModelOutput:
            return _route_reply(task=task)
        if concurrent_mode:
            both_running.wait()
        return f"answer to {task}"

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    router = ModelRouter()

    assert router.batch_run([]) == []

    concurrent_mode = False
    assert router.batch_run(["a", "b"], concurrent=False) == [
        "answer to a",
        "answer to b",
    ]

    concurrent_mode = True
    assert router.batch_run(["a", "b"], concurrent=True) == [
        "answer to a",
        "answer to b",
    ]


def test_usage_sums_routing_and_chosen_model_calls(monkeypatch):
    def fake_run(self, task):
        if self.response_format is ModelOutput:
            self._accumulate_usage(
                {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cached_tokens": 10,
                    "reasoning_tokens": 5,
                    "total_tokens": 120,
                }
            )
            return _route_reply(task=task)
        self._accumulate_usage(
            {
                "input_tokens": 50,
                "output_tokens": 80,
                "cached_tokens": 0,
                "reasoning_tokens": 15,
                "total_tokens": 130,
            }
        )
        return "rain on the window"

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    router = ModelRouter()
    assert router.usage == empty_usage()

    router.run("write a haiku")

    expected = {
        "input_tokens": 150,
        "output_tokens": 100,
        "cached_tokens": 10,
        "reasoning_tokens": 20,
        "total_tokens": 250,
    }
    assert router.usage == expected
    assert total_usage(router) == expected

    snapshot = router.usage
    snapshot["total_tokens"] = 0
    assert router.usage == expected


def test_every_recommended_provider_is_a_litellm_prefix():
    assert "mistral" not in providers
    for model, entry in model_recommendations.items():
        provider = entry["provider"]
        assert provider in providers, model
        resolved = llm_backend.get_llm_provider(f"{provider}/{model}")
        assert resolved[1] == provider, model


def test_run_rejects_a_reply_without_model_provider_or_task(
    monkeypatch,
):
    routed = []

    def fake_run(self, task):
        if self.response_format is ModelOutput:
            return json.dumps(
                {
                    "rationale": "short task",
                    "model": None,
                    "provider": None,
                    "task": None,
                }
            )
        routed.append((self.model_name, task))
        return "output"

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        ModelRouter().run("write a haiku")

    assert isinstance(exc_info.value.__cause__, ValidationError)
    assert routed == []
