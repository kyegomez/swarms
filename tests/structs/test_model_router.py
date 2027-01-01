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
    rationale: str = "short creative task",
) -> str:
    return json.dumps(
        {
            "model": model,
            "rationale": rationale,
        }
    )


MODEL_FOR = {"a": "gpt-6-luna", "b": "claude-sonnet-5-6"}


def test_run_returns_model_name_by_default_without_running_chosen_model(
    monkeypatch,
):
    calls = []

    def fake_run(self, task):
        calls.append(
            (
                self.model_name,
                self.max_tokens,
                self.response_format,
                task,
            )
        )
        return _route_reply(
            model="claude-sonnet-5-6",
            rationale="strong everyday coding model",
        )

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    router = ModelRouter(max_tokens=500)
    result = router.run("write a haiku")

    assert len(calls) == 1
    assert calls[0] == (
        "claude-sonnet-5-6",
        500,
        ModelOutput,
        "write a haiku",
    )
    assert result == "claude-sonnet-5-6"


@pytest.mark.parametrize("output_type", [None, "final", "list"])
def test_run_formats_conversation_with_output_type(
    monkeypatch, output_type
):
    def fake_run(self, task):
        return _route_reply(rationale=f"best fit for {task}")

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    result = ModelRouter(
        output_type=output_type,
        return_model_name=False,
    ).run("write a haiku")
    expected = {
        "model": "gpt-6-luna",
        "rationale": "best fit for write a haiku",
    }

    if output_type in (None, "final"):
        assert json.loads(result) == expected
    else:
        assert isinstance(result, list)
        assert json.loads(result[-1]["content"]) == expected


def test_batch_run_handles_empty_sequential_and_concurrent_modes(
    monkeypatch,
):
    both_running = threading.Barrier(2, timeout=5)

    def fake_run(self, task):
        if concurrent_mode:
            both_running.wait()
        return _route_reply(
            model=MODEL_FOR[task],
            rationale=f"fit for {task}",
        )

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    router = ModelRouter()

    assert router.batch_run([]) == []

    concurrent_mode = False
    assert router.batch_run(["a", "b"], concurrent=False) == [
        "gpt-6-luna",
        "claude-sonnet-5-6",
    ]

    concurrent_mode = True
    assert router.batch_run(["a", "b"], concurrent=True) == [
        "gpt-6-luna",
        "claude-sonnet-5-6",
    ]



def test_each_run_returns_only_its_own_choice(monkeypatch):
    monkeypatch.setattr(
        LiteLLM, "run", lambda self, task: _route_reply(rationale=task)
    )
    router = ModelRouter(return_model_name=False, output_type="str")
    router.run("FIRST TASK")
    second = router.run("SECOND TASK")
    assert "SECOND TASK" in second
    assert "FIRST TASK" not in second


def test_run_rejects_a_model_outside_the_recommendations(monkeypatch):
    monkeypatch.setattr(
        LiteLLM, "run", lambda self, task: _route_reply(model="nope-model")
    )
    with pytest.raises(RuntimeError, match="nope-model"):
        ModelRouter().run("task")

def test_usage_tracks_routing_calls(monkeypatch):
    def fake_run(self, task):
        self._accumulate_usage(
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "cached_tokens": 10,
                "reasoning_tokens": 5,
                "total_tokens": 120,
            }
        )
        return _route_reply()

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    router = ModelRouter()
    assert router.usage == empty_usage()

    router.run("write a haiku")

    expected = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 10,
        "reasoning_tokens": 5,
        "total_tokens": 120,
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
        # LiteLLM knows the bare names only from its online list.
        if provider in ("openai", "anthropic"):
            model = f"{provider}/{model}"
        resolved = llm_backend.get_llm_provider(model)
        assert resolved[1] == provider, model


@pytest.mark.parametrize(
    "payload",
    [
        {"model": None, "rationale": "short task"},
        {"model": "gpt-6-luna", "rationale": None},
    ],
)
def test_run_rejects_a_reply_without_model_or_rationale(
    monkeypatch, payload
):
    def fake_run(self, task):
        return json.dumps(payload)

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    with pytest.raises(RuntimeError) as exc_info:
        ModelRouter().run("write a haiku")

    assert isinstance(exc_info.value.__cause__, ValidationError)
