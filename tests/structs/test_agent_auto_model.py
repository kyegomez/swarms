import asyncio
import json

import pytest

from swarms import Agent
from swarms.structs.model_router import LiteLLM, ModelOutput


def _route_reply(model: str = "claude-haiku-5-5") -> str:
    return json.dumps(
        {
            "model": model,
            "rationale": "fits the task",
        }
    )


def _agent(**kwargs) -> Agent:
    kwargs.setdefault("max_loops", 1)
    kwargs.setdefault("print_on", False)
    kwargs.setdefault("verbose", False)
    kwargs.setdefault("persistent_memory", False)
    return Agent(agent_name="auto-model-agent", **kwargs)


@pytest.fixture
def routed_calls(monkeypatch):
    calls = []

    def fake_run(self, task=None, *args, **kwargs):
        task = kwargs.get("task", task)
        if self.response_format is ModelOutput:
            calls.append(("route", task))
            return _route_reply()
        calls.append(("model", self.model_name, task))
        return f"answer from {self.model_name}"

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    return calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": "auto"},
        {"model": "auto"},
    ],
)
def test_auto_selects_a_model_with_model_router(routed_calls, kwargs):
    agent = _agent(**kwargs)
    assert agent.run("write a haiku") == (
        "answer from claude-haiku-5-5"
    )
    assert routed_calls[0] == ("route", "write a haiku")
    assert routed_calls[1][0] == "model"
    assert routed_calls[1][1] == "claude-haiku-5-5"
    assert agent.model_name == "claude-haiku-5-5"


def test_model_name_wins_over_model_alias(routed_calls):
    agent = _agent(model_name="gpt-6-luna", model="auto")
    assert agent.run("write a haiku") == "answer from gpt-6-luna"
    assert agent.model_name == "gpt-6-luna"
    assert all(call[0] != "route" for call in routed_calls)


def test_explicit_model_name_does_not_call_model_router(routed_calls):
    agent = _agent(model_name="gpt-6-luna")
    assert agent.run("write a haiku") == "answer from gpt-6-luna"
    assert all(call[0] != "route" for call in routed_calls)


def test_auto_reroutes_on_each_run(routed_calls, monkeypatch):
    chosen = ["claude-haiku-5-5", "gpt-6-luna"]

    def fake_run(self, task=None, *args, **kwargs):
        task = kwargs.get("task", task)
        if self.response_format is ModelOutput:
            routed_calls.append(("route", task))
            return _route_reply(chosen.pop(0))
        routed_calls.append(("model", self.model_name, task))
        return f"answer from {self.model_name}"

    monkeypatch.setattr(LiteLLM, "run", fake_run)

    agent = _agent(model_name="auto", output_type="final")
    assert agent.run("classify this") == (
        "answer from claude-haiku-5-5"
    )
    assert agent.model_name == "claude-haiku-5-5"
    assert agent.run("write a compiler") == "answer from gpt-6-luna"
    assert agent.model_name == "gpt-6-luna"
    assert [call[0] for call in routed_calls] == [
        "route",
        "model",
        "route",
        "model",
    ]


def test_arun_auto_selects_a_model(routed_calls, monkeypatch):
    async def fake_arun(self, task=None, *args, **kwargs):
        task = kwargs.get("task", task)
        routed_calls.append(("model", self.model_name, task))
        return f"answer from {self.model_name}"

    monkeypatch.setattr(LiteLLM, "arun", fake_arun)

    agent = _agent(model_name="auto")
    result = asyncio.run(agent.arun("write a haiku"))
    assert result == "answer from claude-haiku-5-5"
    assert routed_calls[0] == ("route", "write a haiku")
    assert agent.model_name == "claude-haiku-5-5"
