import asyncio
import inspect
import threading
from types import SimpleNamespace

import pytest

import swarms.utils.litellm_wrapper as litellm_wrapper
from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.structs.council_as_judge import (
    CouncilAsAJudge,
    aggregator_system_prompt,
    build_judge_prompt,
    judge_system_prompt,
)


def test_judges_do_not_see_earlier_runs(monkeypatch):
    requests = []

    def fake_completion(**params):
        requests.append(str(params["messages"]))
        message = SimpleNamespace(
            content="ok", tool_calls=None, reasoning_content=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=None,
        )

    monkeypatch.setattr(
        litellm_wrapper, "completion", fake_completion
    )

    council = CouncilAsAJudge(
        model_name="gpt-5.4-mini",
        aggregation_model_name="gpt-5.4-mini",
    )
    council.run("FIRST-TASK-ALPHA")
    first_run = len(requests)
    council.run("SECOND-TASK-BETA")
    second_run = requests[first_run:]

    assert len(second_run) == first_run
    assert all("SECOND-TASK-BETA" in r for r in second_run)
    assert not any("FIRST-TASK-ALPHA" in r for r in second_run)


def test_arun_awaits_every_judge_within_max_concurrency():
    live, peak = [], []

    async def arun(task=None, img=None, *args, **kwargs):
        live.append(task)
        peak.append(len(live))
        await asyncio.sleep(0)
        live.pop()
        return "verdict"

    council = CouncilAsAJudge(model_name="gpt-5.4-mini")
    council.aggregator_agent.arun = arun
    for judge in council.judge_agents.values():
        judge.arun = arun

    report = asyncio.run(council.arun("T", max_concurrency=2))

    assert report == "verdict"
    assert max(peak) == 2


@pytest.mark.parametrize("cpu_count", [1, None])
def test_every_judge_runs_at_once_on_a_small_host(
    monkeypatch, cpu_count
):
    monkeypatch.setattr("os.cpu_count", lambda: cpu_count)
    council = CouncilAsAJudge(model_name="gpt-5.4-mini")
    barrier = threading.Barrier(len(council.judge_agents), timeout=5)
    for judge in council.judge_agents.values():
        judge.run = lambda *a, **k: (barrier.wait(), "verdict")[1]
    council.aggregator_agent.run = lambda *a, **k: "report"

    assert council.run("T") == "report"


@pytest.mark.parametrize("entry", ["run", "arun"])
def test_judges_and_aggregator_send_no_temperature(
    monkeypatch, entry
):
    requests = []

    def fake_completion(**params):
        requests.append(params)
        message = SimpleNamespace(
            content="ok", tool_calls=None, reasoning_content=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=None,
        )

    async def fake_acompletion(**params):
        return fake_completion(**params)

    monkeypatch.setattr(
        litellm_wrapper, "completion", fake_completion
    )
    monkeypatch.setattr(
        litellm_wrapper, "acompletion", fake_acompletion
    )

    council = CouncilAsAJudge(
        model_name="claude-sonnet-4-6",
        aggregation_model_name="claude-sonnet-4-6",
    )
    result = getattr(council, entry)("Rate: 2 + 2 = 4")
    if asyncio.iscoroutine(result):
        asyncio.run(result)

    assert len(requests) == len(council.judge_agents) + 1
    assert not [
        r["temperature"] for r in requests if "temperature" in r
    ]


@pytest.mark.parametrize("entry", ["run", "arun"])
def test_every_request_carries_the_task_once(monkeypatch, entry):
    counts = []

    def fake_completion(**params):
        counts.append(str(params["messages"]).count("TASK-MARK"))
        message = SimpleNamespace(
            content="ok", tool_calls=None, reasoning_content=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=None,
        )

    async def fake_acompletion(**params):
        return fake_completion(**params)

    monkeypatch.setattr(
        litellm_wrapper, "completion", fake_completion
    )
    monkeypatch.setattr(
        litellm_wrapper, "acompletion", fake_acompletion
    )

    council = CouncilAsAJudge(
        model_name="gpt-5.4-mini",
        aggregation_model_name="gpt-5.4-mini",
    )
    result = getattr(council, entry)("TASK-MARK")
    if asyncio.iscoroutine(result):
        asyncio.run(result)

    assert counts == [1] * (len(council.judge_agents) + 1)


def test_construction_leaves_the_prompt_builders_intact():
    CouncilAsAJudge()

    for builder in (
        judge_system_prompt,
        build_judge_prompt,
        aggregator_system_prompt,
    ):
        assert builder.cache_info().maxsize == 128
        inspect.signature(builder)


def test_judges_and_aggregator_use_the_default_model():
    council = CouncilAsAJudge()
    agents = [
        *council.judge_agents.values(),
        council.aggregator_agent,
    ]

    assert {a.model_name for a in agents} == {DEFAULT_MODEL_NAME}


@pytest.mark.parametrize("entry", ["run", "arun"])
@pytest.mark.parametrize("task", ["", "  \n", None])
def test_a_missing_task_raises_before_any_model_call(
    monkeypatch, entry, task
):
    requests = []

    def fake_completion(**params):
        requests.append(params)
        message = SimpleNamespace(
            content="ok", tool_calls=None, reasoning_content=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=None,
        )

    async def fake_acompletion(**params):
        return fake_completion(**params)

    monkeypatch.setattr(
        litellm_wrapper, "completion", fake_completion
    )
    monkeypatch.setattr(
        litellm_wrapper, "acompletion", fake_acompletion
    )

    council = CouncilAsAJudge(model_name="gpt-5.4-mini")
    with pytest.raises(ValueError, match="No task provided"):
        result = getattr(council, entry)(task)
        if inspect.isawaitable(result):
            asyncio.run(result)

    assert requests == []
