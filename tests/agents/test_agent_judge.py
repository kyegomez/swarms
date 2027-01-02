"""Context delivery for ``AgentJudge``."""

import pytest

from swarms.agents.agent_judge import AgentJudge
from swarms.structs.agent import Agent
from swarms.utils.litellm_wrapper import add_usage, empty_usage


def _judge(monkeypatch, max_loops=1):
    """A judge whose LLM answers locally, recording what it received."""
    calls = []
    judge = AgentJudge(
        agent_name="Judge", model_name="gpt-5.4", max_loops=max_loops
    )

    def fake_call_llm(self, task=None, *args, **kwargs):
        calls.append(
            {"task": task, "messages": kwargs.get("messages") or []}
        )
        add_usage(
            self._usage, {"input_tokens": 10, "total_tokens": 12}
        )
        return f"verdict-{len(calls)}"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    return judge, calls


def test_the_judge_reads_its_own_prior_verdict_as_assistant(
    monkeypatch,
):
    """A previous evaluation is the judge's own turn, not more material."""
    judge, calls = _judge(monkeypatch, max_loops=2)
    judge.run(task="rate this answer")

    assert len(calls) == 2

    own = [
        m
        for m in calls[1]["messages"]
        if str(m["content"]).startswith("verdict-")
    ]
    assert len(own) == 1, f"expected one prior verdict: {own}"
    assert own[0]["role"] == "assistant"


def test_context_does_not_compound_across_loops(monkeypatch):
    """Each loop must be a strict prefix of the next, not a re-flattening."""
    judge, calls = _judge(monkeypatch, max_loops=3)
    judge.run(task="rate this answer")

    # call_llm receives the whole transcript: prior turns plus the instruction, appended last.
    priors = [
        [m["content"] for m in call["messages"][:-1]]
        for call in calls
    ]

    assert priors[0] == []
    for earlier, later in zip(priors, priors[1:]):
        assert (
            later[: len(earlier)] == earlier
        ), f"loop context was rebuilt rather than extended: {priors}"
        assert len(later) == len(earlier) + 1


def test_the_conversation_is_not_flattened_into_the_task(monkeypatch):
    """The old form passed the whole transcript as one user string."""
    judge, calls = _judge(monkeypatch, max_loops=2)
    judge.run(task="rate this answer")

    for call in calls:
        assert "Judge:" not in str(
            call["task"]
        ), f"the judge received flattened prose: {call['task']}"


def test_a_single_loop_sends_only_the_instruction(monkeypatch):
    judge, calls = _judge(monkeypatch, max_loops=1)
    judge.run(task="rate this answer")

    assert len(calls) == 1
    assert len(calls[0]["messages"]) == 1
    assert "rate this answer" in calls[0]["messages"][0]["content"]


def test_each_run_starts_on_a_new_conversation(monkeypatch):
    judge, calls = _judge(monkeypatch, max_loops=1)
    judge.run(task="first answer")
    second = judge.run(task="second answer")

    assert "verdict-1" not in second
    assert "first answer" not in second
    assert len(calls[1]["messages"]) == 1
    assert "verdict-1" not in judge.agent.short_memory.get_str()


def test_usage_sums_every_call_across_runs(monkeypatch):
    judge, calls = _judge(monkeypatch, max_loops=2)
    assert judge.usage == empty_usage()

    judge.run(task="rate this answer")
    judge.run(task="rate this answer")

    assert len(calls) == 4
    assert judge.usage == {
        **empty_usage(),
        "input_tokens": 40,
        "total_tokens": 48,
    }


@pytest.mark.parametrize(
    "verdict, score",
    [
        ("This is incorrect.", 0),
        ("Not good enough", 0),
        ("The answer looks good.\nFAIL", 0),
        ("Right on every point.\n**pass**", 1),
        ("PASS", 1),
    ],
)
def test_return_score_reads_only_the_verdict_line(
    monkeypatch, verdict, score
):
    judge = AgentJudge(
        agent_name="Judge", model_name="gpt-5.4", return_score=True
    )
    monkeypatch.setattr(Agent, "call_llm", lambda *a, **k: verdict)
    assert "line that says only PASS" in judge.agent.system_prompt
    assert judge.run(task="The correct value is 5.") == score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
