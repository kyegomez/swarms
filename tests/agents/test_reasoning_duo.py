"""Context delivery for ``ReasoningDuo``."""

import pytest

from swarms.agents.reasoning_duo import ReasoningDuo
from swarms.structs.agent import Agent
from swarms.utils.litellm_wrapper import add_usage, empty_usage


def _duo(monkeypatch, max_loops=1, **kwargs):
    """A duo whose LLM answers locally, recording what each agent received."""
    calls = []
    duo = ReasoningDuo(
        model_names=["gpt-5.4", "gpt-5.4"],
        max_loops=max_loops,
        **kwargs,
    )

    def fake_call_llm(self, task=None, *args, **kwargs):
        calls.append(
            {
                "agent": self.agent_name,
                "messages": kwargs.get("messages") or [],
            }
        )
        return f"{self.agent_name}-out"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    return duo, calls


def test_the_two_agents_have_distinct_names(monkeypatch):
    """A shared name made both agents the same speaker in the conversation."""
    duo, _ = _duo(monkeypatch)

    assert (
        duo.reasoning_agent.agent_name != duo.main_agent.agent_name
    ), "both agents answer to one name, so neither can be attributed"


def test_both_agents_carry_the_duo_description(monkeypatch):
    duo, _ = _duo(monkeypatch, agent_description="Checks tax math.")

    assert duo.reasoning_agent.agent_description == "Checks tax math."
    assert duo.main_agent.agent_description == "Checks tax math."


@pytest.mark.parametrize(
    "model_names, override, expected",
    [
        (["gpt-5.4"], None, ["gpt-5.4", "gpt-5.4"]),
        (["gpt-5.4"], "o3", ["o3", "gpt-5.4"]),
        (["gpt-5.4", "o3", "o4-mini"], None, ["gpt-5.4", "o3"]),
    ],
)
def test_model_names_set_each_agents_model(
    model_names, override, expected
):
    duo = ReasoningDuo(
        model_names=model_names, reasoning_model_name=override
    )

    agents = [duo.reasoning_agent, duo.main_agent]
    assert [agent.model_name for agent in agents] == expected


def test_the_main_agent_sees_the_reasoner_as_a_labelled_turn(
    monkeypatch,
):
    duo, calls = _duo(monkeypatch)
    duo.run("think about it")

    main = [c for c in calls if c["agent"].endswith("-main")][0]
    contents = [m["content"] for m in main["messages"]]

    assert any(
        "-reasoning-out" in c for c in contents
    ), f"the main agent never saw the reasoner: {contents}"
    assert any(
        "think about it" in c for c in contents
    ), f"the main agent never saw the task: {contents}"


def test_each_agent_reads_its_own_output_as_assistant(monkeypatch):
    duo, calls = _duo(monkeypatch, max_loops=2)
    duo.run("think about it")

    second_reasoning = [
        c for c in calls if c["agent"].endswith("-reasoning")
    ][1]
    own = [
        m
        for m in second_reasoning["messages"]
        if m["content"].endswith("-reasoning-out")
    ]

    assert len(own) == 1, f"expected one own turn: {own}"
    assert own[0]["role"] == "assistant"


def test_the_task_is_not_duplicated_across_the_loop(monkeypatch):
    """run() used to seed the task and then step() appended it again."""
    duo, calls = _duo(monkeypatch, max_loops=2)
    duo.run("think about it")

    first = calls[0]
    contents = [m["content"] for m in first["messages"]]

    assert contents.count("think about it") == 1, contents


def test_no_agent_receives_a_flattened_transcript(monkeypatch):
    """The old form passed conversation.get_str() as the task."""
    duo, calls = _duo(monkeypatch, max_loops=2)
    duo.run("think about it")

    for call in calls:
        for message in call["messages"]:
            assert (
                "Previous conversation context:"
                not in message["content"]
            ), f"{call['agent']} received a flattened transcript"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_a_second_run_starts_from_an_empty_conversation(monkeypatch):
    """batched_run answered task 2 with task 1 still in the prompt."""
    duo, calls = _duo(monkeypatch)

    first, second = duo.batched_run(
        ["what is 2 + 2", "who painted Guernica"]
    )

    assert len(second) == len(first), second

    later = [
        message["content"]
        for call in calls[2:]
        for message in call["messages"]
    ]
    assert not any("2 + 2" in content for content in later), later


def test_usage_sums_both_agents_across_runs(monkeypatch):
    duo = ReasoningDuo(model_names=["gpt-5.4", "gpt-5.4"])
    spend = {
        duo.reasoning_agent.agent_name: {
            "input_tokens": 100,
            "output_tokens": 40,
            "reasoning_tokens": 30,
            "total_tokens": 140,
        },
        duo.main_agent.agent_name: {
            "input_tokens": 200,
            "output_tokens": 10,
            "cached_tokens": 50,
            "total_tokens": 210,
        },
    }

    def fake_call_llm(self, task=None, *args, **kwargs):
        add_usage(self._usage, spend[self.agent_name])
        return f"{self.agent_name}-out"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    assert duo.usage == empty_usage()

    duo.run("think about it")
    one_run = {
        "input_tokens": 300,
        "output_tokens": 50,
        "cached_tokens": 50,
        "reasoning_tokens": 30,
        "total_tokens": 350,
    }
    assert duo.usage == one_run

    duo.batched_run(["a", "b"])
    assert duo.usage == {k: 3 * v for k, v in one_run.items()}
