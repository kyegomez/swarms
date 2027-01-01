import pytest

from swarms.agents.flexion_agent import (
    ReflexionAgent,
    ReflexionMemory,
)
from swarms.structs.agent import Agent
from swarms.utils.litellm_wrapper import add_usage


def test_each_iteration_records_only_the_latest_replies(monkeypatch):
    calls = {"actor": 0, "evaluator": 0, "reflector": 0}

    def fake_call_llm(self, task=None, *args, **kwargs):
        role = self.agent_name.rsplit("-", 1)[-1]
        calls[role] += 1
        n = calls[role]
        if role == "actor":
            return f"answer {n}"
        if role == "evaluator":
            return f"Final score: {3 + 5 * (n - 1)}"
        return f"reflection {n}"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    agent = ReflexionAgent(
        agent_name="rx", model_name="gpt-5.4", max_loops=2
    )

    iterations = agent.run(
        ["What is 2+2?"], include_intermediates=True
    )[0]

    assert [
        (step["response"], step["evaluation"], step["reflection"])
        for step in iterations
    ] == [
        ("answer 1", "Final score: 3", "reflection 1"),
        ("answer 2", "Final score: 8", "reflection 2"),
    ]


def test_each_call_sees_only_its_own_prompt(monkeypatch):
    requests = []

    def fake_call_llm(self, task=None, *args, **kwargs):
        prompts = [
            m["content"]
            for m in self.short_memory.conversation_history
            if m["role"] == "Human"
        ]
        requests.append((self.agent_name, prompts))
        if self.agent_name.endswith("evaluator"):
            return "Final score: 5"
        return "ok"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    agent = ReflexionAgent(
        agent_name="rx", model_name="gpt-5.4", max_loops=2
    )

    agent.run(["Summarise doc A", "Write a haiku"])

    assert len(requests) == 12
    for name, prompts in requests:
        assert len(prompts) == 1, f"{name} also saw {prompts[:-1]}"


def test_unrelated_memories_are_not_returned():
    memory = ReflexionMemory()
    memory.add_short_term_memory(
        {
            "task": "Bake the sourdough bread",
            "reflection": "Let the dough rise for longer.",
        }
    )
    kepler = {
        "task": "State Kepler's laws",
        "reflection": "Define the orbit first.",
    }
    memory.add_short_term_memory(kepler)

    assert memory.get_relevant_memories("Derive the Kepler law") == [
        kepler
    ]
    assert memory.get_relevant_memories("Plan the budget") == []


@pytest.mark.parametrize(
    "task",
    [
        "What is the capital of France?",
        "How do I bake bread?",
        "Why was Rome not built in a day?",
        "Why doesn't my Python script exit?",
    ],
)
def test_question_words_do_not_make_a_memory_relevant(task):
    memory = ReflexionMemory()
    memory.add_short_term_memory(
        {
            "task": "What is 2+2?",
            "reflection": "I should show each step of the arithmetic. The answer was correct but I did not explain how it was derived, and it doesn't show a check.",
        }
    )

    assert memory.get_relevant_memories(task) == []


def test_the_same_task_is_recalled_without_any_longer_word():
    memory = ReflexionMemory()
    entry = {"task": "What is 7 * 8?", "reflection": "Show steps."}
    memory.add_short_term_memory(entry)

    assert memory.get_relevant_memories("what is 7 * 8?") == [entry]
    assert memory.get_relevant_memories("What is 2+2?") == []


def test_memory_in_both_stores_is_returned_once():
    memory = ReflexionMemory()
    entry = {"task": "Bake bread", "reflection": "Let it rise."}
    memory.add_short_term_memory(entry)
    memory.add_long_term_memory(entry)

    assert memory.get_relevant_memories("Bake rye bread") == [entry]


def test_run_recalls_reflections_on_a_related_task_only(monkeypatch):
    prompts = []

    def fake_call_llm(self, task=None, *args, **kwargs):
        if self.agent_name.endswith("evaluator"):
            return "Final score: 10"
        if self.agent_name.endswith("reflector"):
            return "Convert the units first."
        prompts.append(
            self.short_memory.conversation_history[-1]["content"]
        )
        return "answer"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    agent = ReflexionAgent(
        agent_name="rx", model_name="gpt-5.4", max_loops=2
    )

    agent.run(
        [
            "Add the distances 3 km and 200 m",
            "Add the distances 5 km and 40 m",
            "Write a haiku for the autumn",
        ]
    )

    first, related, unrelated = prompts
    assert first == "Add the distances 3 km and 200 m"
    assert related.count("Convert the units first.") == 1
    assert unrelated == "Write a haiku for the autumn"


def test_usage_sums_every_agent_call_across_runs(monkeypatch):
    calls = []

    def fake_call_llm(self, task=None, *args, **kwargs):
        calls.append(self.agent_name)
        add_usage(
            self._usage,
            {
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
            },
        )
        if self.agent_name.endswith("evaluator"):
            return "Final score: 3"
        return "text"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    agent = ReflexionAgent(
        agent_name="rx", model_name="gpt-5.4", max_loops=2
    )
    assert agent.usage == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }

    agent.run(["What is 2+2?"])
    first = len(calls)
    assert {name.rsplit("-", 1)[-1] for name in calls} == {
        "actor",
        "evaluator",
        "reflector",
    }
    assert agent.usage["input_tokens"] == 10 * first

    agent.run(["What is 3+3?"])

    assert len(calls) > first
    assert agent.usage == {
        "input_tokens": 10 * len(calls),
        "output_tokens": 2 * len(calls),
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 12 * len(calls),
    }
