import pytest
from swarms.structs.round_robin import RoundRobinSwarm
from swarms.structs.agent import Agent


@pytest.fixture
def round_robin_swarm():
    agents = [Agent(agent_name=f"Agent{i}") for i in range(3)]
    return RoundRobinSwarm(agents=agents, verbose=True, max_loops=2)


def test_init(round_robin_swarm):
    assert isinstance(round_robin_swarm, RoundRobinSwarm)
    assert round_robin_swarm.verbose is True
    assert round_robin_swarm.max_loops == 2
    assert len(round_robin_swarm.agents) == 3


def test_run(round_robin_swarm):
    task = "test_task"
    result = round_robin_swarm.run(task)
    assert result == task


def test_prior_turns_are_typed_not_flattened_into_the_task():
    """Each agent receives the shared history as chat turns, not one user blob."""

    class _Memory:
        def __init__(self):
            self.last = ""

        def get_final_message_content(self):
            return self.last

    class _RecordingAgent:
        def __init__(self, name):
            self.agent_name = name
            self.short_memory = _Memory()
            self.calls = []

        def run(self, task=None, messages=None, **kwargs):
            self.calls.append(
                {"task": str(task), "messages": messages}
            )
            self.short_memory.last = f"{self.agent_name}-out"
            return f"{self.agent_name}-out"

    first = _RecordingAgent("A")
    second = _RecordingAgent("B")

    RoundRobinSwarm(agents=[first, second], max_loops=2).run(
        "original task"
    )

    assert second.calls, "second agent never ran"
    last = second.calls[-1]

    assert (
        "A-out" not in last["task"]
    ), f"transcript flattened into the task: {last['task']}"
    assert last["messages"], "no typed turns passed"
    assert {m["role"] for m in last["messages"]} <= {
        "user",
        "assistant",
    }

    contents = [m["content"] for m in last["messages"]]
    assert any(
        "A-out" in text for text in contents
    ), f"prior speaker's output missing from the turns: {contents}"
    assert any(
        "original task" in text for text in contents
    ), f"original task missing from the turns: {contents}"


def test_second_run_does_not_replay_the_first_task():
    """A reused swarm starts each task from an empty shared conversation."""

    class _Memory:
        def __init__(self):
            self.last = ""

        def get_final_message_content(self):
            return self.last

    class _RecordingAgent:
        def __init__(self, name):
            self.agent_name = name
            self.short_memory = _Memory()
            self.calls = []

        def run(self, task=None, messages=None, **kwargs):
            self.calls.append(
                {"task": str(task), "messages": messages or []}
            )
            self.short_memory.last = f"{self.agent_name}-out"
            return f"{self.agent_name}-out"

    agent = _RecordingAgent("A")
    swarm = RoundRobinSwarm(agents=[agent], max_loops=1)

    swarm.run("first task")
    swarm.run("second task")

    second_call = agent.calls[-1]
    seen = [second_call["task"]] + [
        m["content"] for m in second_call["messages"]
    ]

    assert not any(
        "first task" in text for text in seen
    ), f"previous task replayed into the next run: {seen}"


def test_run_returns_the_answer_not_the_turn_prompt(monkeypatch):
    """Each turn records and returns the agent's answer, not its prompt."""
    monkeypatch.setattr(
        Agent,
        "call_llm",
        lambda self, task, *args, **kwargs: f"{self.agent_name}-out",
    )
    agents = [
        Agent(
            agent_name=name,
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
        )
        for name in ("A", "B")
    ]
    swarm = RoundRobinSwarm(agents=agents, max_loops=2)

    assert swarm.run("original task") == "B-out"
    assert [
        message["content"]
        for message in swarm.conversation.conversation_history[1:]
    ] == ["A-out", "B-out", "A-out", "B-out"]


def test_rejects_two_agents_with_one_name():
    class _Named:
        def __init__(self, name):
            self.agent_name = name

    shared = _Named("R")
    with pytest.raises(ValueError, match="Duplicate agent name"):
        RoundRobinSwarm(agents=[shared, _Named("R")])

    RoundRobinSwarm(agents=[shared, shared])


@pytest.mark.parametrize("task", ["", "  \n", None])
def test_a_missing_task_raises_before_any_agent_runs(task):
    calls = []

    class _Named:
        def __init__(self, name):
            self.agent_name = name

        def run(self, *args, **kwargs):
            calls.append(self.agent_name)
            return "answer"

    swarm = RoundRobinSwarm(agents=[_Named("A"), _Named("B")])
    with pytest.raises(ValueError, match="No task provided"):
        swarm.run(task)

    assert calls == []
