import json
import threading

from swarms import Agent, SwarmRouter
from swarms.structs.hybrid_hierarchical_peer_swarm import (
    HybridHierarchicalClusterSwarm,
)
from swarms.utils.litellm_wrapper import add_usage


class Router:
    def run(self, task):
        return json.dumps(
            {
                "reasoning": "There is one swarm.",
                "swarm_name": "Writers",
                "task_description": task,
            }
        )


class Writers:
    name = "Writers"
    description = "Answers the task"
    agents = ()
    swarm_type = "SequentialWorkflow"
    barrier = None

    def run(self, task):
        if self.barrier:
            self.barrier.wait()
        return f"answer to {task}"


def contents(result):
    return [message["content"] for message in result]


def test_each_task_gets_its_own_conversation():
    writers = Writers()
    swarm = HybridHierarchicalClusterSwarm(swarms=[writers])
    swarm.router_agent = Router()

    swarm.run("first")

    assert contents(swarm.run("second")) == [
        "second",
        "answer to second",
    ]

    writers.barrier = threading.Barrier(2, timeout=10)

    assert [contents(r) for r in swarm.batched_run(["a", "b"])] == [
        ["a", "answer to a"],
        ["b", "answer to b"],
    ]


def test_run_routes_on_the_routers_select_swarm_call():
    """A real router Agent's select_swarm call picks the swarm."""
    choice = Router().run("write it")
    calls = [
        {"function": {"name": "other", "arguments": "{}"}},
        {"function": {"name": "select_swarm", "arguments": choice}},
    ]
    swarm = HybridHierarchicalClusterSwarm(swarms=[Writers()])
    swarm.router_agent.call_llm = lambda *_, **__: calls

    assert contents(swarm.run("task")) == [
        "task",
        "answer to write it",
    ]


def test_batched_tasks_do_not_mix_and_all_usage_counts(monkeypatch):
    tasks = ["task-a", "task-b"]
    calls = []
    together = threading.Barrier(1)

    def call_llm(agent, *args, messages, **kwargs):
        calls.append((agent.agent_name, str(messages)))
        add_usage(agent._usage, {"total_tokens": 1})
        if agent.agent_name == "Router Agent":
            return Router().run(messages[-1]["content"])
        together.wait()
        return "answer"

    monkeypatch.setattr(Agent, "call_llm", call_llm)
    voter = Agent(agent_name="Voter", max_loops=1, print_on=False)
    writers = SwarmRouter(
        name="Writers", agents=[voter], swarm_type="MajorityVoting"
    )
    swarm = HybridHierarchicalClusterSwarm(swarms=[writers])
    swarm.run("warm-up")

    # Both tasks reach every call inside the swarm together.
    together = threading.Barrier(2, timeout=10)
    results = swarm.batched_run(tasks)

    routed = [text for name, text in calls if name == "Router Agent"]
    for texts in (routed[1:], [str(result) for result in results]):
        held = [[t for t in tasks if t in text] for text in texts]
        assert sorted(held) == [["task-a"], ["task-b"]]
    assert swarm.usage["total_tokens"] == len(calls) == 9
    assert swarm.router_agent.usage["total_tokens"] == len(routed)
