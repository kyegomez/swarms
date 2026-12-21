import json
import threading

from swarms.structs.hybrid_hierarchical_peer_swarm import (
    HybridHierarchicalClusterSwarm,
)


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


class RecordingRouter:
    """A router stub that records which copy of itself routed each task."""

    seen = None

    def run(self, task):
        RecordingRouter.seen.append((id(self), task))
        return json.dumps(
            {
                "reasoning": "There is one swarm.",
                "swarm_name": "Writers",
                "task_description": task,
            }
        )


def test_concurrent_tasks_each_route_through_their_own_router():
    writers = Writers()
    swarm = HybridHierarchicalClusterSwarm(swarms=[writers])
    swarm.router_agent = RecordingRouter()
    RecordingRouter.seen = []
    writers.barrier = threading.Barrier(2, timeout=10)

    swarm.batched_run(["a", "b"])

    assert sorted(task for _, task in RecordingRouter.seen) == [
        "a",
        "b",
    ]
    assert len({router for router, _ in RecordingRouter.seen}) == 2


def test_a_copy_routes_to_swarms_of_its_own():
    swarm = HybridHierarchicalClusterSwarm(swarms=[Writers()])

    first = swarm._copy_for_task()
    second = swarm._copy_for_task()

    assert first.swarms[0] is not swarm.swarms[0]
    assert first.swarms[0] is not second.swarms[0]
