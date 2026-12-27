import json
import threading

import pytest
from litellm import ModelResponse

from swarms.structs.hybrid_hierarchical_peer_swarm import (
    HybridHierarchicalClusterSwarm,
)
from swarms.utils import litellm_wrapper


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


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (
            '{"swarm_name": "Writers", "task_description": "write"}',
            ["ask", "answer to write"],
        ),
        ('{"swarm_name": "Writers"', None),
    ],
)
def test_router_tool_call_picks_the_swarm(
    monkeypatch: pytest.MonkeyPatch,
    arguments: str,
    expected: list[str] | None,
) -> None:
    """A tool call from the router model reaches the swarm it names."""
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "select_swarm", "arguments": arguments},
    }
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call],
    }
    monkeypatch.setattr(
        litellm_wrapper,
        "completion",
        lambda **kwargs: ModelResponse(
            choices=[{"message": message}]
        ),
    )
    swarm = HybridHierarchicalClusterSwarm(swarms=[Writers()])

    if expected is None:
        with pytest.raises(ValueError, match="must be present"):
            swarm.run("ask")
    else:
        assert contents(swarm.run("ask")) == expected
