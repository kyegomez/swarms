import json

from swarms.structs.hiearchical_swarm import HierarchicalSwarm

ORDERS = json.dumps(
    {
        "orders": [
            {"agent_name": "W1", "task": "first order"},
            {"agent_name": "W2", "task": "second order"},
        ]
    }
)


class FakeAgent:
    def __init__(self, name, reply=""):
        self.agent_name = name
        self.agent_description = f"fake {name}"
        self.system_prompt = ""
        self.output_type = "str-all-except-first"
        self.reply = reply

    def run(
        self,
        task=None,
        img=None,
        imgs=None,
        streaming_callback=None,
        messages=None,
        *args,
        **kwargs,
    ):
        return self.reply


class ExplodingSynthesizer(FakeAgent):
    def run(self, *args, **kwargs):
        raise RuntimeError("synthesis provider failed")


def build_swarm(synthesizer):
    swarm = HierarchicalSwarm(
        director=FakeAgent("Director", ORDERS),
        agents=[
            FakeAgent("W1", "answer one"),
            FakeAgent("W2", "answer two"),
        ],
        max_loops=2,
        print_on=False,
        planning_enabled=False,
        director_synthesis=True,
    )
    swarm._helpers["synthesis"] = synthesizer
    return swarm


def test_report_failure_keeps_the_run_results():
    swarm = build_swarm(ExplodingSynthesizer("Director"))
    result = swarm.run("write a haiku")
    assert result is not None
    roles = [
        message.get("role")
        for message in swarm.conversation.conversation_history
    ]
    assert "W1" in roles
    assert "W2" in roles


def test_successful_report_closes_the_run():
    swarm = build_swarm(
        FakeAgent("Director", "every worker delivered its part")
    )
    swarm.run("write a haiku")
    history = swarm.conversation.conversation_history
    last = history[-1]
    assert last.get("role") == "Director"
    assert last.get("content") == "every worker delivered its part"
