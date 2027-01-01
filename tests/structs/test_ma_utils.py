from types import SimpleNamespace

import pytest

import swarms
from swarms.structs.ma_utils import list_all_agents


@pytest.mark.parametrize(
    "build",
    [
        lambda team: swarms.GroupChat(agents=team, auto_equip=False),
        lambda team: swarms.LLMCouncil(council_members=team),
        lambda team: swarms.MixtureOfAgents(agents=team),
        lambda team: swarms.MultiAgentRouter(agents=team),
    ],
)
def test_structures_reject_agents_that_share_a_name(build):
    twins = [
        SimpleNamespace(agent_name="Twin", description="")
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="Duplicate agent name"):
        build(twins)


@pytest.mark.parametrize("task", ["", "   ", None])
@pytest.mark.parametrize(
    "name, method, opts",
    [
        ("AgentRearrange", "run", {"flow": "A -> B"}),
        ("AgentRearrange", "run_stream", {"flow": "A -> B"}),
        ("HierarchicalSwarm", "run", {}),
    ],
)
def test_missing_task_raises_before_any_agent_runs(
    name, method, opts, task
):
    ran = []
    team = [
        SimpleNamespace(agent_name=n, run=lambda **_: ran.append(1))
        for n in "AB"
    ]
    swarm = getattr(swarms, name)(agents=team, **opts)
    with pytest.raises(ValueError, match="No task provided"):
        list(getattr(swarm, method)(task))
    assert ran == []


def test_list_all_agents_survives_a_none_system_prompt():
    solo = SimpleNamespace(agent_name="Solo", system_prompt=None)

    listing = list_all_agents([solo])

    assert "| Solo |  |" in listing
