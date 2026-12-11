from types import SimpleNamespace

import pytest

import swarms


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
