from types import SimpleNamespace

import pytest

from swarms import (
    GroupChat,
    LLMCouncil,
    MixtureOfAgents,
    MultiAgentRouter,
)


@pytest.mark.parametrize(
    "build",
    [
        lambda agents: GroupChat(agents=agents, auto_equip=False),
        lambda agents: LLMCouncil(council_members=agents),
        lambda agents: MixtureOfAgents(agents=agents),
        lambda agents: MultiAgentRouter(agents=agents),
    ],
)
def test_structures_reject_agents_that_share_a_name(build):
    twins = [
        SimpleNamespace(agent_name="Twin", description="")
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="Duplicate agent name"):
        build(twins)
