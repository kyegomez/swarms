import json

import pytest

from swarms.structs import auction_swarm
from swarms.structs.agent import Agent
from swarms.structs.auction_swarm import AuctionSwarm


def test_run_raises_when_every_winner_fails(monkeypatch):
    agents = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("A", "B")
    ]
    swarm = AuctionSwarm(
        agents=agents, top_k=2, output_type="final", print_on=False
    )
    monkeypatch.setattr(
        swarm,
        "_run_auction",
        lambda task: [(agent, 0.9, 1.0, 0.9) for agent in agents],
    )
    monkeypatch.setattr(
        auction_swarm,
        "run_agents_concurrently",
        lambda agents, **kwargs: {
            agent.agent_name: RuntimeError("provider down")
            for agent in agents
        },
    )

    with pytest.raises(
        RuntimeError, match="every winning agent"
    ) as info:
        swarm.run("Summarise the report")

    assert str(info.value.__cause__) == "provider down"


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ('{"confidence": NaN, "estimated_cost": 2.0}', (0.0, 1.0)),
        ('{"confidence": "inf", "estimated_cost": 2.0}', (0.0, 1.0)),
        ('{"confidence": 1%s}' % ("0" * 309), (0.0, 1.0)),
        ('{"confidence": 0.9, "estimated_cost": NaN}', (0.0, 1.0)),
        ('{"confidence": 0.9, "estimated_cost": "-inf"}', (0.0, 1.0)),
        ('{"confidence": 0.9, "estimated_cost": 2.0}', (0.9, 2.0)),
    ],
)
def test_non_finite_bid_is_a_no_confidence_bid(arguments, expected):
    call = {"function": {"name": "bid", "arguments": arguments}}
    assert auction_swarm._extract_bid([call]) == expected


def test_agents_sharing_a_name_keep_their_own_bids():
    agents = [
        Agent(model_name="gpt-5.4", print_on=False) for _ in range(2)
    ]
    for agent, confidence in zip(agents, (0.1, 0.9)):
        arguments = json.dumps(
            {"confidence": confidence, "estimated_cost": 1.0}
        )
        agent.run = lambda task, arguments=arguments: [
            {"function": {"name": "bid", "arguments": arguments}}
        ]
    swarm = AuctionSwarm(agents=agents, print_on=False)

    bids = swarm._run_auction("Summarise the report")

    assert agents[0].agent_name == agents[1].agent_name
    assert [(agent, confidence) for agent, confidence, *_ in bids] == [
        (agents[1], 0.9),
        (agents[0], 0.1),
    ]
