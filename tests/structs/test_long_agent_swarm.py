import json

import litellm
import pytest

from swarms import Agent, LongAgentSwarm
from swarms.structs.long_agent_swarm import _chunk_text

FIRST = "aQ1 dQ1 gQ1 "
FOLLOW_UP = {"state": "NEW_STATE", "question": "Q2"}
CONFLICT = {
    "state": "CONFLICT",
    "conflicting_members": ["Member-1", "Member-3"],
}
ANSWER = {"state": "ANSWER", "answer": "Paris"}


def _lookup(key: str) -> str:
    """Look up a key."""
    return key


@pytest.mark.parametrize(
    "text, chunks",
    [
        ("abcdefghij", ["abcd", "defg", "ghij"]),
        ("abcde", ["abcd", "de"]),
        ("abc", ["abc"]),
    ],
)
def test_chunks_overlap_and_a_short_text_is_one_chunk(text, chunks):
    assert _chunk_text(text, chunk_size=4, chunk_overlap=1) == chunks


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValueError, match="chunk_overlap"):
        LongAgentSwarm(None, chunk_size=4, chunk_overlap=4)


@pytest.mark.parametrize(
    "decisions, max_rounds, asked, final",
    [
        ([FOLLOW_UP, ANSWER], 5, FIRST + "aQ2 dQ2 gQ2", "Paris"),
        ([CONFLICT, ANSWER], 5, FIRST + "aTh gTh", "Paris"),
        ([FOLLOW_UP] * 2, 2, FIRST + "aQ2 dQ2 gQ2", "Next"),
        ([CONFLICT] * 3, 1, FIRST + "aTh gTh aTh gTh", "Conflict"),
        ([{"state": "ANSWER"}], 5, FIRST, None),
    ],
)
def test_leader_states_drive_the_rounds(
    monkeypatch, decisions, max_rounds, asked, final
):
    script = iter(decisions)
    sent = []

    def completion(**params):
        if params.get("tools"):
            assert params["tool_choice"] != "auto"
            function = {
                "name": "LeaderDecision",
                "arguments": json.dumps(next(script)),
            }
            return litellm.completion(
                **params, mock_tool_calls=[{"function": function}]
            )
        # The first letter of the member's chunk, then of its question.
        first, last = params["messages"][0], params["messages"][-1]
        sent.append(first["content"][-4] + last["content"][:2])
        return litellm.completion(**params, mock_response="NOT_FOUND")

    monkeypatch.setattr(
        "swarms.utils.litellm_wrapper.completion", completion
    )
    # The swarm must undo the leader's own tools and extra loop.
    leader = Agent(
        agent_name="Leader",
        model_name="gpt-4o-mini",
        print_on=False,
        max_loops=2,
        tools=[_lookup],
    )
    swarm = LongAgentSwarm(
        leader_agent=leader,
        member_model_name="gpt-4o-mini",
        chunk_size=4,
        chunk_overlap=1,
        max_rounds=max_rounds,
        output_type="final",
    )

    if final is None:
        with pytest.raises(ValueError, match="no valid decision"):
            swarm.run("Q1", context="abcdefghij")
        return

    assert swarm.run("Q1", context="abcdefghij").startswith(final)
    assert sorted(sent) == sorted(asked.split())
    assert next(script, None) is None
