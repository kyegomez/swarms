import json

import litellm
import pytest

from swarms import Agent, LongAgentSwarm
from swarms.prompts.long_agent_swarm_prompts import EXPERT_PROMPTS
from swarms.structs.long_agent_swarm import _chunk_text

# The context abcdefghij in chunks of 4: abcd, efgh and ij.
FIRST = "abcd|I1 efgh|I1 ij|I1 "
SELECT = {"member": "Math"}
INSTRUCT = {"state": "NEW_STATE", "question": "I1"}
FOLLOW_UP = {"state": "NEW_STATE", "question": "Q2"}
CONFLICT = {
    "state": "CONFLICT",
    "conflicting_members": ["Member-1", "Member-3"],
}
CONFLICT_ALL = {
    "state": "CONFLICT",
    "conflicting_members": ["Member-1", "Member-2", "Member-3"],
}
ANSWER = {"state": "ANSWER", "answer": "Paris"}
SHARED = "abcd+ij|I1 ij+abcd|I1"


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
        (
            [FOLLOW_UP, ANSWER],
            5,
            FIRST + "abcd|Q2 efgh|Q2 ij|Q2",
            "Paris",
        ),
        ([CONFLICT, ANSWER], 5, FIRST + SHARED, "Paris"),
        (
            [CONFLICT_ALL, ANSWER],
            5,
            FIRST + "abcd+efgh|I1 efgh+abcd|I1 ij+abcd|I1",
            "Paris",
        ),
        ([FOLLOW_UP] * 2, 2, FIRST + "abcd|Q2 efgh|Q2 ij|Q2", "Next"),
        (
            [CONFLICT] * 3,
            1,
            FIRST + SHARED + " " + SHARED,
            "Conflict",
        ),
        ([{"state": "ANSWER"}], 5, FIRST, None),
    ],
)
def test_leader_states_drive_the_rounds(
    monkeypatch, decisions, max_rounds, asked, final
):
    script = iter([SELECT, INSTRUCT, *decisions])
    sent = []

    def completion(**params):
        if params.get("tools"):
            assert params["tool_choice"] != "auto"
            function = {
                "name": params["tools"][0]["function"]["name"],
                "arguments": json.dumps(next(script)),
            }
            return litellm.completion(
                **params, mock_tool_calls=[{"function": function}]
            )
        # A member gets the chosen expert, its document and one instruction.
        system, instruction = params["messages"]
        assert system["content"].startswith(EXPERT_PROMPTS["Math"])
        document = system["content"].split("# Document:\n")[1]
        sent.append(
            document.replace("\n\n", "+")
            + "|"
            + instruction["content"][:2]
        )
        return litellm.completion(**params, mock_response="NOT_FOUND")

    monkeypatch.setattr(
        "swarms.utils.litellm_wrapper.completion", completion
    )
    # The swarm must undo the leader's own tools and extra loop.
    leader = Agent(
        agent_name="Leader",
        model_name="gpt-5.4-mini",
        print_on=False,
        max_loops=2,
        tools=[_lookup],
    )
    swarm = LongAgentSwarm(
        leader_agent=leader,
        member_model_name="gpt-5.4-mini",
        chunk_size=4,
        max_rounds=max_rounds,
        output_type="final",
    )

    if final is None:
        with pytest.raises(ValueError, match="no valid decision"):
            swarm.run("T", context="abcdefghij")
        return

    assert swarm.run("T", context="abcdefghij").startswith(final)
    assert sorted(sent) == sorted(asked.split())
    assert next(script, None) is None
