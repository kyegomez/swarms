import litellm
import pytest

from swarms import Agent, LongAgentSwarm
from swarms.structs.long_agent_swarm import _chunk_text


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


@pytest.mark.parametrize("broken", [None, "error", "blank"])
def test_leader_answers_from_every_members_summary(
    monkeypatch, broken
):
    member_calls, leader_calls = [], []

    def completion(**params):
        system, *turns = [m["content"] for m in params["messages"]]
        if system.startswith("LEADER"):
            leader_calls.append(turns)
            return litellm.completion(**params, mock_response="Done")
        chunk = system.split("document:\n")[1]
        if chunk == "gh" and broken == "error":
            raise ValueError("bad key")
        member_calls.append((chunk, *turns))
        summary = f"sum-{chunk}-{turns[0]}"
        if chunk == "gh" and broken:
            summary = " "
        return litellm.completion(**params, mock_response=summary)

    monkeypatch.setattr(
        "swarms.utils.litellm_wrapper.completion", completion
    )
    swarm = LongAgentSwarm(
        Agent(
            agent_name="Leader",
            system_prompt="LEADER",
            model_name="gpt-4o-mini",
            max_loops=1,
        ),
        member_model_name="gpt-4o-mini",
        chunk_size=4,
        chunk_overlap=1,
        output_type="final",
    )

    if broken:
        with pytest.raises(RuntimeError, match="Member-3") as error:
            swarm.run("T1", context="abcdefgh")
        if broken == "error":
            assert "bad key" in str(error.value.__cause__)
        assert not leader_calls
    else:
        assert (
            swarm.batch_run(["T1", "T2"], "abcdefgh") == ["Done"] * 2
        )
        assert sorted(member_calls) == [
            (chunk, task)
            for chunk in ("abcd", "defg", "gh")
            for task in ("T1", "T2")
        ]
        for task, turns in zip(("T1", "T2"), leader_calls):
            assert turns[:-1] == [
                task,
                f"Member-1: sum-abcd-{task}",
                f"Member-2: sum-defg-{task}",
                f"Member-3: sum-gh-{task}",
            ]

    # Each mocked call costs 30 tokens.
    calls = len(member_calls) + len(leader_calls)
    assert calls == {None: 8, "error": 2, "blank": 3}[broken]
    assert swarm.usage["total_tokens"] == 30 * calls
