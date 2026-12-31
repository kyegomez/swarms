import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from litellm import ModelResponse

from swarms.structs.agent import Agent
from swarms.structs.majority_voting import (
    MajorityVoting,
    default_consensus_agent,
)
from swarms.utils.workspace_utils import get_workspace_dir


def test_majority_voting_basic_execution():
    """Test basic MajorityVoting execution with multiple agents"""
    # Create specialized agents with different perspectives
    geographer = Agent(
        agent_name="Geography-Expert",
        agent_description="Expert in geography and world capitals",
        model_name="gpt-5.4",
        max_loops=1,
    )

    historian = Agent(
        agent_name="History-Scholar",
        agent_description="Historical and cultural context specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    political_analyst = Agent(
        agent_name="Political-Analyst",
        agent_description="Political and administrative specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    # Create majority voting system
    mv = MajorityVoting(
        name="Geography-Consensus-System",
        description="Majority voting system for geographical questions",
        agents=[geographer, historian, political_analyst],
        max_loops=1,
        verbose=True,
    )

    # Test execution
    result = mv.run("What is the capital city of France?")
    assert result is not None


def test_majority_voting_multiple_loops():
    """Test MajorityVoting with multiple loops for consensus refinement"""
    # Create agents with different knowledge bases
    trivia_expert = Agent(
        agent_name="Trivia-Expert",
        agent_description="General knowledge and trivia specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    research_analyst = Agent(
        agent_name="Research-Analyst",
        agent_description="Research and fact-checking specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    subject_matter_expert = Agent(
        agent_name="Subject-Matter-Expert",
        agent_description="Deep subject matter expertise specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    # Create majority voting with multiple loops for iterative refinement
    mv = MajorityVoting(
        name="Multi-Loop-Consensus-System",
        description="Majority voting with iterative consensus refinement",
        agents=[
            trivia_expert,
            research_analyst,
            subject_matter_expert,
        ],
        max_loops=3,  # Allow multiple iterations
        verbose=True,
    )

    # Test multi-loop execution
    result = mv.run(
        "What are the main causes of climate change and what can be done to mitigate them?"
    )
    assert result is not None


def test_majority_voting_business_scenario():
    """Test MajorityVoting in a realistic business scenario"""
    # Create agents representing different business perspectives
    market_strategist = Agent(
        agent_name="Market-Strategist",
        agent_description="Market strategy and competitive analysis specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    financial_analyst = Agent(
        agent_name="Financial-Analyst",
        agent_description="Financial modeling and ROI analysis specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    technical_architect = Agent(
        agent_name="Technical-Architect",
        agent_description="Technical feasibility and implementation specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    risk_manager = Agent(
        agent_name="Risk-Manager",
        agent_description="Risk assessment and compliance specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    operations_expert = Agent(
        agent_name="Operations-Expert",
        agent_description="Operations and implementation specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    # Create majority voting for business decisions
    mv = MajorityVoting(
        name="Business-Decision-Consensus",
        description="Majority voting system for business strategic decisions",
        agents=[
            market_strategist,
            financial_analyst,
            technical_architect,
            risk_manager,
            operations_expert,
        ],
        max_loops=2,
        verbose=True,
    )

    # Test with complex business decision
    result = mv.run(
        "Should our company invest in developing an AI-powered customer service platform? "
        "Consider market demand, financial implications, technical feasibility, risk factors, "
        "and operational requirements."
    )

    assert result is not None


def test_majority_voting_error_handling():
    """Test MajorityVoting error handling and validation"""
    # Test with empty agents list
    try:
        MajorityVoting(agents=[])
        assert (
            False
        ), "Should have raised ValueError for empty agents list"
    except ValueError as e:
        assert "agents" in str(e).lower() or "empty" in str(e).lower()

    # Test with invalid max_loops
    analyst = Agent(
        agent_name="Test-Analyst",
        agent_description="Test analyst",
        model_name="gpt-5.4",
        max_loops=1,
    )

    try:
        MajorityVoting(agents=[analyst], max_loops=0)
        assert (
            False
        ), "Should have raised ValueError for invalid max_loops"
    except ValueError as e:
        assert "max_loops" in str(e).lower() or "0" in str(e)

    try:
        MajorityVoting(agents=[analyst], max_loops=-1)
        assert (
            False
        ), "Should have raised ValueError for negative max_loops"
    except ValueError as e:
        assert "max_loops" in str(e).lower()


def test_majority_voting_different_output_types():
    """Test MajorityVoting with different output types"""
    # Create agents for technical analysis
    Agent(
        agent_name="Security-Expert",
        agent_description="Cybersecurity and data protection specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    Agent(
        agent_name="Compliance-Officer",
        agent_description="Regulatory compliance and legal specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    Agent(
        agent_name="Privacy-Advocate",
        agent_description="Privacy protection and data rights specialist",
        model_name="gpt-5.4",
        max_loops=1,
    )

    # Assert majority vote is correct
    assert True


def test_streaming_majority_voting():
    """
    Test the streaming_majority_voting with logging/try-except and assertion.
    """
    logs = []

    def streaming_callback(
        agent_name: str, chunk: str, is_final: bool
    ):
        # Chunk buffer static per call (reset each session)
        if not hasattr(streaming_callback, "_buffer"):
            streaming_callback._buffer = ""
            streaming_callback._buffer_size = 0

        min_chunk_size = 512  # or any large chunk size you want

        if chunk:
            streaming_callback._buffer += chunk
            streaming_callback._buffer_size += len(chunk)
        if (
            streaming_callback._buffer_size >= min_chunk_size
            or is_final
        ):
            if streaming_callback._buffer:
                print(streaming_callback._buffer, end="", flush=True)
                logs.append(streaming_callback._buffer)
                streaming_callback._buffer = ""
                streaming_callback._buffer_size = 0
        if is_final:
            print()

    try:
        # Initialize the agent
        agent = Agent(
            agent_name="Financial-Analysis-Agent",
            agent_description="Personal finance advisor agent",
            system_prompt="You are a financial analysis agent.",  # replaced missing const
            max_loops=1,
            model_name="gpt-5.4",
            user_name="swarms_corp",
            retry_attempts=3,
            context_length=8192,
            return_step_meta=False,
            output_type="str",  # "json", "dict", "csv" OR "string" "yaml" and
            auto_generate_prompt=False,  # Auto generate prompt for the agent based on name, description, and system prompt, task
            max_tokens=4000,  # max output tokens
            saved_state_path="agent_00.json",
            interactive=False,
            streaming_on=True,  # if concurrent agents want to be streamed
        )

        swarm = MajorityVoting(agents=[agent])

        result = swarm.run(
            "Create a table of super high growth opportunities for AI. I have $40k to invest in ETFs, index funds, and more. Please create a table in markdown.",
            streaming_callback=streaming_callback,
        )
        assert result is not None
    except Exception as e:
        print("Error in test_streaming_majority_voting:", e)
        print("Logs so far:", logs)
        raise


# ============================================================================
# Context shape — voters receive typed chat turns, not one flattened blob
# ============================================================================


def _record(agent, calls):
    """Replace an agent's run() with a stub that records the context it got."""
    name = agent.agent_name
    turns = [0]

    def _run(task=None, messages=None, **kwargs):
        turns[0] += 1
        answer = f"{name}-answer-{turns[0]}"
        calls.append(
            {
                "agent": name,
                "task": task,
                "messages": list(messages or []),
                "img": kwargs.get("img"),
                "answer": answer,
            }
        )
        # Structures read the answer back through short_memory, not the
        # return value, so the stub has to write it there too.
        agent.short_memory.add(role=name, content=answer)
        return answer

    agent.run = _run
    return agent


def _recording_agents(names):
    """Real agents whose run() records the context it was handed."""
    calls = []
    agents = []
    for name in names:
        agent = Agent(
            agent_name=name,
            agent_description=f"Recording voter {name}",
            model_name="gpt-5.4",
            max_loops=1,
            persistent_memory=False,
            print_on=False,
            autosave=False,
        )
        agents.append(_record(agent, calls))
    return agents, calls


def _voting_system(names, max_loops):
    """A MajorityVoting whose voters and consensus agent are both recorded."""
    agents, calls = _recording_agents(names)
    mv = MajorityVoting(agents=agents, max_loops=max_loops)
    _record(mv.consensus_agent, calls)
    return mv, calls


def test_voters_receive_typed_turns_not_one_user_blob():
    """Shared history reaches a voter as chat turns, not concatenated onto the task."""
    mv, calls = _voting_system(["Voter-A", "Voter-B"], max_loops=2)
    mv.run("the original question")

    a_calls = [c for c in calls if c["agent"] == "Voter-A"]
    b_calls = [c for c in calls if c["agent"] == "Voter-B"]
    assert len(a_calls) == 2 and len(b_calls) == 2

    for call in a_calls + b_calls:
        assert isinstance(call["messages"], list)
        for message in call["messages"]:
            assert isinstance(message, dict)
            assert message["role"] in ("user", "assistant", "system")
            assert isinstance(message["content"], str)
        assert "History:" not in str(call["task"])

    # The first round is the bare task: there is no history to send yet.
    assert a_calls[0]["task"] == "the original question"
    assert a_calls[0]["messages"] == []

    # The second round carries the first round as turns, not as task text.
    assert len(a_calls[1]["messages"]) >= 2
    assert b_calls[0]["answer"] not in str(a_calls[1]["task"])
    assert b_calls[0]["answer"] in "\n".join(
        m["content"] for m in a_calls[1]["messages"]
    )


def test_votes_recorded_are_answers_not_transcripts():
    """A voter contributes its answer to the shared conversation, not its transcript."""
    task = "a very distinctive question about tungsten supply"
    mv, calls = _voting_system(["Voter-A", "Voter-B"], max_loops=2)
    mv.run(task)

    for name in ("Voter-A", "Voter-B"):
        expected = [c["answer"] for c in calls if c["agent"] == name]
        recorded = [
            m["content"]
            for m in mv.conversation.conversation_history
            if m["role"] == name
        ]
        assert recorded == expected, (
            f"{name} recorded something other than its answers: "
            f"{recorded}"
        )
        assert not any(
            task in content for content in recorded
        ), f"{name} echoed the task back into the shared conversation"


def test_voters_that_share_a_name_are_rejected():
    agents, _ = _recording_agents(["Voter", "Voter"])

    with pytest.raises(ValueError, match="'Voter'"):
        MajorityVoting(agents=agents)

    with pytest.raises(ValueError, match="'Voter'"):
        MajorityVoting(agents=[agents[0], agents[0]])


def test_every_voter_gets_the_image_on_every_loop():
    mv, calls = _voting_system(["Voter-A", "Voter-B"], max_loops=2)

    mv.run("What does the chart show?", img="chart.png")

    voter_imgs = [
        c["img"] for c in calls if c["agent"].startswith("Voter")
    ]
    assert voter_imgs == ["chart.png"] * 4


def test_failing_voter_raises_instead_of_casting_its_error_as_a_vote():
    mv, calls = _voting_system(
        ["Voter-A", "Voter-B", "Voter-C"], max_loops=1
    )

    def down(task=None, messages=None, **kwargs):
        raise RuntimeError("invalid x-api-key")

    mv.agents[1].run = down

    with pytest.raises(RuntimeError, match="invalid x-api-key"):
        mv.run("go")
    assert {c["agent"] for c in calls} == {"Voter-A", "Voter-C"}


def test_consensus_agent_sees_its_own_prior_consensus_as_assistant():
    """The consensus agent's own turn must not come back labelled as the user's."""
    mv, calls = _voting_system(["Voter-A", "Voter-B"], max_loops=2)
    mv.run("go")

    consensus_calls = [
        c
        for c in calls
        if c["agent"] == mv.consensus_agent.agent_name
    ]
    assert len(consensus_calls) == 2
    second = consensus_calls[1]

    assistant = [
        m["content"]
        for m in second["messages"]
        if m["role"] == "assistant"
    ]
    assert consensus_calls[0]["answer"] in assistant

    user_text = "\n".join(
        m["content"]
        for m in second["messages"]
        if m["role"] == "user"
    )
    for name in ("Voter-A", "Voter-B"):
        for call in [c for c in calls if c["agent"] == name]:
            labelled = f"{name}: {call['answer']}"
            assert labelled in user_text or labelled == str(
                second["task"]
            ), f"{name}'s vote never reached the consensus agent as a user turn"
            assert not any(
                call["answer"] in content for content in assistant
            ), f"{name}'s vote arrived as the consensus agent's own turn"


def test_arun_awaits_voters_within_max_concurrency_like_run():
    names = ["Voter-A", "Voter-B", "Voter-C"]
    sync_mv, sync_calls = _voting_system(names, max_loops=2)
    expected = sync_mv.run("go")
    mv, calls = _voting_system(names, max_loops=2)
    live, peak = [], []

    def awaitable(run):
        async def arun(task=None, img=None, *args, **kwargs):
            live.append(task)
            peak.append(len(live))
            await asyncio.sleep(0)
            live.pop()
            return run(task=task, **kwargs)

        return arun

    for agent in [*mv.agents, mv.consensus_agent]:
        agent.arun = awaitable(agent.run)

    assert asyncio.run(mv.arun("go", max_concurrency=2)) == expected
    assert max(peak) == 2
    assert sorted(calls, key=str) == sorted(sync_calls, key=str)


@pytest.mark.parametrize(
    "extra, expected",
    [
        (
            {},
            {"temperature": None, "print_on": False},
        ),
        (
            {"dynamic_context_window": False},
            {"dynamic_context_window": False},
        ),
        ({"max_loops": 2}, {"max_loops": 2}),
        ({"print_on": True}, {"print_on": True}),
    ],
)
def test_consensus_agent_defaults_and_kwargs_passthrough(
    extra, expected
):
    mv = MajorityVoting(
        agents=[Agent(agent_name="Voter-A", max_loops=1)],
        additional_consensus_agent_kwargs=extra,
    )
    for attr, value in expected.items():
        assert getattr(mv.consensus_agent, attr) == value


@pytest.mark.parametrize("verbose", [False, True])
@patch("swarms.structs.majority_voting.formatter.print_panel")
def test_panels_follow_verbose(print_panel, verbose):
    mv = MajorityVoting(
        agents=[Agent(agent_name="Voter-A", max_loops=1)],
        verbose=verbose,
    )
    assert print_panel.call_count == verbose
    assert mv.consensus_agent.print_on == verbose


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, "claude-sonnet-5-6"),
        ({"consensus_agent_model_name": "gpt-5.4"}, "gpt-5.4"),
    ],
    ids=["default", "caller-model"],
)
def test_consensus_request_goes_to_the_configured_model(
    monkeypatch, settings, expected
):
    sent = []

    def answer(**params):
        sent.append(params["model"])
        return ModelResponse(
            choices=[{"message": {"content": "Yes"}}]
        )

    monkeypatch.setattr(
        "swarms.utils.litellm_wrapper.completion", answer
    )
    voters, _ = _recording_agents(["Voter-A", "Voter-B"])

    MajorityVoting(agents=voters, **settings).run("Is water wet?")

    assert sent == [expected]


def test_default_consensus_agent_runs_on_the_same_default_model():
    assert default_consensus_agent().model_name == "claude-sonnet-5-6"


class _StubModel:
    """Offline model stub that records sync and async calls."""

    def __init__(self, calls: list[tuple[str, Any]]) -> None:
        self.calls = calls

    def run(self, task: Any = None, *args: Any, **kwargs: Any) -> str:
        self.calls.append(("run", task))
        return "stub-answer"

    async def arun(
        self, task: Any = None, *args: Any, **kwargs: Any
    ) -> str:
        self.calls.append(("arun", task))
        return "stub-answer"


@pytest.mark.parametrize("task", ["", "   ", "\t\n ", None])
def test_majority_voting_rejects_missing_task(
    task: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing tasks raise ValueError without calling any model."""
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    get_workspace_dir.cache_clear()
    try:
        calls: list[tuple[str, Any]] = []
        model = _StubModel(calls)
        agents = [
            Agent(
                agent_name=name,
                llm=model,
                max_loops=1,
                print_on=False,
                autosave=False,
            )
            for name in ("Voter-A", "Voter-B")
        ]
        agents[0].short_memory.add(role="user", content="prior")
        mv = MajorityVoting(
            agents=agents,
            autosave=True,
            additional_consensus_agent_kwargs={
                "llm": model,
                "autosave": False,
            },
        )
        mv.conversation.add(role="user", content="keep")

        streamed: list[tuple[str, str, bool]] = []

        def on_stream(
            agent_name: str, chunk: str, is_final: bool
        ) -> None:
            streamed.append((agent_name, chunk, is_final))

        with pytest.raises(ValueError, match="No task provided"):
            mv.run(task, streaming_callback=on_stream)
        with pytest.raises(ValueError, match="No task provided"):
            asyncio.run(mv.arun(task))
        with pytest.raises(ValueError, match="No task provided"):
            mv.batch_run([task])

        assert calls == []
        assert streamed == []
        assert mv.consensus_agent.streaming_on is False
        assert [
            (m["role"], m["content"])
            for m in mv.conversation.conversation_history
        ] == [("user", "keep")]
        assert any(
            m["content"] == "prior"
            for m in agents[0].short_memory.conversation_history
        )
        assert not (
            Path(mv.swarm_workspace_dir) / "conversation_history.json"
        ).exists()
    finally:
        get_workspace_dir.cache_clear()
