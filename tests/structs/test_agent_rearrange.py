import asyncio
import threading
import time
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest

from offline_model import offline_model
from swarms import Agent, AgentRearrange
from swarms.telemetry.otel import ContextThreadPoolExecutor


def create_sample_agents():
    """Create sample agents for integration tests against a real LLM."""
    return [
        Agent(
            agent_name="ResearchAgent",
            agent_description="Specializes in researching topics",
            system_prompt="You are a research specialist. Provide concise answers.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=True,
            streaming_on=True,
        ),
        Agent(
            agent_name="WriterAgent",
            agent_description="Expert in writing content",
            system_prompt="You are a writing expert. Provide concise answers.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=True,
            streaming_on=True,
        ),
        Agent(
            agent_name="ReviewerAgent",
            agent_description="Expert in reviewing content",
            system_prompt="You are a review expert. Provide concise answers.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=True,
            streaming_on=True,
        ),
    ]


@pytest.fixture
def model(monkeypatch):
    return offline_model(monkeypatch)


def _turns(rearrange):
    """The role and content of each turn the last run recorded."""
    return [
        (message["role"], message["content"])
        for message in rearrange.conversation.conversation_history
    ]


def _make_agent(name: str, delay: float = 0.0):
    """Return a minimal mock Agent that sleeps *delay* seconds then echoes."""
    agent = MagicMock()
    agent.agent_name = name
    agent.system_prompt = f"I am {name}."

    def _run(task, *a, **kw):
        if delay:
            time.sleep(delay)
        return f"{name}:{task}"

    agent.run = _run
    return agent


def _make_pipeline(
    *agent_names: str, delay: float = 0.0
) -> AgentRearrange:
    """
    Build a sequential AgentRearrange pipeline with mock agents.

    Requires at least 2 agent names because validate_flow() demands '->'.
    """
    assert len(agent_names) >= 2, "_make_pipeline needs >=2 agents"
    agents = [_make_agent(n, delay=delay) for n in agent_names]
    flow = " -> ".join(agent_names)
    return AgentRearrange(
        agents=agents,
        flow=flow,
        max_loops=1,
        autosave=False,
        output_type="final",
    )


# ============================================================================
# Initialization Tests
# ============================================================================


def test_initialization():
    """Test AgentRearrange initialization."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        max_loops=1,
        verbose=True,
    )

    assert len(agent_rearrange.agents) == 3
    assert (
        agent_rearrange.flow
        == "ResearchAgent -> WriterAgent -> ReviewerAgent"
    )
    assert agent_rearrange.max_loops == 1
    assert agent_rearrange.verbose is True
    assert agent_rearrange.conversation.time_enabled is True
    assert agent_rearrange.conversation.message_id_on is True


def test_initialization_with_team_awareness():
    """Test AgentRearrange with team_awareness enabled."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        team_awareness=True,
        verbose=True,
    )

    assert (
        agent_rearrange.flow
        == "ResearchAgent -> WriterAgent -> ReviewerAgent"
    )


def test_initialization_with_custom_output_type():
    """Test AgentRearrange with custom output types."""
    agents = create_sample_agents()

    for output_type in ["all", "final", "list", "dict"]:
        agent_rearrange = AgentRearrange(
            agents=agents,
            flow="ResearchAgent -> WriterAgent",
            output_type=output_type,
            verbose=True,
        )
        assert agent_rearrange.output_type == output_type


# ============================================================================
# Agent Management Tests
# ============================================================================


def test_add_agent():
    """Test adding an agent to AgentRearrange."""
    agents = create_sample_agents()[:2]  # Only 2 agents

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        verbose=True,
    )

    new_agent = Agent(
        agent_name="EditorAgent",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=True,
        streaming_on=True,
    )

    agent_rearrange.add_agent(new_agent)
    assert "EditorAgent" in [
        a.agent_name for a in agent_rearrange.agents
    ]
    assert len(agent_rearrange.agents) == 3


def test_remove_agent():
    """Test removing an agent from AgentRearrange."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    agent_rearrange.remove_agent("ReviewerAgent")
    assert "ReviewerAgent" not in [
        a.agent_name for a in agent_rearrange.agents
    ]
    assert len(agent_rearrange.agents) == 2

    with pytest.raises(ValueError):
        agent_rearrange.remove_agent("ReviewerAgent")


def test_add_agents():
    """Test adding multiple agents to AgentRearrange."""
    agents = create_sample_agents()[:1]  # Start with 1 agent

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent",
        verbose=True,
    )

    new_agents = [
        Agent(
            agent_name="Agent4",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=True,
            streaming_on=True,
        ),
        Agent(
            agent_name="Agent5",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=True,
            streaming_on=True,
        ),
    ]

    agent_rearrange.add_agents(new_agents)
    assert "Agent4" in [
        agent.agent_name for agent in agent_rearrange.agents
    ]
    assert "Agent5" in [
        agent.agent_name for agent in agent_rearrange.agents
    ]
    assert len(agent_rearrange.agents) == 3


# ============================================================================
# Flow Validation Tests
# ============================================================================


def test_validate_flow_valid():
    """Test flow validation with valid flow."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    assert agent_rearrange.validate_flow() is True


def test_validate_flow_invalid():
    """Test flow validation with invalid agent name in flow."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    agent_rearrange.flow = "ResearchAgent -> NonExistentAgent"

    with pytest.raises(ValueError, match="not registered"):
        agent_rearrange.validate_flow()


def test_validate_flow_no_arrow_now_falls_through_to_name_check():
    """Without '->' the flow is treated as a single comma-step; the
    space-separated input fails the unregistered-agent check instead of
    the (now removed) arrow-required check."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        verbose=True,
    )

    agent_rearrange.flow = "ResearchAgent WriterAgent"

    with pytest.raises(ValueError, match="not registered"):
        agent_rearrange.validate_flow()


def test_validate_flow_pure_concurrent():
    """Pure fan-out flows ('a, b, c' with no ->) are now valid."""
    agents = create_sample_agents()

    rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent, WriterAgent, ReviewerAgent",
        verbose=True,
    )

    assert rearrange.validate_flow() is True


def test_validate_flow_fanout_then_aggregate():
    """The 'a, b, c -> f' shape (fan-out then aggregate) is valid."""
    agents = create_sample_agents()

    rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent, WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    assert rearrange.validate_flow() is True


def test_invalid_output_type_raises_at_init():
    """A misspelled output_type should fail loudly in reliability_check."""
    agents = create_sample_agents()

    with pytest.raises(
        ValueError, match="output_type must be one of"
    ):
        AgentRearrange(
            agents=agents,
            flow="ResearchAgent -> WriterAgent",
            output_type="dictt",  # typo
            verbose=False,
        )


def test_invalid_flow_raises_at_init():
    """A stray arrow fails at construction; a trailing comma is fine."""
    agents = [_make_agent("A"), _make_agent("B")]
    for flow in ("A -> B ->", "-> A"):
        with pytest.raises(ValueError, match="empty step"):
            AgentRearrange(agents=agents, flow=flow)
    AgentRearrange(agents=agents, flow="A -> B, ")


def test_set_custom_flow_validates_immediately():
    """set_custom_flow should reject an invalid flow at the call site,
    and leave the previous flow intact on failure."""
    agents = create_sample_agents()

    rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        verbose=False,
    )

    with pytest.raises(ValueError, match="not registered"):
        rearrange.set_custom_flow("ResearchAgent -> MissingAgent")

    # Previous flow should be restored
    assert rearrange.flow == "ResearchAgent -> WriterAgent"


def test_explain_returns_plan_without_calling_llms():
    """explain(return_str=True) yields a human-readable plan; no LLM calls."""
    agents = create_sample_agents()

    rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent, ReviewerAgent",
        max_loops=1,
        verbose=False,
    )

    plan = rearrange.explain(return_str=True)
    assert isinstance(plan, str)
    assert "Step 1: ResearchAgent" in plan
    assert "[sequential]" in plan
    assert "Step 2: WriterAgent, ReviewerAgent" in plan
    assert "[parallel, 2 agents]" in plan
    assert "2 steps" in plan


# ============================================================================
# Flow Pattern Tests
# ============================================================================


def test_set_custom_flow():
    """Test setting custom flow."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        verbose=True,
    )

    new_flow = "WriterAgent -> ResearchAgent -> ReviewerAgent"
    agent_rearrange.set_custom_flow(new_flow)
    assert agent_rearrange.flow == new_flow


def test_sequential_flow(model):
    """Test sequential flow execution."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        max_loops=1,
        verbose=True,
    )

    agent_rearrange.run("What is 2+2?")
    assert _turns(agent_rearrange) == [
        ("User", "What is 2+2?"),
        ("ResearchAgent", "answer 1"),
        ("WriterAgent", "answer 2"),
    ]
    assert model.sent() == [
        [agents[0].system_prompt, "What is 2+2?"],
        [
            agents[1].system_prompt,
            "What is 2+2?",
            "ResearchAgent: answer 1",
        ],
    ]


def test_concurrent_flow(model):
    """Test concurrent flow execution with comma syntax."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent, WriterAgent -> ReviewerAgent",
        max_loops=1,
        verbose=True,
    )

    result = agent_rearrange.run("What is 3+3?")
    assert result.endswith("ReviewerAgent: answer 3")
    assert sorted(model.sent()[:2]) == [
        [agents[0].system_prompt, "What is 3+3?"],
        [agents[1].system_prompt, "What is 3+3?"],
    ]
    reviewed = model.sent()[2]
    assert reviewed[:2] == [agents[2].system_prompt, "What is 3+3?"]
    assert {turn[:-1] for turn in reviewed[2:]} == {
        "ResearchAgent: answer ",
        "WriterAgent: answer ",
    }


# ============================================================================
# Sequential Awareness Tests
# ============================================================================


def test_get_sequential_flow_structure():
    """Test getting sequential flow structure."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    flow_structure = agent_rearrange.get_sequential_flow_structure()
    assert flow_structure is not None
    assert isinstance(flow_structure, str)


def test_get_agent_sequential_awareness():
    """Test getting agent sequential awareness."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        verbose=True,
    )

    awareness = agent_rearrange.get_agent_sequential_awareness(
        "WriterAgent"
    )
    assert awareness is not None
    assert isinstance(awareness, str)


# ============================================================================
# Execution Tests
# ============================================================================


def test_run_basic(model):
    """Test basic run execution."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        max_loops=1,
        verbose=True,
    )

    result = agent_rearrange.run("Calculate 5+5")
    assert "User: Calculate 5+5" in result
    assert "ResearchAgent: answer 1" in result
    assert result.endswith("WriterAgent: answer 2")


def test_saved_conversation_does_not_leak_into_later_runs(
    monkeypatch, tmp_path
):
    """A saved transcript must not seed the next run or a new pipeline."""
    monkeypatch.chdir(tmp_path)
    pipeline = _make_pipeline("A", "B")
    pipeline.output_type = "dict"

    pipeline.run("first task")
    pipeline.conversation.save_as_json()

    second = pipeline.run("second task")
    fresh = _make_pipeline("A", "B")
    fresh.output_type = "dict"
    third = fresh.run("third task")

    for messages, task in (
        (second, "second task"),
        (third, "third task"),
    ):
        contents = " ".join(str(m["content"]) for m in messages)
        assert task in contents
        assert "first task" not in contents


def test_run_with_different_output_types(model):
    """Test run with different output types."""
    agents = create_sample_agents()
    endings = {"all": "WriterAgent: answer 2", "final": "answer 4"}

    for output_type in ["all", "final"]:
        agent_rearrange = AgentRearrange(
            agents=agents,
            flow="ResearchAgent -> WriterAgent",
            output_type=output_type,
            max_loops=1,
            verbose=True,
        )

        result = agent_rearrange.run("What is the capital of France?")
        assert result.endswith(endings[output_type])
        assert ("User:" in result) is (output_type == "all")


def test_callable_execution(model):
    """Test __call__ method."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        max_loops=1,
        verbose=True,
    )

    result = agent_rearrange("What is 10+10?")
    assert result.endswith("WriterAgent: answer 2")
    assert _turns(agent_rearrange)[0] == ("User", "What is 10+10?")


def test_concurrent_run(model):
    """Test concurrent execution."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        max_loops=1,
        verbose=True,
    )

    tasks = ["What is 3+3?", "What is 4+4?"]
    results = agent_rearrange.concurrent_run(tasks, max_workers=2)

    assert len(results) == 2
    for task, result in zip(tasks, results):
        assert f"User: {task}" in result
        assert "WriterAgent: answer" in result
    assert len(model.requests) == 4


# ============================================================================
# Serialization Tests
# ============================================================================


def test_to_dict():
    """Test serialization to dictionary."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="ResearchAgent -> WriterAgent",
        verbose=True,
    )

    result_dict = agent_rearrange.to_dict()
    assert isinstance(result_dict, dict)
    assert "name" in result_dict
    assert "flow" in result_dict
    assert "agents" in result_dict


# ============================================================================
# Integration Tests
# ============================================================================


def test_complete_workflow(model):
    """Test complete workflow with all features."""
    agents = create_sample_agents()

    agent_rearrange = AgentRearrange(
        name="test-workflow",
        description="Test complete workflow",
        agents=agents,
        flow="ResearchAgent -> WriterAgent -> ReviewerAgent",
        max_loops=1,
        team_awareness=True,
        verbose=True,
        output_type="all",
    )

    result1 = agent_rearrange.run("What is Python?")
    assert result1.endswith("ReviewerAgent: answer 3")
    assert [sent[1] for sent in model.sent()] == [
        "Sequential awareness: Agent behind: WriterAgent",
        "Sequential awareness: Agent ahead: ResearchAgent | Agent behind: ReviewerAgent",
        "Sequential awareness: Agent ahead: WriterAgent",
    ]

    flow_structure = agent_rearrange.get_sequential_flow_structure()
    assert flow_structure is not None

    result_dict = agent_rearrange.to_dict()
    assert isinstance(result_dict, dict)


# ============================================================================
# Error Handling Tests
# ============================================================================


def _make_rearrange(agents, flow, **kwargs):
    return AgentRearrange(
        agents=agents, flow=flow, max_loops=1, **kwargs
    )


def test_missing_agent_raises():
    """run() must raise when flow references a removed agent."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")
    r.remove_agent("WriterAgent")

    with pytest.raises(ValueError, match="not registered"):
        r.run("test")


def test_broken_conversation_raises(monkeypatch):
    """run() must raise when the conversation it uses is corrupted.

    Corrupting the conversation before ``run()`` no longer works: each task
    starts from a fresh conversation, so the damage is discarded. Corrupt the
    one the run actually builds instead.
    """
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")

    original_reset = r._reset_conversation

    def reset_then_corrupt():
        original_reset()
        r.conversation.conversation_history = None

    monkeypatch.setattr(r, "_reset_conversation", reset_then_corrupt)

    with pytest.raises((TypeError, AttributeError)):
        r.run("test")


def test_agent_error_raises(model):
    """run() must raise when an agent's run() raises unexpectedly."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")

    def bad_run(*args, **kwargs):
        raise TypeError("unexpected error in agent")

    next(
        agent
        for agent in r.agents
        if agent.agent_name == "WriterAgent"
    ).run = bad_run

    with pytest.raises(TypeError, match="unexpected error in agent"):
        r.run("test")
    assert model.sent() == [[agents[0].system_prompt, "test"]]


def test_agent_error_in_a_parallel_step_raises():
    """A comma step must raise like a sequential one, not pass the error on."""
    agents = create_sample_agents()
    r = _make_rearrange(
        agents, "ResearchAgent, WriterAgent -> ReviewerAgent"
    )
    reviewed = []

    def bad_run(*args, **kwargs):
        raise TypeError("unexpected error in agent")

    by_name = {agent.agent_name: agent for agent in r.agents}
    by_name["ResearchAgent"].run = lambda *a, **k: "research"
    by_name["WriterAgent"].run = bad_run
    by_name["ReviewerAgent"].run = lambda *a, **k: (
        reviewed.append("ran") or "review"
    )

    with pytest.raises(TypeError, match="unexpected error in agent"):
        r.run("test")
    assert reviewed == []


def test_callable_propagates():
    """__call__ must raise, not return the exception object."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")
    r.remove_agent("WriterAgent")

    with pytest.raises(ValueError, match="not registered"):
        r("test")


def test_batch_run_propagates():
    """batch_run must raise, not return None."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")
    r.remove_agent("WriterAgent")

    with pytest.raises(ValueError, match="not registered"):
        r.batch_run(["test1", "test2"])


def test_error_logged_once():
    """_catch_error should fire exactly once per failure."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")
    r.remove_agent("WriterAgent")

    call_count = 0
    original_catch = r._catch_error

    def counting_catch(e):
        nonlocal call_count
        call_count += 1
        original_catch(e)

    r._catch_error = counting_catch

    with pytest.raises(ValueError):
        r.run("test")

    assert (
        call_count == 1
    ), f"_catch_error called {call_count} times, expected 1"


def test_run_async_error_logged_once():
    """_catch_error should fire exactly once per failure in run_async."""
    r = _make_pipeline("ResearchAgent", "WriterAgent")
    r.remove_agent("WriterAgent")

    call_count = 0
    original_catch = r._catch_error

    def counting_catch(e):
        nonlocal call_count
        call_count += 1
        original_catch(e)

    r._catch_error = counting_catch

    with pytest.raises(ValueError):
        asyncio.run(r.run_async("test"))

    assert (
        call_count == 1
    ), f"_catch_error called {call_count} times, expected 1"


def test_successful_run_returns_result(model):
    """A successful run must return a non-None result."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")

    result = r.run("What is 2+2?")
    assert isinstance(result, str)
    assert result.endswith("WriterAgent: answer 2")


def test_successful_callable_returns_result(model):
    """__call__ on success must return a result."""
    agents = create_sample_agents()
    r = _make_rearrange(agents, "ResearchAgent -> WriterAgent")

    result = r("What is 2+2?")
    assert result.endswith("WriterAgent: answer 2")
    assert len(model.requests) == 2


# ============================================================================
# Repeated Agent Flow Tests
# ============================================================================


def create_repeated_flow_agents():
    """Create agents for repeated flow testing."""
    return [
        Agent(
            agent_name="Writer",
            agent_description="Expert in writing content",
            system_prompt="You are a writer. Write one concise sentence.",
            model_name="gpt-5.4-mini",
            max_loops=1,
            verbose=False,
        ),
        Agent(
            agent_name="Reviewer",
            agent_description="Expert in reviewing content",
            system_prompt="You are a reviewer. Give one critique.",
            model_name="gpt-5.4-mini",
            max_loops=1,
            verbose=False,
        ),
    ]


def test_repeated_agent_flow_valid():
    """Test that flows with repeated agents pass validation."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
    )

    assert agent_rearrange.validate_flow() is True


def test_repeated_agent_awareness_position_0():
    """Test that the first occurrence of a repeated agent gets correct awareness."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
    )

    awareness = agent_rearrange._get_sequential_awareness(
        "Writer", agent_rearrange.steps, task_idx=0
    )

    assert "Agent behind" in awareness
    assert "Reviewer" in awareness
    assert "Agent ahead" not in awareness


def test_repeated_agent_awareness_position_2():
    """Test that the second occurrence of a repeated agent gets correct awareness."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
    )

    awareness = agent_rearrange._get_sequential_awareness(
        "Writer", agent_rearrange.steps, task_idx=2
    )

    assert "Agent ahead" in awareness
    assert "Reviewer" in awareness
    assert "Agent behind" not in awareness


def test_repeated_agent_awareness_differs_per_position():
    """Test that each occurrence of a repeated agent gets different awareness."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
    )

    tasks = agent_rearrange.flow.split("->")
    awareness_0 = agent_rearrange._get_sequential_awareness(
        "Writer", tasks, task_idx=0
    )
    awareness_2 = agent_rearrange._get_sequential_awareness(
        "Writer", tasks, task_idx=2
    )

    assert awareness_0 != awareness_2


def test_repeated_agent_awareness_fallback_without_idx():
    """Test that awareness still works when task_idx is not provided (backward compat)."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
    )

    awareness = agent_rearrange._get_sequential_awareness(
        "Writer", agent_rearrange.steps
    )

    assert awareness is not None
    assert isinstance(awareness, str)
    assert "Sequential awareness" in awareness


def test_repeated_agent_three_occurrences():
    """Test awareness correctness with three occurrences of the same agent."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer -> Reviewer -> Writer",
    )

    tasks = agent_rearrange.flow.split("->")

    a0 = agent_rearrange._get_sequential_awareness(
        "Writer", tasks, task_idx=0
    )
    assert "Agent behind" in a0
    assert "Agent ahead" not in a0

    a2 = agent_rearrange._get_sequential_awareness(
        "Writer", tasks, task_idx=2
    )
    assert "Agent ahead" in a2
    assert "Agent behind" in a2

    a4 = agent_rearrange._get_sequential_awareness(
        "Writer", tasks, task_idx=4
    )
    assert "Agent ahead" in a4
    assert "Agent behind" not in a4


def test_repeated_agent_run(model):
    """Test that a repeated agent flow runs end-to-end."""
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        name="repeated-flow-test",
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
        max_loops=1,
    )

    result = agent_rearrange.run("Write about the moon.")
    assert result.endswith("Writer: answer 3")

    messages = agent_rearrange.conversation.to_dict()
    writer_msgs = [m for m in messages if m.get("role") == "Writer"]
    assert (
        len(writer_msgs) == 2
    ), f"Expected 2 Writer messages, got {len(writer_msgs)}"
    assert [sent[0] for sent in model.sent()] == [
        agents[0].system_prompt,
        agents[1].system_prompt,
        agents[0].system_prompt,
    ]


def test_awareness_not_in_shared_conversation(model):
    """Per-agent sequential awareness must NOT leak into the shared transcript.

    Previously, awareness like "Sequential awareness: Agent ahead: Reviewer"
    was added as a system message visible to every downstream agent, which
    polluted long flows and contributed to persona drift. The new contract:
    awareness is appended to that agent's own task input only.
    """
    agents = create_repeated_flow_agents()

    agent_rearrange = AgentRearrange(
        name="awareness-conv-test",
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
        max_loops=1,
    )

    agent_rearrange.run("Write about rain.")

    assert [role for role, _ in _turns(agent_rearrange)] == [
        "User",
        "Writer",
        "Reviewer",
        "Writer",
    ]
    messages = agent_rearrange.conversation.to_dict()
    leaked = [
        m
        for m in messages
        if "Sequential awareness" in str(m.get("content", ""))
    ]
    assert (
        leaked == []
    ), f"Sequential awareness leaked into the shared conversation: {leaked}"


def test_sequential_awareness_sent_only_with_team_awareness():
    for team_awareness in (False, True):
        agents, calls = _recording_agents(["A", "B"])
        AgentRearrange(
            agents=agents,
            flow="A -> B",
            max_loops=1,
            team_awareness=team_awareness,
        ).run("go")

        assert len(calls) == 2
        for call in calls:
            system_text = " ".join(
                m["content"]
                for m in call["messages"]
                if m["role"] == "system"
            )
            assert (
                "Sequential awareness" in system_text
            ) is team_awareness


def test_awareness_delivered_per_agent_as_system_message():
    """Awareness rides in the message list, not the agent's system_prompt.

    The prompt is baked into the LLM when it is built, so assigning to
    ``agent.system_prompt`` mid-run never reaches the request. Each repeated
    occurrence of an agent should receive its own awareness system turn, and
    the caller's agents must be left unmutated.
    """
    agents = create_repeated_flow_agents()
    observed_messages: List = []
    originals = {a.agent_name: a.system_prompt for a in agents}

    for agent in agents:
        name = agent.agent_name

        def _make_tracker(agent_name):
            def _track(task=None, messages=None, *a, **kw):
                observed_messages.append((agent_name, messages or []))
                return f"{agent_name} acknowledged"

            return _track

        agent.run = _make_tracker(name)

    rearrange = AgentRearrange(
        agents=agents,
        flow="Writer -> Reviewer -> Writer",
        max_loops=1,
        team_awareness=True,
    )
    rearrange.run("Write about thunder.")

    writer_awareness = [
        "\n".join(
            m["content"]
            for m in messages
            if m.get("role") == "system"
        )
        for name, messages in observed_messages
        if name == "Writer"
    ]
    assert len(writer_awareness) == 2
    assert all(
        "Sequential awareness" in text for text in writer_awareness
    )
    assert (
        writer_awareness[0] != writer_awareness[1]
    ), "Repeated Writer invocations received identical awareness"
    # Awareness is per-run context, never a mutation of the caller's agent.
    for agent in agents:
        assert (
            agent.system_prompt == originals[agent.agent_name]
        ), f"system_prompt for {agent.agent_name} was mutated"


# ============================================================================
# batch_run — return-value correctness (mock-based)
# ============================================================================


class TestBatchRunReturns:
    def test_returns_list_same_length_as_tasks(self):
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = ["t1", "t2", "t3"]
        results = pipeline.batch_run(tasks=tasks, batch_size=10)
        assert isinstance(results, list)
        assert len(results) == len(tasks)

    def test_single_task(self):
        pipeline = _make_pipeline("AgentA", "AgentB")
        results = pipeline.batch_run(
            tasks=["only task"], batch_size=5
        )
        assert len(results) == 1

    def test_empty_task_list(self):
        pipeline = _make_pipeline("AgentA", "AgentB")
        results = pipeline.batch_run(tasks=[], batch_size=5)
        assert results == []

    def test_results_in_input_order(self):
        """Results must match the task order, not thread-completion order."""
        pipeline = _make_pipeline("AgentA", "AgentB", delay=0.02)
        tasks = [f"task-{i}" for i in range(8)]
        results = pipeline.batch_run(tasks=tasks, batch_size=8)
        for i, result in enumerate(results):
            assert (
                f"task-{i}" in result
            ), f"result[{i}] = {result!r} does not contain task-{i}"

    def test_results_across_multiple_batches_ordered(self):
        """Order must be preserved even when tasks span multiple batches."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = [f"item-{i}" for i in range(7)]
        results = pipeline.batch_run(tasks=tasks, batch_size=3)
        assert len(results) == 7
        for i, result in enumerate(results):
            assert f"item-{i}" in result


# ============================================================================
# batch_run — concurrency
# ============================================================================


class TestBatchRunConcurrency:
    def test_tasks_run_concurrently(self):
        """
        Verify concurrency by asserting that at least two tasks overlap in
        execution, rather than relying on wall-clock timing thresholds.
        """
        N = 5
        pipeline = _make_pipeline("SlowAgent", "SlowAgent2")
        tasks = [f"task-{i}" for i in range(N)]

        active_count = 0
        overlap_detected = threading.Event()
        state_lock = threading.Lock()
        original_run = pipeline.run

        def instrumented_run(task, img=None, *a, **kw):
            nonlocal active_count
            with state_lock:
                active_count += 1
                if active_count >= 2:
                    overlap_detected.set()
            try:
                time.sleep(0.05)
                return original_run(task, img, *a, **kw)
            finally:
                with state_lock:
                    active_count -= 1

        pipeline.run = instrumented_run
        results = pipeline.batch_run(tasks=tasks, batch_size=N)

        assert len(results) == N
        assert (
            overlap_detected.is_set()
        ), "Expected at least two batch_run tasks to overlap in execution"

    def test_threadpoolexecutor_is_used(self):
        """Patch the executor to confirm batch_run uses a single pool."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = ["t1", "t2", "t3"]

        with patch(
            "swarms.structs.execution_utils.ContextThreadPoolExecutor",
            wraps=ContextThreadPoolExecutor,
        ) as mock_tpe:
            pipeline.batch_run(tasks=tasks, batch_size=10)
            assert mock_tpe.call_count == 1
            assert mock_tpe.call_args.kwargs == {"max_workers": 3}

    def test_multiple_tasks_reuse_single_executor_bounded_by_batch_size(
        self,
    ):
        """One executor pool bounded by batch_size, not os.cpu_count."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = [f"t{i}" for i in range(6)]

        with (
            patch("os.cpu_count", return_value=1),
            patch(
                "swarms.structs.execution_utils.ContextThreadPoolExecutor",
                wraps=ContextThreadPoolExecutor,
            ) as mock_tpe,
        ):
            pipeline.batch_run(tasks=tasks, batch_size=2)
            assert mock_tpe.call_count == 1
            # batch_size, not the CPU count, sizes the pool.
            assert mock_tpe.call_args.kwargs == {"max_workers": 2}

    def test_slow_task_does_not_stall_later_tasks(self):
        """A freed worker starts the next task without waiting for a straggler."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        third_started = threading.Event()

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            if task == "slow":
                assert third_started.wait(timeout=1.0)
            elif task == "fast2":
                third_started.set()
            return f"done:{task}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            results = pipeline.batch_run(
                tasks=["slow", "fast1", "fast2"], batch_size=2
            )

        assert results == ["done:slow", "done:fast1", "done:fast2"]


# ============================================================================
# batch_run — conversation isolation
# ============================================================================


class TestConversationIsolation:
    def test_original_conversation_not_mutated(self):
        """The pipeline's own conversation should not change after batch_run."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        original_msg_count = len(
            pipeline.conversation.conversation_history
        )

        pipeline.batch_run(tasks=["task1", "task2"], batch_size=5)

        after_msg_count = len(
            pipeline.conversation.conversation_history
        )
        assert (
            after_msg_count == original_msg_count
        ), "pipeline.conversation was mutated by batch_run"

    def test_each_task_gets_own_conversation_copy(self):
        """Each worker clone must have its own conversation, not share one."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = ["alpha", "beta", "gamma"]

        seen_conversations: list = []

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            seen_conversations.append(self_inner.conversation)
            return f"result:{task}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            pipeline.batch_run(tasks=tasks, batch_size=10)

        assert len(seen_conversations) == len(tasks)
        assert all(
            c.time_enabled and c.message_id_on
            for c in seen_conversations
        )
        for i in range(len(seen_conversations)):
            for j in range(i + 1, len(seen_conversations)):
                assert (
                    seen_conversations[i] is not seen_conversations[j]
                ), f"Tasks {i} and {j} shared the same conversation object"

    def test_stateful_agent_state_does_not_bleed_across_tasks(self):
        """
        Regression: concurrent tasks must not corrupt each other's results
        via shared agent state. With deepcopy each task owns its own agent
        instance, so last_task cannot be overwritten by a racing thread.
        """

        class StatefulAgent:
            def __init__(self, name: str):
                self.agent_name = name
                self.system_prompt = ""
                self.last_task = None

            def run(self, task, *args, **kwargs):
                time.sleep(0.05)
                self.last_task = task
                return f"{self.agent_name}::{self.last_task}"

        pipeline = AgentRearrange(
            agents=[StatefulAgent("A"), StatefulAgent("B")],
            flow="A -> B",
            max_loops=1,
            autosave=False,
            output_type="final",
        )

        N = 10
        tasks = [f"t{i}" for i in range(N)]
        results = pipeline.batch_run(tasks=tasks, batch_size=N)

        assert len(results) == N
        for i, result in enumerate(results):
            assert f"t{i}" in str(
                result
            ), f"result[{i}] missing 't{i}': {result!r} — agent state race detected"


# ============================================================================
# batch_run — image forwarding
# ============================================================================


class TestBatchRunWithImages:
    def test_img_list_passed_per_task(self):
        """When img is provided, each task receives its corresponding image path."""
        received: List[Optional[str]] = []

        agent_a = _make_agent("AgentA")
        agent_b = _make_agent("AgentB")

        pipeline = AgentRearrange(
            agents=[agent_a, agent_b],
            flow="AgentA -> AgentB",
            max_loops=1,
            autosave=False,
            output_type="final",
        )

        tasks = ["t1", "t2", "t3"]
        images = ["img1.png", "img2.png", "img3.png"]

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            received.append(img)
            return f"result:{task}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            results = pipeline.batch_run(
                tasks=tasks, img=images, batch_size=5
            )

        assert len(results) == 3
        assert sorted(received) == sorted(images)

    def test_no_img_passes_none(self):
        """When img is omitted, None is passed as img for every task."""
        received_imgs: List[Optional[str]] = []

        agent_a = _make_agent("AgentA")
        agent_b = _make_agent("AgentB")

        pipeline = AgentRearrange(
            agents=[agent_a, agent_b],
            flow="AgentA -> AgentB",
            max_loops=1,
            autosave=False,
            output_type="final",
        )

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            received_imgs.append(img)
            return f"result:{task}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            pipeline.batch_run(tasks=["t1", "t2"], batch_size=5)

        assert all(img is None for img in received_imgs)


# ============================================================================
# batch_run — batch_size validation
# ============================================================================


class TestBatchSizeBoundaries:
    @pytest.mark.parametrize("batch_size", [1, 2, 3, 5, 100])
    def test_various_batch_sizes_return_all_results(self, batch_size):
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = [f"task-{i}" for i in range(5)]
        results = pipeline.batch_run(
            tasks=tasks, batch_size=batch_size
        )
        assert len(results) == len(tasks)

    def test_batch_size_one_still_uses_executor(self):
        """Even batch_size=1 should go through the executor."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        with patch(
            "swarms.structs.execution_utils.ContextThreadPoolExecutor",
            wraps=ContextThreadPoolExecutor,
        ) as mock_tpe:
            pipeline.batch_run(tasks=["only"], batch_size=1)
            assert mock_tpe.call_count == 1

    @pytest.mark.parametrize("batch_size", [0, -1, -10])
    def test_invalid_batch_size_raises(self, batch_size):
        """batch_size <= 0 must raise ValueError immediately."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        with pytest.raises(ValueError, match="batch_size"):
            pipeline.batch_run(tasks=["t1"], batch_size=batch_size)

    def test_img_length_mismatch_raises(self):
        """Mismatched img and tasks lengths must raise ValueError."""
        pipeline = _make_pipeline("AgentA", "AgentB")
        with pytest.raises(ValueError, match="img length"):
            pipeline.batch_run(
                tasks=["t1", "t2"], img=["img1.png"], batch_size=5
            )


# ============================================================================
# Context management: what each agent is actually sent
# ============================================================================


def _scripted_agent(name, seen):
    """
    A real Agent whose LLM call is stubbed.

    Real, not a MagicMock, because the behaviour under test lives in the
    agent's own conversation state - short_memory and the message list built
    from it - which a mock does not have.
    """
    agent = Agent(
        agent_name=name,
        model_name="gpt-5.4-mini",
        max_loops=1,
        persistent_memory=False,
        print_on=False,
        autosave=False,
    )

    def fake_call_llm(task=None, *args, **kwargs):
        messages = kwargs.get("messages") or []
        seen.append((name, messages))
        return f"[{name}-out]"

    agent.call_llm = fake_call_llm
    return agent


class TestAgentContextManagement:
    """
    Each agent must receive only what is new to it.

    Previously every agent was handed the whole shared conversation on every
    invocation. That history landed in the agent's own memory, so the next
    invocation re-sent it on top - context grew exponentially across loops and
    the agent saw its own output twice, the second time mislabelled as the
    user's words.
    """

    def test_context_does_not_grow_exponentially(self):
        seen = []
        rearrange = AgentRearrange(
            agents=[
                _scripted_agent("A", seen),
                _scripted_agent("B", seen),
            ],
            flow="A -> B",
            max_loops=3,
        )
        rearrange.run("Draft a plan.")

        sizes = [
            sum(len(str(m.get("content"))) for m in messages)
            for _, messages in seen
        ]
        assert len(sizes) == 6, f"expected 6 turns, got {len(sizes)}"

        # Exponential growth roughly doubled every turn and reached ~1150
        # characters by turn 6 for this tiny task.
        assert (
            sizes[-1] < 400
        ), f"context grew to {sizes[-1]} chars by turn 6: {sizes}"

    def test_an_agent_does_not_receive_its_own_output_twice(self):
        seen = []
        rearrange = AgentRearrange(
            agents=[
                _scripted_agent("A", seen),
                _scripted_agent("B", seen),
            ],
            flow="A -> B",
            max_loops=2,
        )
        rearrange.run("Draft a plan.")

        # A's second turn is the third entry.
        _, messages = seen[2]
        blob = "".join(str(m.get("content")) for m in messages)
        assert (
            blob.count("[A-out]") == 1
        ), f"A saw its own output {blob.count('[A-out]')} times: {messages}"

    def test_an_agents_own_output_arrives_as_an_assistant_turn(self):
        seen = []
        rearrange = AgentRearrange(
            agents=[
                _scripted_agent("A", seen),
                _scripted_agent("B", seen),
            ],
            flow="A -> B",
            max_loops=2,
        )
        rearrange.run("Draft a plan.")

        _, messages = seen[2]
        assistant = [m for m in messages if m["role"] == "assistant"]
        assert any(
            "[A-out]" in str(m["content"]) for m in assistant
        ), "the agent's own prior answer was not an assistant turn"

        users = [m for m in messages if m["role"] == "user"]
        assert not any(
            "A: [A-out]" in str(m["content"]) for m in users
        ), "the agent's own output came back mislabelled as the user's"

    def test_the_shared_conversation_records_answers_not_transcripts(
        self,
    ):
        """
        agent.run() honours output_type, which defaults to
        "str-all-except-first" - the agent's whole conversation. Recording
        that as the agent's contribution re-injected everything it had been
        given, which is what made the growth exponential.
        """
        seen = []
        rearrange = AgentRearrange(
            agents=[
                _scripted_agent("A", seen),
                _scripted_agent("B", seen),
            ],
            flow="A -> B",
            max_loops=2,
        )
        rearrange.run("Draft a plan.")

        contributions = [
            m["content"]
            for m in rearrange.conversation.conversation_history
            if m["role"] in ("A", "B")
        ]
        assert contributions == [
            "[A-out]",
            "[B-out]",
            "[A-out]",
            "[B-out]",
        ], f"agents recorded more than their answers: {contributions}"

    def test_a_second_task_still_receives_the_full_context(self):
        """
        The per-agent delivery cursor must reset per task, or a reused
        instance tells the next task's agents there is nothing new.
        """
        seen = []
        rearrange = AgentRearrange(
            agents=[
                _scripted_agent("A", seen),
                _scripted_agent("B", seen),
            ],
            flow="A -> B",
            max_loops=1,
        )
        rearrange.run("first task")
        seen.clear()
        rearrange.run("second task")

        _, messages = seen[0]
        blob = "".join(str(m.get("content")) for m in messages)
        assert (
            "second task" in blob
        ), f"the second task never reached the agent: {messages}"


# ============================================================================
# concurrent_run — per-task isolation
# ============================================================================


class TestConcurrentRunIsolation:
    def test_each_task_gets_own_clone_conversation(self):
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = ["alpha", "beta", "gamma"]
        seen_conversations = []
        parent_conversation = pipeline.conversation
        parent_message_count = len(
            parent_conversation.conversation_history
        )

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            seen_conversations.append(self_inner.conversation)
            self_inner.conversation.add("user", task)
            return f"result:{task}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            results = pipeline.concurrent_run(
                tasks=tasks, max_workers=1
            )

        assert results == [f"result:{task}" for task in tasks]
        assert len(seen_conversations) == len(tasks)
        assert all(
            conversation is not parent_conversation
            for conversation in seen_conversations
        )
        assert len({id(c) for c in seen_conversations}) == len(tasks)
        assert (
            len(parent_conversation.conversation_history)
            == parent_message_count
        )

    def test_img_pairing_survives_isolated_closure(self):
        pipeline = _make_pipeline("AgentA", "AgentB")
        tasks = ["t1", "t2", "t3"]
        images = ["img1.png", "img2.png", "img3.png"]
        received = []
        parent_conversation = pipeline.conversation

        def _mock_run(self_inner, task=None, img=None, *a, **kw):
            received.append((task, img, self_inner.conversation))
            return f"{task}:{img}"

        with patch.object(AgentRearrange, "_run", _mock_run):
            results = pipeline.concurrent_run(
                tasks=tasks, img=images, max_workers=1
            )

        assert results == [
            f"{task}:{img}" for task, img in zip(tasks, images)
        ]
        assert [(task, img) for task, img, _ in received] == list(
            zip(tasks, images)
        )
        assert all(
            conversation is not parent_conversation
            for _, _, conversation in received
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================================
# Context shape — agents receive typed chat turns, not one flattened blob
# ============================================================================


def _recording_agents(names):
    """Agents whose run() records the context it was handed."""
    calls = []
    agents = []
    for name in names:
        agent = Agent(
            agent_name=name,
            system_prompt=f"You are {name}.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=False,
        )

        def _make(agent_obj, agent_name):
            def _run(task=None, messages=None, **kwargs):
                calls.append(
                    {
                        "agent": agent_name,
                        "task": task,
                        "messages": list(messages or []),
                    }
                )
                answer = f"{agent_name}-answer"
                agent_obj.short_memory.add(
                    role=agent_name, content=answer
                )
                return answer

            return _run

        agent.run = _make(agent, name)
        agents.append(agent)
    return agents, calls


def test_agents_receive_typed_turns_not_one_user_blob():
    """Peers arrive as separate messages, not concatenated into the task."""
    agents, calls = _recording_agents(["A", "B", "C"])
    AgentRearrange(
        agents=agents, flow="A -> B -> C", max_loops=1
    ).run("the original task")

    first, last = calls[0], calls[-1]

    # The first agent gets the raw task, not a "User: ..." rendering of it.
    assert first["task"] == "the original task"
    assert not [m for m in first["messages"] if m["role"] != "system"]

    # The last agent sees each prior speaker as its own message.
    assert last["agent"] == "C"
    contents = [m["content"] for m in last["messages"]] + [
        last["task"]
    ]
    assert "the original task" in contents
    assert any("A-answer" in c for c in contents)
    assert any("B-answer" in c for c in contents)

    # None of it is crammed into a single string.
    assert len(last["messages"]) >= 2


def test_agent_sees_its_own_output_as_assistant():
    """An agent's own prior turn must not come back labelled as the user's."""
    agents, calls = _recording_agents(["A", "B"])
    AgentRearrange(agents=agents, flow="A -> B", max_loops=2).run(
        "go"
    )

    second_a = [c for c in calls if c["agent"] == "A"][1]
    assistant = [
        m["content"]
        for m in second_a["messages"]
        if m["role"] == "assistant"
    ]
    assert "A-answer" in assistant

    # B's contribution reaches A as a user turn, attributed to B.
    user_text = " ".join(
        m["content"]
        for m in second_a["messages"]
        if m["role"] == "user"
    )
    assert "B-answer" in user_text or "B-answer" in second_a["task"]


def test_team_awareness_is_a_system_turn_not_user_prose():
    """Flow structure must not be rendered as 'system: ...' inside a user turn."""
    agents, calls = _recording_agents(["A", "B"])
    AgentRearrange(
        agents=agents, flow="A -> B", max_loops=1, team_awareness=True
    ).run("go")

    first = calls[0]
    user_text = " ".join(
        m["content"] for m in first["messages"] if m["role"] == "user"
    ) + str(first["task"])
    assert "system:" not in user_text.lower()

    system_text = " ".join(
        m["content"]
        for m in first["messages"]
        if m["role"] == "system"
    )
    assert "Sequential" in system_text


def test_conversation_does_not_leak_between_runs():
    """A reused instance must not serve the previous task's transcript."""
    agents, calls = _recording_agents(["A", "B"])
    rearrange = AgentRearrange(
        agents=agents, flow="A -> B", max_loops=1
    )
    rearrange.run("first task")
    calls.clear()
    rearrange.run("second task")

    everything = " ".join(
        [str(c["task"]) for c in calls]
        + [m["content"] for c in calls for m in c["messages"]]
    )
    assert "second task" in everything
    assert "first task" not in everything


def test_concurrent_step_records_answers_not_transcripts():
    """A parallel step must contribute each agent's answer to the transcript."""
    agents, _ = _recording_agents(["A", "B", "C"])
    rearrange = AgentRearrange(
        agents=agents, flow="A -> B, C", max_loops=1
    )
    rearrange.run("go")

    recorded = {
        m["role"]: m["content"]
        for m in rearrange.conversation.conversation_history
    }
    assert recorded["B"] == "B-answer"
    assert recorded["C"] == "C-answer"


class _RecordingSwarm:
    """A swarm stand-in that records each task it is given."""

    def __init__(self, name):
        self.name = name
        self.tasks = []

    def run(self, task, img=None):
        self.tasks.append(task)
        return f"{self.name}-answer"


def test_nested_swarm_runs_as_a_sequential_step():
    """A swarm in the flow reads the conversation so far and records its answer."""
    agents, calls = _recording_agents(["A", "B"])
    swarm = _RecordingSwarm("Team")
    rearrange = AgentRearrange(
        agents=[agents[0], swarm, agents[1]],
        flow="A -> Team -> B",
        max_loops=1,
    )
    rearrange.run("plan the launch")

    assert len(swarm.tasks) == 1
    assert "plan the launch" in swarm.tasks[0]
    assert "A: A-answer" in swarm.tasks[0]
    recorded = {
        m["role"]: m["content"]
        for m in rearrange.conversation.conversation_history
    }
    assert recorded["Team"] == "Team-answer"
    assert calls[-1]["task"] == "Team: Team-answer"
    assert rearrange.agents[1].swarm is swarm


def test_nested_swarm_runs_in_a_parallel_step():
    """A swarm can share a parallel step with an agent."""
    agents, _ = _recording_agents(["A", "B"])
    swarm = _RecordingSwarm("Team")
    rearrange = AgentRearrange(
        agents=agents + [swarm], flow="A -> Team, B", max_loops=1
    )
    rearrange.run("go")

    assert "A: A-answer" in swarm.tasks[0]
    recorded = {
        m["role"]: m["content"]
        for m in rearrange.conversation.conversation_history
    }
    assert recorded["Team"] == "Team-answer"
    assert recorded["B"] == "B-answer"


def test_nested_swarm_can_repeat_in_the_flow():
    """A swarm can run in more than one step and sees its earlier answer."""
    agents, _ = _recording_agents(["A"])
    swarm = _RecordingSwarm("Team")
    rearrange = AgentRearrange(
        agents=[swarm] + agents, flow="Team -> A -> Team", max_loops=1
    )
    rearrange.run("go")

    assert len(swarm.tasks) == 2
    assert "Team: Team-answer" in swarm.tasks[1]
    assert "A: A-answer" in swarm.tasks[1]


def test_nested_swarm_streams_its_output_as_one_chunk():
    """Streaming a flow yields a swarm's whole output at once."""
    rearrange = AgentRearrange(
        agents=[_RecordingSwarm("Team")], flow="Team", max_loops=1
    )

    assert list(rearrange.run_stream("go")) == [
        ("Team", "Team-answer")
    ]


@pytest.mark.parametrize(
    "start",
    [lambda r: r.run("go"), lambda r: list(r.run_stream("go"))],
    ids=["run", "run_stream"],
)
def test_unknown_name_in_flow_raises_before_any_step_runs(start):
    """A misspelled name fails the run before an earlier step is paid for."""
    swarm = _RecordingSwarm("Team")
    rearrange = AgentRearrange(
        agents=[swarm], flow="Team -> Reviewr", max_loops=1
    )

    with pytest.raises(ValueError, match="Reviewr"):
        start(rearrange)

    assert swarm.tasks == []


def test_nested_swarm_without_a_name_is_rejected():
    """A swarm needs a name for the flow to reference it."""
    with pytest.raises(ValueError, match="needs a name"):
        AgentRearrange(agents=[_RecordingSwarm("")], flow="x")


def test_two_different_members_with_one_name_are_rejected():
    """Two members sharing a name raise; one member listed twice is fine."""
    writer, team = _make_agent("Writer"), _RecordingSwarm("Team")
    with pytest.raises(ValueError, match="'Writer'"):
        AgentRearrange(
            agents=[writer, _make_agent("Writer")],
            flow="Writer -> Writer",
            channel=MagicMock(),
        )
    assert writer.channel is not None
    AgentRearrange(
        agents=[writer, writer, team, team], flow="Writer -> Team"
    )


class _HangingStreamer:
    def __init__(self, name):
        self.agent_name = name
        self.cancelled = threading.Event()

    async def arun_stream(self, task=None, messages=None, **kwargs):
        yield f"{self.agent_name}-token"
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


def test_closing_run_stream_cancels_the_agent_still_streaming():
    """A consumer that stops reading stops the agent it no longer reads."""
    first, second = _HangingStreamer("A"), _HangingStreamer("B")
    stream = AgentRearrange(
        agents=[first, second], flow="A -> B"
    ).run_stream("go")

    next(stream)
    stream.close()

    assert first.cancelled.wait(5)
