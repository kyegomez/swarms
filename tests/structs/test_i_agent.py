import pytest

from swarms.agents.i_agent import IterativeReflectiveExpansion
from swarms.agents.llm_manager import DEFAULT_MODEL_NAME


def test_ire_agent_initialization():
    """Test IRE agent initialization with default parameters"""
    agent = IterativeReflectiveExpansion()

    assert agent is not None
    assert agent.agent_name == "General-Reasoning-Agent"
    assert agent.max_loops == 5
    assert agent.output_type == "dict"
    assert agent.agent.model_name == DEFAULT_MODEL_NAME


def test_ire_agent_custom_initialization():
    """Test IRE agent initialization with custom parameters"""
    from swarms.structs.agent import Agent

    agent = IterativeReflectiveExpansion(
        agent_name="Custom-IRE-Agent",
        description="A custom reasoning agent",
        max_loops=3,
        model_name="gpt-5.4-mini",
        output_type="string",
    )

    assert agent.agent_name == "Custom-IRE-Agent"
    assert agent.description == "A custom reasoning agent"
    assert agent.max_loops == 3
    assert agent.output_type == "string"

    caller = Agent(agent_name="Caller", output_type="final")
    assert IterativeReflectiveExpansion(agent=caller).agent is caller


def test_ire_agent_execution():
    """Test IRE agent execution with a simple problem"""
    agent = IterativeReflectiveExpansion(
        agent_name="Test-IRE-Agent",
        model_name="gpt-5.4",
        max_loops=2,
        output_type="dict",
    )

    # Test with a simple reasoning task
    task = "What are three main benefits of renewable energy?"
    result = agent.run(task)

    # Result should not be None
    assert result is not None
    # Result should be dict or string based on output_type
    assert isinstance(result, (str, dict))


def test_ire_agent_generate_hypotheses():
    """Test IRE agent hypothesis generation"""
    agent = IterativeReflectiveExpansion(
        agent_name="Hypothesis-Test-Agent",
        max_loops=1,
    )

    task = "How can we reduce carbon emissions?"
    hypotheses = agent.generate_initial_hypotheses(task)

    assert hypotheses is not None
    assert isinstance(hypotheses, list)
    assert len(hypotheses) > 0


def test_ire_agent_workflow():
    """Test complete IRE agent workflow with iterative refinement"""
    agent = IterativeReflectiveExpansion(
        agent_name="Workflow-Test-Agent",
        description="Agent for testing complete workflow",
        model_name="gpt-5.4",
        max_loops=2,
        output_type="dict",
    )

    # Test with a problem that requires iterative refinement
    task = "Design an efficient public transportation system for a small city"
    result = agent.run(task)

    # Verify the result is valid
    assert result is not None
    assert isinstance(result, (str, dict))

    # Check that conversation was populated during execution
    assert agent.conversation is not None


def test_ire_agent_steps_read_only_the_latest_reply():
    from unittest.mock import patch

    from swarms.structs.agent import Agent

    simulated = []

    def fake_call_llm(self, task=None, *args, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        if "possible approaches" in prompt:
            return "Approach A\nApproach B"
        if prompt.startswith("Simulate"):
            simulated.append(prompt.rsplit("Reasoning Path: ", 1)[1])
            return "Outcome: ok\nScore: 0.9\nErrors: none"
        if "most promising" in prompt:
            return "Approach A"
        return "Final plan"

    agent = IterativeReflectiveExpansion(
        max_loops=2, output_type="final"
    )

    with patch.object(Agent, "call_llm", fake_call_llm):
        result = agent.run("Plan a picnic")

    assert simulated == ["Approach A", "Approach B", "Approach A"]
    assert result == "Final plan"


def test_ire_agent_usage_sums_every_call_across_runs(monkeypatch):
    from swarms.structs.agent import Agent
    from swarms.utils.litellm_wrapper import add_usage, empty_usage

    calls = []

    def fake_call_llm(self, task=None, *args, **kwargs):
        calls.append(str(kwargs["messages"]))
        add_usage(
            self._usage, {"input_tokens": 10, "total_tokens": 12}
        )
        return "Approach A\nScore: 0.9"

    monkeypatch.setattr(Agent, "call_llm", fake_call_llm)
    agent = IterativeReflectiveExpansion(max_loops=1)
    assert agent.usage == empty_usage()

    agent.run("Plan a picnic")
    first = len(calls)
    assert agent.usage["input_tokens"] == 10 * first

    second = agent.run("Plan a party")
    assert len(calls) == 2 * first
    assert agent.usage["total_tokens"] == 12 * len(calls)
    assert second[0]["content"] == "Plan a party"
    assert "Plan a picnic" not in str(second) + calls[first]


@pytest.mark.parametrize(
    "reply, expected",
    [
        (
            "1. Outcome: ok\n2. Score: 0.9\n3. Errors: none",
            ("ok", 0.9, "none"),
        ),
        (
            "**Outcome:** ok\n**Score:** 0.9\n**Errors:** none",
            ("ok", 0.9, "none"),
        ),
        (
            "**Outcome: ok**\n**Score: 0.9**\n**Errors: none**",
            ("ok", 0.9, "none"),
        ),
        (
            "Outcome: ok\nScore: 9/10\nErrors: none",
            ("ok", 0.9, "none"),
        ),
        (
            "- Outcome: ok\n- Score: 90%\n- Errors: none",
            ("ok", 0.9, "none"),
        ),
        (
            "Outcome: ok\nScore: 1 (out of 10)\nErrors: slow",
            ("ok", 0.0, "slow"),
        ),
        (
            "Outcome: ok\nScore: high\nErrors: vague",
            ("ok", 0.0, "vague"),
        ),
    ],
)
def test_simulate_path_reads_the_score_however_the_reply_is_laid_out(
    reply, expected
):
    from unittest.mock import patch

    from swarms.structs.agent import Agent

    def fake_call_llm(self, task=None, *args, **kwargs):
        return reply

    agent = IterativeReflectiveExpansion(max_loops=1)

    with patch.object(Agent, "call_llm", fake_call_llm):
        assert agent.simulate_path("Approach A") == expected


def test_simulate_path_reads_the_reply_when_the_agent_echoes_the_prompt():
    from unittest.mock import patch

    from swarms.structs.agent import Agent

    def fake_call_llm(self, task=None, *args, **kwargs):
        if kwargs["messages"][-1]["content"].startswith("Simulate"):
            return "1. Outcome: ok\n2. Score: 0.9\n3. Errors: none"
        return "Approach A"

    caller = Agent(agent_name="Caller", print_on=False)
    agent = IterativeReflectiveExpansion(agent=caller)

    with patch.object(Agent, "call_llm", fake_call_llm):
        agent.generate_initial_hypotheses("Plan a picnic")
        assert agent.simulate_path("Approach A") == (
            "ok",
            0.9,
            "none",
        )
