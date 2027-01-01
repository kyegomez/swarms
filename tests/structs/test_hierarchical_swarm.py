import json
import os
import re
import threading
from typing import Any

import pytest

from swarms import Agent, PlannerGeneratorEvaluator
from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.prompts.hierarchical_swarm_prompts import (
    DIRECTOR_LOOP_REPORT_PROMPT,
    DIRECTOR_SYNTHESIS_PROMPT,
    WORKER_ORDER_PROMPT,
)
from swarms.schemas.hs_schemas import OrderBatch
from swarms.schemas.planner_worker_schemas import (
    CycleVerdict,
    PlannerTask,
)
from swarms.structs.hierarchical_swarm import (
    HierarchicalOrder,
    HierarchicalSwarm,
)
from swarms.structs.ma_blocks import find_agent_by_name
from swarms.structs.multi_agent_exec import run_single_agent
from swarms.structs.planner_worker_swarm import (
    PlannerWorkerSwarm,
    TaskQueue,
)
from swarms.utils.workspace_utils import get_workspace_dir


def test_hierarchical_swarm_basic_initialization():
    """Test basic HierarchicalSwarm initialization"""
    # Create worker agents
    research_agent = Agent(
        agent_name="Research-Specialist",
        agent_description="Specialist in research and data collection",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    analysis_agent = Agent(
        agent_name="Analysis-Expert",
        agent_description="Expert in data analysis and insights",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    implementation_agent = Agent(
        agent_name="Implementation-Manager",
        agent_description="Manager for implementation and execution",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create swarm with agents
    swarm = HierarchicalSwarm(
        name="Research-Analysis-Implementation-Swarm",
        description="Hierarchical swarm for comprehensive project execution",
        agents=[research_agent, analysis_agent, implementation_agent],
        max_loops=1,
    )

    # Verify initialization
    assert swarm.name == "Research-Analysis-Implementation-Swarm"
    assert (
        swarm.description
        == "Hierarchical swarm for comprehensive project execution"
    )
    assert len(swarm.agents) == 3
    assert swarm.max_loops == 1
    assert swarm.director is not None


def test_hierarchical_swarm_with_director():
    """Test HierarchicalSwarm with custom director"""
    # Create a custom director
    director = Agent(
        agent_name="Project-Director",
        agent_description="Senior project director with extensive experience",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create worker agents
    developer = Agent(
        agent_name="Senior-Developer",
        agent_description="Senior software developer",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    tester = Agent(
        agent_name="QA-Lead",
        agent_description="Quality assurance lead",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create swarm with custom director
    swarm = HierarchicalSwarm(
        name="Software-Development-Swarm",
        description="Hierarchical swarm for software development projects",
        director=director,
        agents=[developer, tester],
        max_loops=2,
    )

    assert swarm.director == director
    assert len(swarm.agents) == 2
    assert swarm.max_loops == 2


def test_hierarchical_swarm_execution():
    """Test HierarchicalSwarm execution with multiple agents"""
    # Create specialized agents
    market_researcher = Agent(
        agent_name="Market-Researcher",
        agent_description="Market research specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    product_strategist = Agent(
        agent_name="Product-Strategist",
        agent_description="Product strategy and planning expert",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    technical_architect = Agent(
        agent_name="Technical-Architect",
        agent_description="Technical architecture and design specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    risk_analyst = Agent(
        agent_name="Risk-Analyst",
        agent_description="Risk assessment and mitigation specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create hierarchical swarm
    swarm = HierarchicalSwarm(
        name="Product-Development-Swarm",
        description="Comprehensive product development hierarchical swarm",
        agents=[
            market_researcher,
            product_strategist,
            technical_architect,
            risk_analyst,
        ],
        max_loops=1,
        verbose=True,
    )

    # Execute swarm
    result = swarm.run(
        "Develop a comprehensive strategy for a new AI-powered healthcare platform"
    )

    # Verify result structure
    assert result is not None
    # HierarchicalSwarm returns a SwarmSpec or conversation history, just ensure it's not None


def test_hierarchical_swarm_multiple_loops():
    """Test HierarchicalSwarm with multiple feedback loops"""
    # Create agents for iterative refinement
    planner = Agent(
        agent_name="Strategic-Planner",
        agent_description="Strategic planning and project management",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    executor = Agent(
        agent_name="Task-Executor",
        agent_description="Task execution and implementation",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    reviewer = Agent(
        agent_name="Quality-Reviewer",
        agent_description="Quality assurance and review specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create swarm with multiple loops for iterative refinement
    swarm = HierarchicalSwarm(
        name="Iterative-Development-Swarm",
        description="Hierarchical swarm with iterative feedback loops",
        agents=[planner, executor, reviewer],
        max_loops=3,  # Allow multiple iterations
        verbose=True,
    )

    # Execute with multiple loops
    result = swarm.run(
        "Create a detailed project plan for implementing a machine learning recommendation system"
    )

    assert result is not None


def test_hierarchical_swarm_error_handling():
    """Test HierarchicalSwarm error handling"""
    # Test with empty agents list
    try:
        HierarchicalSwarm(agents=[])
        assert (
            False
        ), "Should have raised ValueError for empty agents list"
    except ValueError as e:
        assert "agents" in str(e).lower() or "empty" in str(e).lower()

    # Test with invalid max_loops
    researcher = Agent(
        agent_name="Test-Researcher",
        agent_description="Test researcher",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    try:
        HierarchicalSwarm(agents=[researcher], max_loops=0)
        assert (
            False
        ), "Should have raised ValueError for invalid max_loops"
    except ValueError as e:
        assert "max_loops" in str(e).lower() or "0" in str(e)


def test_hierarchical_swarm_collaboration_prompts():
    """Test HierarchicalSwarm with collaboration prompts enabled"""
    # Create agents
    data_analyst = Agent(
        agent_name="Data-Analyst",
        agent_description="Data analysis specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    business_analyst = Agent(
        agent_name="Business-Analyst",
        agent_description="Business analysis specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create swarm with collaboration prompts
    swarm = HierarchicalSwarm(
        name="Collaborative-Analysis-Swarm",
        description="Hierarchical swarm with enhanced collaboration",
        agents=[data_analyst, business_analyst],
        max_loops=1,
        add_collaboration_prompt=True,
    )

    # Check that collaboration prompts were added to agents
    assert data_analyst.system_prompt is not None
    assert business_analyst.system_prompt is not None

    # Execute swarm
    result = swarm.run(
        "Analyze customer behavior patterns and provide business recommendations"
    )
    assert result is not None


def test_hierarchical_swarm_real_world_scenario():
    """Test HierarchicalSwarm in a realistic business scenario"""
    # Create agents representing different business functions
    market_intelligence = Agent(
        agent_name="Market-Intelligence-Director",
        agent_description="Director of market intelligence and competitive analysis",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    product_strategy = Agent(
        agent_name="Product-Strategy-Manager",
        agent_description="Product strategy and roadmap manager",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    engineering_lead = Agent(
        agent_name="Engineering-Lead",
        agent_description="Senior engineering lead and technical architect",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    operations_manager = Agent(
        agent_name="Operations-Manager",
        agent_description="Operations and implementation manager",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    compliance_officer = Agent(
        agent_name="Compliance-Officer",
        agent_description="Legal compliance and regulatory specialist",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    # Create comprehensive hierarchical swarm
    swarm = HierarchicalSwarm(
        name="Enterprise-Strategy-Swarm",
        description="Enterprise-level strategic planning and execution swarm",
        agents=[
            market_intelligence,
            product_strategy,
            engineering_lead,
            operations_manager,
            compliance_officer,
        ],
        max_loops=2,
        verbose=True,
        add_collaboration_prompt=True,
    )

    # Test with complex enterprise scenario
    result = swarm.run(
        "Develop a comprehensive 5-year strategic plan for our company to become a leader in "
        "AI-powered enterprise solutions. Consider market opportunities, competitive landscape, "
        "technical requirements, operational capabilities, and regulatory compliance."
    )

    assert result is not None


def test_hierarchical_swarm_autosave_creates_workspace_dir(
    monkeypatch, tmp_path
):
    """Test that HierarchicalSwarm with autosave=True creates a workspace directory."""
    get_workspace_dir.cache_clear()
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))

    agent1 = Agent(
        agent_name="Autosave-Hierarchical-1",
        agent_description="Agent for autosave test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )
    agent2 = Agent(
        agent_name="Autosave-Hierarchical-2",
        agent_description="Agent for autosave test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    swarm = HierarchicalSwarm(
        name="Autosave-Test-Swarm",
        description="Hierarchical swarm for autosave test",
        agents=[agent1, agent2],
        max_loops=1,
        autosave=True,
        verbose=False,
    )

    assert swarm.autosave is True
    assert swarm.swarm_workspace_dir is not None
    assert os.path.isdir(swarm.swarm_workspace_dir)
    assert "HierarchicalSwarm" in swarm.swarm_workspace_dir
    assert "Autosave-Test-Swarm" in swarm.swarm_workspace_dir

    get_workspace_dir.cache_clear()


def test_hierarchical_swarm_autosave_saves_conversation_after_run(
    monkeypatch, tmp_path
):
    """Test that HierarchicalSwarm saves conversation_history.json after run when autosave=True."""
    get_workspace_dir.cache_clear()
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))

    agent1 = Agent(
        agent_name="Autosave-Run-Hierarchical-1",
        agent_description="Agent for autosave run test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )
    agent2 = Agent(
        agent_name="Autosave-Run-Hierarchical-2",
        agent_description="Agent for autosave run test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    swarm = HierarchicalSwarm(
        name="Autosave-Run-Swarm",
        description="Hierarchical swarm for autosave run test",
        agents=[agent1, agent2],
        max_loops=1,
        autosave=True,
        verbose=False,
    )

    result = swarm.run(task="Say hello in one short sentence.")
    assert result is not None

    conversation_path = os.path.join(
        swarm.swarm_workspace_dir, "conversation_history.json"
    )
    assert os.path.isfile(
        conversation_path
    ), f"Expected conversation_history.json at {conversation_path}"

    get_workspace_dir.cache_clear()


##############################################################################
# Director settings and worker recovery tests
##############################################################################


class StubAgent:
    def __init__(
        self,
        agent_name: str,
        outputs: list[Any],
    ):
        self.agent_name = agent_name
        self.name = agent_name
        self.description = f"{agent_name} test agent"
        self.system_prompt = self.description
        self.outputs = iter(outputs)
        self.calls = 0
        self.output_type = "dict"
        self.usage = {}

    def run(self, *args, **kwargs):
        self.calls += 1
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


def make_recovery_swarm(
    director: StubAgent,
    workers: list[StubAgent],
    **kwargs,
) -> HierarchicalSwarm:
    # A stubbed run must not build a live report agent.
    kwargs.setdefault("director_synthesis", False)
    return HierarchicalSwarm(
        director=director,
        agents=workers,
        autosave=False,
        planning_enabled=False,
        director_feedback_on=False,
        add_collaboration_prompt=False,
        **kwargs,
    )


def test_director_settings_are_forwarded(monkeypatch):
    captured = {}

    def build_director(**kwargs):
        captured.update(kwargs)
        return StubAgent(kwargs["agent_name"], [])

    monkeypatch.setattr(
        "swarms.structs.hierarchical_swarm.Agent",
        build_director,
    )
    worker = StubAgent("Worker", ["done"])

    swarm = HierarchicalSwarm(
        agents=[worker],
        autosave=False,
        planning_enabled=False,
        director_settings={
            "agent_name": "Custom Director",
            "model_name": "custom-model",
            "max_loops": 3,
            "reasoning_effort": "high",
            "output_type": "dict",
        },
    )

    assert swarm.director_name == "Custom Director"
    assert swarm.director_model_name == "custom-model"
    assert captured["max_loops"] == 3
    assert captured["reasoning_effort"] == "high"
    assert captured["output_type"] == "final"
    assert captured["base_model"] is OrderBatch
    assert worker.output_type == "final"
    assert swarm.director.output_type == "final"


def test_custom_director_and_workers_are_forced_to_final_output():
    director = StubAgent("Director", [])
    worker = StubAgent("Worker", ["done"])

    make_recovery_swarm(director, [worker])

    assert director.output_type == "final"
    assert worker.output_type == "final"


def test_step_skips_feedback_on_final_loop(monkeypatch):
    swarm = make_recovery_swarm(
        StubAgent("Director", []),
        [StubAgent("Worker", [])],
        max_loops=2,
    )
    swarm.director_feedback_on = True
    feedback_calls = []
    director_output = {
        "orders": [{"agent_name": "Worker", "task": "Do the work"}],
    }

    monkeypatch.setattr(
        swarm, "run_director", lambda task, img=None: director_output
    )
    monkeypatch.setattr(
        swarm,
        "execute_orders",
        lambda orders: ["done"],
    )
    monkeypatch.setattr(
        swarm,
        "feedback_director",
        lambda outputs: feedback_calls.append(outputs) or "feedback",
    )

    assert swarm.step("task") == "feedback"
    assert swarm.step("task", is_final_loop=True) == ["done"]
    assert feedback_calls == [["done"]]


def test_feedback_skips_a_failed_workers_earlier_output():
    orders = {
        "orders": [
            {"agent_name": "A", "task": "t"},
            {"agent_name": "B", "task": "t"},
        ],
    }
    swarm = make_recovery_swarm(
        StubAgent("Director", [orders, orders, {"orders": []}]),
        [
            StubAgent("A", ["a-loop1", "a-loop2"]),
            StubAgent(
                "B",
                [
                    "b-loop1",
                    RuntimeError("down"),
                    RuntimeError("down"),
                ],
            ),
        ],
        max_loops=3,
        max_reassignment_attempts=0,
    )
    swarm.director_feedback_on = True
    seen = []
    swarm.feedback_director = lambda outputs: seen.append(
        swarm._format_worker_responses(outputs)
    )

    swarm.run("task")

    assert seen == ["A: a-loop1\n\nB: b-loop1", "A: a-loop2"]


def test_step_returns_immediately_when_director_has_no_orders(
    monkeypatch,
):
    swarm = make_recovery_swarm(
        StubAgent("Director", []),
        [StubAgent("Worker", [])],
    )
    monkeypatch.setattr(
        swarm,
        "run_director",
        lambda task, img=None: {
            "plan": "Nothing needed",
            "orders": [],
        },
    )

    def unexpected_execution(*args, **kwargs):
        raise AssertionError("empty plans must not execute workers")

    monkeypatch.setattr(swarm, "execute_orders", unexpected_execution)

    assert swarm.step("task") == []


def test_run_marks_only_the_last_step_as_final(monkeypatch):
    swarm = make_recovery_swarm(
        StubAgent("Director", []),
        [StubAgent("Worker", [])],
        max_loops=2,
    )
    final_flags = []

    def capture_step(*args, is_final_loop=False, **kwargs):
        final_flags.append(is_final_loop)
        return []

    monkeypatch.setattr(swarm, "step", capture_step)

    swarm.run("task")

    assert final_flags == [False, True]


def test_batched_run_forwards_utility_options(monkeypatch):
    swarm = make_recovery_swarm(
        StubAgent("Director", []),
        [StubAgent("Worker", [])],
    )
    captured = {}

    def fake_batched_run(func, tasks, *args, **kwargs):
        captured.update(
            func=func,
            tasks=tasks,
            args=args,
            kwargs=kwargs,
        )
        return ["first", "second"]

    monkeypatch.setattr(
        "swarms.structs.hierarchical_swarm.batched_run",
        fake_batched_run,
    )

    result = swarm.batched_run(
        ["task-1", "task-2"],
        "positional",
        imgs=["one.png", "two.png"],
        max_workers=2,
        return_agent_output_dict=True,
        return_exceptions=True,
    )

    assert result == ["first", "second"]
    assert captured["tasks"] == ["task-1", "task-2"]
    assert captured["args"] == ("positional",)
    assert captured["kwargs"] == {
        "img": None,
        "imgs": ["one.png", "two.png"],
        "max_workers": 2,
        "return_agent_output_dict": True,
        "return_exceptions": True,
    }


def test_failed_worker_is_retried_and_reassigned():
    failed_worker = StubAgent(
        "Failed Worker",
        [RuntimeError("offline"), RuntimeError("offline")],
    )
    healthy_worker = StubAgent("Healthy Worker", ["recovered"])
    director = StubAgent(
        "Director",
        [
            {
                "plan": "Move the failed task to a healthy worker.",
                "orders": [
                    {
                        "agent_name": "Healthy Worker",
                        "task": "complete the task",
                    }
                ],
            }
        ],
    )
    swarm = make_recovery_swarm(
        director,
        [failed_worker, healthy_worker],
        max_agent_retries=1,
        max_reassignment_attempts=1,
        parallel_execution=False,
    )

    outputs = swarm.execute_orders(
        [
            HierarchicalOrder(
                agent_name="Failed Worker",
                task="complete the task",
            )
        ]
    )

    assert failed_worker.calls == 2
    assert healthy_worker.calls == 1
    assert director.calls == 1
    assert outputs[-1] == "recovered"
    assert "[RECOVERY STARTED]" in swarm.conversation.get_str()


def test_one_failed_worker_does_not_stop_other_orders():
    failed_worker = StubAgent(
        "Failed Worker",
        [RuntimeError("offline")],
    )
    healthy_worker = StubAgent("Healthy Worker", ["completed"])
    director = StubAgent("Director", [])
    swarm = make_recovery_swarm(
        director,
        [failed_worker, healthy_worker],
        max_agent_retries=0,
        max_reassignment_attempts=0,
        parallel_execution=True,
    )

    outputs = swarm.execute_orders(
        [
            HierarchicalOrder(
                agent_name="Failed Worker",
                task="first task",
            ),
            HierarchicalOrder(
                agent_name="Healthy Worker",
                task="second task",
            ),
        ]
    )

    assert outputs[0]["status"] == "failed"
    assert outputs[1] == "completed"
    assert healthy_worker.calls == 1


##############################################################################
# max_workers and nested-swarm worker tests
##############################################################################


class StubNestedSwarm:
    """Mimic a nested orchestrator identified by ``name``."""

    def __init__(self, name: str, outputs: list):
        self.name = name
        self.description = f"{name} nested swarm"
        self.outputs = iter(outputs)
        self.calls = 0
        self.output_type = "dict-all-except-first"

    def run(self, task, *args, **kwargs):
        self.calls += 1
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


class StubFlatOrchestrator:
    """Mimic an orchestrator with a strict ``run`` signature."""

    def __init__(self, name: str, outputs: list):
        self.name = name
        self.description = f"{name} orchestrator"
        self.outputs = iter(outputs)
        self.calls = 0
        self.output_type = "dict"

    def run(self, task, img=None):
        self.calls += 1
        return next(self.outputs)


def test_orders_run_at_once_unless_max_workers_caps_them(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    orders = [
        HierarchicalOrder(agent_name=f"W{i}", task="Wait.")
        for i in range(3)
    ]
    for max_workers, failed in ((None, 0), (1, 3)):
        barrier = threading.Barrier(3, timeout=0.5)
        workers = [StubAgent(f"W{i}", []) for i in range(3)]
        for worker in workers:
            worker.run = lambda *args, **kwargs: str(barrier.wait())
        swarm = make_recovery_swarm(
            StubAgent("Director", []),
            workers,
            max_workers=max_workers,
            max_agent_retries=0,
            max_reassignment_attempts=0,
        )
        outputs = swarm.execute_orders(orders)
        assert (
            sum(
                isinstance(output, dict)
                and output.get("status") == "failed"
                for output in outputs
            )
            == failed
        )


def test_max_workers_override_is_used():
    swarm = make_recovery_swarm(
        StubAgent("Director", []),
        [StubAgent("Worker", ["done"])],
        max_workers=2,
    )
    assert swarm.max_workers == 2


def test_max_workers_must_be_positive():
    with pytest.raises(ValueError):
        make_recovery_swarm(
            StubAgent("Director", []),
            [StubAgent("Worker", ["done"])],
            max_workers=0,
        )


def test_nested_swarm_worker_is_called():
    sub_team = StubNestedSwarm("SubTeam", ["sub-team result"])
    director = StubAgent("Director", [])
    swarm = make_recovery_swarm(
        director,
        [sub_team],
        parallel_execution=False,
    )

    output = run_single_agent(
        find_agent_by_name(swarm.agents, "SubTeam"),
        "handle part A",
        **swarm._worker_messages("SubTeam"),
    )

    assert output == "sub-team result"
    assert sub_team.calls == 1


def test_orchestrator_with_strict_run_signature_completes():
    flat = StubFlatOrchestrator("FlatOrchestrator", ["moa result"])
    director = StubAgent("Director", [])
    swarm = make_recovery_swarm(
        director,
        [flat],
        parallel_execution=False,
    )

    output = run_single_agent(
        find_agent_by_name(swarm.agents, "FlatOrchestrator"),
        "handle part B",
    )

    assert output == "moa result"
    assert flat.calls == 1


def test_reassignment_targets_nested_swarm_worker_by_name():
    failed_worker = StubAgent(
        "Failed Worker",
        [RuntimeError("offline"), RuntimeError("offline")],
    )
    healthy_sub_team = StubNestedSwarm(
        "Healthy SubTeam", ["recovered by subteam"]
    )
    director = StubAgent(
        "Director",
        [
            {
                "plan": "Move the failed task to the healthy nested sub-team.",
                "orders": [
                    {
                        "agent_name": "Healthy SubTeam",
                        "task": "complete the task",
                    }
                ],
            }
        ],
    )
    swarm = make_recovery_swarm(
        director,
        [failed_worker, healthy_sub_team],
        max_agent_retries=1,
        max_reassignment_attempts=1,
        parallel_execution=False,
    )

    outputs = swarm.execute_orders(
        [
            HierarchicalOrder(
                agent_name="Failed Worker",
                task="complete the task",
            )
        ]
    )

    assert healthy_sub_team.calls == 1
    assert outputs[-1] == "recovered by subteam"
    assert "[RECOVERY NOTICE]" not in swarm.conversation.get_str()


# ============================================================================
# Context management: how much each agent is re-sent
# ============================================================================


def _scripted_hs_agent(name, seen, director=False):
    """A real Agent with a stubbed LLM call, so short_memory is real."""
    import json as _json

    from swarms import Agent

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
        if director:
            return [
                {
                    "id": "d1",
                    "type": "function",
                    "function": {
                        "name": "handoff",
                        "arguments": _json.dumps(
                            {
                                "plan": "do it",
                                "orders": [
                                    {
                                        "agent_name": "W1",
                                        "task": "do part 1",
                                    }
                                ],
                            }
                        ),
                    },
                }
            ]
        return f"[{name}-out]"

    agent.call_llm = fake_call_llm
    return agent


class TestHierarchicalContextManagement:
    """
    Every agent used to receive ``History: <entire conversation>`` on each
    invocation. That history lands in the agent's own memory, so the next
    invocation re-sent all of it on top - the director's prompt grew about
    sevenfold across two loops.
    """

    def _run_two_loops(self):
        from swarms import HierarchicalSwarm

        seen = []
        swarm = HierarchicalSwarm(
            director=_scripted_hs_agent(
                "Director", seen, director=True
            ),
            agents=[_scripted_hs_agent("W1", seen)],
            max_loops=2,
            director_synthesis=False,
        )
        swarm.run("Build something.")
        return swarm, seen

    def test_the_director_prompt_does_not_balloon(self):
        _, seen = self._run_two_loops()
        director_turns = [
            sum(len(str(m.get("content"))) for m in messages)
            for name, messages in seen
            if name == "Director"
        ]
        assert len(director_turns) >= 2, "the director ran only once"

        first, second = director_turns[0], director_turns[1]
        assert second < first * 5, (
            f"director context grew {second / max(first, 1):.1f}x "
            f"across one loop: {director_turns}"
        )

    def test_a_worker_sees_its_own_output_once_as_assistant(self):
        """The compounding this guards against is the agent re-reading itself.

        Typed turns carry the whole conversation every request, so raw growth
        is linear and no longer the signal. What must not happen is the
        worker's own output coming back a second time, mislabelled as
        something someone else said - that is what compounded across loops.
        """
        _, seen = self._run_two_loops()
        worker_calls = [
            messages for name, messages in seen if name == "W1"
        ]
        if len(worker_calls) < 2:
            return

        second = worker_calls[1]
        # Turns that are the output, not ones quoting it inside a larger
        # blob: the feedback director still interpolates a flattened history
        # (#2033), which is a separate unconverted path.
        own = [
            message
            for message in second
            if str(message.get("content")).strip() == "[W1-out]"
        ]
        assert (
            len(own) == 1
        ), f"the worker saw its own output {len(own)} times: {own}"
        assert (
            own[0]["role"] == "assistant"
        ), f"own output arrived as {own[0]['role']!r}, not 'assistant'"

    def test_a_worker_is_not_sent_the_directors_orders(self):
        _, seen = self._run_two_loops()
        worker_calls = [m for name, m in seen if name == "W1"]

        assert worker_calls, "the worker never ran"
        for messages in worker_calls:
            assert not any(
                str(m["content"]).startswith("Director: ")
                for m in messages
            ), messages

    def test_the_director_gets_the_task_and_each_output_once(self):
        _, seen = self._run_two_loops()
        director_calls = [
            " ".join(str(m.get("content")) for m in messages)
            for name, messages in seen
            if name == "Director"
        ]

        assert len(director_calls) == 2
        assert [
            c.count("Build something.") for c in director_calls
        ] == [
            1,
            1,
        ]
        assert director_calls[1].count("[W1-out]") == 1

    def test_the_director_tool_call_is_stored_readably(self):
        """
        A raw tool-call list renders as a Python repr in the history that
        every later agent then has to read.
        """
        swarm, _ = self._run_two_loops()
        director_messages = [
            str(m["content"])
            for m in swarm.conversation.conversation_history
            if m["role"] == "Director"
        ]
        assert director_messages, "the director recorded nothing"
        assert not any(
            c.startswith("[{'id'") for c in director_messages
        ), "the director's tool call was stored as a Python repr"

    def test_the_conversation_starts_clean(self):
        from swarms import HierarchicalSwarm

        seen = []
        swarm = HierarchicalSwarm(
            director=_scripted_hs_agent(
                "Director", seen, director=True
            ),
            agents=[_scripted_hs_agent("W1", seen)],
            max_loops=1,
        )
        roles = [
            m["role"] for m in swarm.conversation.conversation_history
        ]
        assert (
            "user" not in roles
        ), f"stale messages loaded from disk: {roles}"


def _swarm_with_one_order(print_on):
    """A swarm whose director always issues a single order."""
    seen = []
    return HierarchicalSwarm(
        director=_scripted_hs_agent("Director", seen, director=True),
        agents=[_scripted_hs_agent("W1", seen)],
        max_loops=1,
        print_on=print_on,
    )


def test_the_director_panel_prints_without_verbose(capsys):
    swarm = _swarm_with_one_order(print_on=True)
    assert swarm.verbose is False

    swarm.step("Build something.")

    printed = capsys.readouterr().out
    assert "Director Name: Director" in printed
    assert "W1" in printed


def test_print_on_false_silences_the_director_panel(capsys):
    swarm = _swarm_with_one_order(print_on=False)

    swarm.step("Build something.")

    assert "Director Name" not in capsys.readouterr().out


def test_the_director_panel_carries_the_plan(capsys):
    swarm = _swarm_with_one_order(print_on=True)

    swarm.step("Build something.")

    printed = capsys.readouterr().out
    assert "Plan" in printed
    # the scripted director's plan, from _scripted_hs_agent
    assert "do it" in printed


def test_second_run_does_not_carry_the_first_task():
    """A reused swarm starts each task from an empty conversation and cursor."""
    director = StubAgent(
        "Director",
        [
            OrderBatch(
                orders=[
                    HierarchicalOrder(
                        agent_name="Worker", task="first subtask"
                    )
                ]
            ),
            OrderBatch(
                orders=[
                    HierarchicalOrder(
                        agent_name="Worker", task="second subtask"
                    )
                ]
            ),
        ],
    )
    worker = StubAgent("Worker", ["first answer", "second answer"])
    swarm = make_recovery_swarm(director, [worker], max_loops=1)

    swarm.run("first task")
    swarm.run("second task")

    history = swarm.conversation.get_str()

    assert "first task" not in history, history
    assert "first answer" not in history, history
    assert "second task" in history, history
    assert swarm._delivered.get("Worker", 0) <= len(
        swarm.conversation.conversation_history
    )


def test_second_run_does_not_send_the_director_the_first_task():
    seen = []
    swarm = HierarchicalSwarm(
        director=_scripted_hs_agent("Director", seen, director=True),
        agents=[_scripted_hs_agent("W1", seen)],
        max_loops=1,
        director_synthesis=False,
    )

    swarm.run("first task")
    swarm.run("second task")

    second_run = [m for name, m in seen if name == "Director"][-1]
    sent = " ".join(str(m.get("content")) for m in second_run)
    assert "second task" in sent, sent
    assert "first task" not in sent, sent


@pytest.mark.parametrize(
    "output_type, expected",
    [
        ("final", "loop 2 answer"),
        ("last", "loop 2 answer"),
        ("list-final", ["loop 2 answer"]),
        (
            "dict-final",
            {"role": "Worker", "content": "loop 2 answer"},
        ),
    ],
)
def test_final_output_is_the_last_answer_not_a_loop_marker(
    output_type, expected
):
    order = OrderBatch(
        orders=[HierarchicalOrder(agent_name="Worker", task="Do it")]
    )
    swarm = make_recovery_swarm(
        StubAgent("Director", [RuntimeError("director down"), order]),
        [StubAgent("Worker", ["loop 2 answer"])],
        max_loops=2,
        output_type=output_type,
    )

    assert swarm.run("task") == expected
    assert "--- Loop" not in swarm.conversation.get_str()


def test_a_failed_loop_is_written_to_the_output():
    order = OrderBatch(
        orders=[HierarchicalOrder(agent_name="Worker", task="Do it")]
    )
    director = StubAgent(
        "Director", [order, RuntimeError("director down"), order]
    )
    swarm = make_recovery_swarm(
        director, [StubAgent("Worker", ["a1", "a3"])], max_loops=3
    )

    output = str(swarm.run("task"))

    assert "[LOOP FAILED] Loop 2 of 3" in output
    assert "director down" in output


class RecordingAgent(StubAgent):
    """A StubAgent that keeps what each call was given."""

    def __init__(self, agent_name: str, outputs: list[Any]):
        super().__init__(agent_name, outputs)
        self.received = []
        self.overlapped = False
        self.second_call = threading.Barrier(2, timeout=0.2)

    def run(self, *args, **kwargs):
        self.received.append(kwargs)
        try:
            self.second_call.wait()
            self.overlapped = True
        except threading.BrokenBarrierError:
            pass
        return super().run(*args, **kwargs)


def _orders(*pairs):
    return OrderBatch(
        orders=[
            HierarchicalOrder(agent_name=name, task=task)
            for name, task in pairs
        ]
    )


def test_planning_gives_the_director_the_roster_and_the_plan():
    director = RecordingAgent(
        "Director",
        ["THE PLAN", _orders(("Worker", "go"))],
    )
    swarm = make_recovery_swarm(
        director, [StubAgent("Worker", ["done"])]
    )
    swarm.planning_enabled = True

    swarm.run("task")

    assert len(director.received) >= 2
    plan_task = director.received[0]["task"]
    order_task = director.received[1]["task"]
    assert "Plan First" in plan_task
    assert "| Worker |" in order_task
    assert "THE PLAN" in swarm.conversation.get_str()


def test_concurrent_batched_run_keeps_each_task_to_itself():
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "go"))]),
        [StubAgent("Worker", ["done"])],
    )

    first, second = swarm.batched_run(
        ["TASK-AAA", "TASK-BBB"], max_workers=2
    )

    assert "TASK-BBB" not in str(first)
    assert "TASK-AAA" not in str(second)


def test_one_agent_runs_its_orders_one_at_a_time():
    worker = RecordingAgent("Worker", ["a done", "b done"])
    swarm = make_recovery_swarm(StubAgent("Director", []), [worker])

    outputs = swarm.execute_orders(
        _orders(("Worker", "part a"), ("Worker", "part b")).orders
    )

    assert outputs == ["a done", "b done"]
    assert not worker.overlapped


def test_workers_receive_the_image_and_keyword_arguments():
    worker = RecordingAgent("Worker", ["done"])
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "look"))]),
        [worker],
    )

    swarm.run("task", img="chart.png", correlation_id="abc")

    assert worker.received[0]["img"] == "chart.png"
    assert worker.received[0]["correlation_id"] == "abc"


def test_a_nested_swarm_worker_runs_its_own_agents():
    from swarms import RoundRobinSwarm

    seen = []
    team = RoundRobinSwarm(
        name="Team", agents=[_scripted_hs_agent("Writer", seen)]
    )
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Team", "draft it"))]),
        [team],
        max_agent_retries=0,
        max_reassignment_attempts=0,
    )

    swarm.run("task")

    assert [name for name, _ in seen] == ["Writer"]


def test_unknown_agent_order_is_reassigned_without_retries():
    director = StubAgent("Director", [_orders(("Worker", "job"))])
    worker = StubAgent("Worker", ["done"])
    swarm = make_recovery_swarm(
        director, [worker], max_agent_retries=3
    )

    outputs = swarm.execute_orders(_orders(("Ghost", "job")).orders)

    assert outputs[-1] == "done"
    assert director.calls == 1


def test_task_queue_pending_count_tracks_dependency_readiness():
    """get_pending_count only counts PENDING tasks whose dependencies are done."""
    queue = TaskQueue()
    collect = PlannerTask(
        title="Collect", description="Collect the data"
    )
    analyse = PlannerTask(
        title="Analyse",
        description="Analyse the data",
        depends_on=[collect.id],
    )
    queue.add_tasks([collect, analyse])

    assert queue.get_pending_count() == 1

    claimed = queue.claim("worker-1")

    assert claimed.id == collect.id
    assert queue.get_pending_count() == 0

    assert queue.start(collect.id, claimed.version)
    assert queue.complete(collect.id, "the data", claimed.version + 1)

    assert queue.get_pending_count() == 1
    assert queue.get_completed_count() == 1


def test_task_queue_failed_count_only_counts_exhausted_retries():
    """get_failed_count ignores a failure that still has a retry budget."""
    queue = TaskQueue()
    task = PlannerTask(
        title="Flaky",
        description="Fails on every attempt",
        max_retries=1,
    )
    queue.add_task(task)

    first = queue.claim("worker-1")

    assert queue.start(task.id, first.version)
    assert queue.fail(task.id, "boom", first.version + 1)
    assert queue.get_failed_count() == 0
    assert queue.get_pending_count() == 1

    retry = queue.claim("worker-1")

    assert queue.start(task.id, retry.version)
    assert queue.fail(task.id, "boom again", retry.version + 1)
    assert queue.get_failed_count() == 1
    assert queue.get_pending_count() == 0


def test_task_queue_is_done_when_pending_tasks_can_never_run():
    queue = TaskQueue()
    fetch = PlannerTask(
        title="Fetch", description="Fetch the data", max_retries=0
    )
    report = PlannerTask(
        title="Report",
        description="Write the report",
        depends_on=[fetch.id],
    )
    queue.add_tasks([fetch, report])

    claimed = queue.claim("worker-1")

    assert not queue.is_all_done()
    assert queue.start(fetch.id, claimed.version)
    assert queue.fail(fetch.id, "boom", claimed.version + 1)
    assert queue.claim("worker-1") is None
    assert queue.is_all_done()

    cycle = TaskQueue()
    first = PlannerTask(title="A", description="A")
    second = PlannerTask(
        title="B", description="B", depends_on=[first.id]
    )
    first.depends_on = [second.id]
    cycle.add_tasks([first, second])

    assert cycle.is_all_done()


def test_planner_worker_swarm_run_starts_with_an_empty_task_queue():
    goals = ["Write a haiku", "Fix the login bug"]
    planner = StubAgent(
        "Planner",
        [
            {
                "plan": goal,
                "tasks": [{"title": goal, "description": goal}],
            }
            for goal in goals
        ],
    )
    worker = StubAgent("Worker", ["haiku", "fixed"])
    worker.short_memory_init = lambda: None
    swarm = PlannerWorkerSwarm(agents=[worker])
    swarm._create_planner_agent = lambda name="Planner": planner
    judged = []

    def judge(img=None):
        judged.append(
            [task.title for task in swarm.task_queue.get_all_tasks()]
        )
        return CycleVerdict(
            is_complete=True, overall_quality=9, summary="done"
        )

    swarm._run_judge = judge

    for goal in goals:
        swarm.run(goal)

    assert judged == [[goal] for goal in goals]


def test_a_run_continues_from_a_non_empty_channel(tmp_path):
    from swarms.structs.file_channel import FileChannel

    def seeded(name):
        channel = FileChannel(tmp_path / name)
        channel.post("Analyst", "About 120B USD in 2025.")
        return channel

    order = HierarchicalOrder(agent_name="Worker", task="List them.")
    hierarchical = make_recovery_swarm(
        StubAgent("Director", [OrderBatch(orders=[order])]),
        [StubAgent("Worker", ["done"])],
        max_loops=1,
        channel=seeded("hierarchical.md"),
    )

    worker = StubAgent("Worker", ["done"])
    worker.short_memory_init = lambda: None
    planner_worker = PlannerWorkerSwarm(
        agents=[worker], channel=seeded("planner.md")
    )
    plan = {
        "plan": "p",
        "tasks": [{"title": "t", "description": "d"}],
    }
    planner_worker._create_planner_agent = lambda name="Planner": (
        StubAgent(name, [plan])
    )
    planner_worker._run_judge = lambda img=None: CycleVerdict(
        is_complete=True, overall_quality=9, summary=""
    )

    for swarm in (hierarchical, planner_worker):
        swarm.run("Name the top vendors.")
        history = swarm.conversation.get_str()
        assert "About 120B USD in 2025." in history, history


def test_harness_result_reflects_conversation_state(tmp_path):
    """get_harness_result reports identity plus the live conversation history."""
    harness = PlannerGeneratorEvaluator(
        name="PGE-Under-Test",
        working_directory=str(tmp_path),
    )

    before = harness.get_harness_result()

    assert before["id"] == harness.id
    assert before["name"] == "PGE-Under-Test"
    assert before["shared_state_path"] == harness.shared_state_path
    assert before["conversation"] == []

    harness.conversation.add(role="System", content="step one passed")

    after = harness.get_harness_result()

    assert len(after["conversation"]) == 1
    assert after["conversation"][-1]["role"] == "System"
    assert after["conversation"][-1]["content"] == "step one passed"
    assert after["id"] == before["id"]


@pytest.mark.parametrize(
    "max_retries, verdicts, expected_retries",
    [
        (0, ["FAIL"], 0),
        (2, ["FAIL", "FAIL", "FAIL"], 2),
        (2, ["FAIL", "PASS"], 1),
    ],
)
def test_pge_counts_only_the_retries_that_ran(
    tmp_path, max_retries, verdicts, expected_retries
):
    harness = PlannerGeneratorEvaluator(
        max_retries_per_step=max_retries,
        working_directory=str(tmp_path),
        planner_agent=StubAgent("Planner", ["Step 1: build it"]),
        generator_agent=StubAgent(
            "Generator", ["contract"] + ["output"] * len(verdicts)
        ),
        evaluator_agent=StubAgent(
            "Evaluator",
            ["APPROVED"]
            + [f"Overall Status: {verdict}" for verdict in verdicts],
        ),
    )

    harness.run("Build a thing")

    step_log = harness.last_result.step_logs[0]
    assert len(step_log["evaluations"]) == len(verdicts)
    assert step_log["retries"] == expected_retries
    assert harness.last_result.total_retries == expected_retries


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, ["claude-sonnet-5-6"] * 3),
        (
            {"evaluator_model_name": "gpt-5.4"},
            ["claude-sonnet-5-6", "claude-sonnet-5-6", "gpt-5.4"],
        ),
        ({"model_name": "gpt-5.4"}, ["gpt-5.4"] * 3),
    ],
    ids=["defaults", "one-override", "caller-model"],
)
def test_pge_agents_use_the_default_model_unless_told_otherwise(
    tmp_path, overrides, expected
):
    harness = PlannerGeneratorEvaluator(
        working_directory=str(tmp_path), **overrides
    )

    assert [
        harness.planner_agent.model_name,
        harness.generator_agent.model_name,
        harness.evaluator_agent.model_name,
    ] == expected


def test_director_sends_temperature_and_top_p_only_when_set(
    monkeypatch,
):
    sent = []

    def capture(**params):
        sent.append(params)
        raise RuntimeError("captured")

    monkeypatch.setattr(
        "swarms.utils.litellm_wrapper.completion", capture
    )

    def sampling(**kwargs):
        swarm = HierarchicalSwarm(
            agents=[StubAgent("Worker", [])], autosave=False, **kwargs
        )
        sent.clear()
        with pytest.raises(RuntimeError):
            swarm.director.llm.run(task="plan")
        return [
            {k: p[k] for k in ("temperature", "top_p") if k in p}
            for p in sent
        ]

    assert sampling() == [{}]
    assert sampling(director_temperature=0.2, director_top_p=0.5) == [
        {"temperature": 0.2, "top_p": 0.5}
    ]
    assert sampling(director_settings={"temperature": 0.3}) == [
        {"temperature": 0.3}
    ]


def test_parallel_order_naming_another_agent_runs_after_it():
    class Reader(StubAgent):
        def run(self, task=None, messages=None, **kwargs):
            self.messages = messages
            return super().run()

    writer = Reader("Writer", ["summary"])
    director = StubAgent(
        "Director",
        [
            _orders(
                ("Researcher", "List the facts."),
                (
                    "Writer",
                    "Summarise the facts from the Researcher.",
                ),
            )
        ],
    )
    swarm = make_recovery_swarm(
        director, [StubAgent("Researcher", ["FACT-123"]), writer]
    )

    swarm.run("task")

    assert "FACT-123" in str(writer.messages)


def test_parallel_order_waits_for_the_agents_it_depends_on():
    def waves(**second):
        orders = [
            HierarchicalOrder(agent_name="A", task="List."),
            HierarchicalOrder(agent_name="B", **second),
        ]
        return HierarchicalSwarm._order_waves(orders)

    assert waves(task="Sum up.", depends_on=["A"]) == [[0], [1]]
    # A listed agent with no order is ignored, and the task is not read.
    assert waves(task="For A.", depends_on=["X"]) == [[0, 1]]


def test_director_turn_is_recorded_as_its_orders():
    orders = {"orders": [{"agent_name": "Worker", "task": "go"}]}
    tool_call = [
        {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "OrderBatch",
                "arguments": json.dumps(orders),
            },
            "extra_content": {"thought_signature": "OPAQUE"},
        }
    ]
    swarm = make_recovery_swarm(
        StubAgent("Director", [tool_call]),
        [StubAgent("Worker", ["done"])],
    )

    swarm.run("task")

    director_turn = next(
        message["content"]
        for message in swarm.conversation.conversation_history
        if message["role"] == "Director"
    )
    assert json.loads(director_turn) == orders


@pytest.mark.parametrize("synthesis", [True, False])
def test_director_synthesis_answers_from_the_workers(synthesis):
    seen = []
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "go"))]),
        [StubAgent("Worker", ["worker answer"])],
        output_type="final",
        director_synthesis=synthesis,
    )
    swarm._helpers["synthesis"] = StubAgent("Director", [])
    swarm._helpers["synthesis"].run = lambda **kw: (
        seen.append(kw) or "the answer"
    )

    output = swarm.run("task")

    assert len(seen) == int(synthesis)
    assert (output == "the answer") == synthesis
    assert all(
        "Worker: worker answer" in str(kw["messages"]) for kw in seen
    )


def test_director_synthesis_is_on_by_default():
    swarm = HierarchicalSwarm(
        director=StubAgent("Director", []),
        agents=[StubAgent("Worker", [])],
        autosave=False,
    )

    assert swarm.director_synthesis is True


def test_director_reports_each_loop_and_closes_the_run():
    seen = []
    swarm = make_recovery_swarm(
        StubAgent(
            "Director",
            [
                _orders(("Worker", "go")),
                _orders(("Worker", "again")),
            ],
        ),
        [StubAgent("Worker", ["first", "second"])],
        max_loops=2,
        output_type="final",
        director_synthesis=True,
    )
    swarm._helpers["synthesis"] = StubAgent("Director", [])

    def record(**kw):
        seen.append(kw)
        return f"report {len(seen)}"

    swarm._helpers["synthesis"].run = record

    output = swarm.run("task")

    assert [kw["task"] for kw in seen] == [
        DIRECTOR_LOOP_REPORT_PROMPT,
        DIRECTOR_SYNTHESIS_PROMPT,
    ]
    assert "Worker: first" in str(seen[0]["messages"])
    assert "report 1" in str(seen[1]["messages"])
    assert "Worker: second" in str(seen[1]["messages"])
    assert output == "report 2"


@pytest.mark.parametrize("name", ["Director", "Boss"])
@pytest.mark.parametrize("planning", [True, False])
def test_the_director_is_sent_its_feedback_and_loop_report(
    planning, name
):
    """Each request after the first carries the last loop's review, once."""
    tasks = []
    director = StubAgent(name, [])

    def direct(task, img=None):
        tasks.append(task)
        return _orders(("Worker", f"order {len(tasks)}"))

    director.run = direct
    swarm = make_recovery_swarm(
        director,
        [StubAgent("Worker", ["one", "two", "three"])],
        max_loops=3,
        director_synthesis=True,
    )
    swarm.planning_enabled = planning
    swarm.director_feedback_on = True
    swarm._helpers["feedback"] = StubAgent(
        "Director", ["FEEDBACK-1", "FEEDBACK-2"]
    )
    swarm._helpers["synthesis"] = StubAgent(
        "Director", ["REPORT-1", "REPORT-2", "closing"]
    )

    swarm.run("task")

    requests = tasks[1::2] if planning else tasks
    sent = [
        sorted(re.findall(r"(?:FEEDBACK|REPORT)-\d", request))
        for request in requests
    ]
    assert sent == [
        [],
        ["FEEDBACK-1", "REPORT-1"],
        ["FEEDBACK-2", "REPORT-2"],
    ]


@pytest.mark.parametrize("name", ["Director", "Boss"])
def test_a_failed_director_call_does_not_lose_the_last_loop(name):
    tasks = []
    director = StubAgent(name, [])

    def direct(task, img=None):
        tasks.append(task)
        if len(tasks) == 2:
            raise RuntimeError("provider down")
        return _orders(("Worker", "go"))

    director.run = direct
    swarm = make_recovery_swarm(
        director,
        [StubAgent("Worker", ["DRAFT-1", "two"])],
        max_loops=3,
        director_synthesis=True,
    )
    swarm._helpers["synthesis"] = StubAgent(
        "Director", ["REPORT-1", "REPORT-3"]
    )
    swarm.director_feedback_on = True
    swarm._helpers["feedback"] = StubAgent("Director", ["FEEDBACK-1"])

    swarm.run("task")

    for request in tasks[1:]:
        for text in ("DRAFT-1", "FEEDBACK-1", "REPORT-1"):
            assert request.count(text) == 1


def test_the_misspelled_names_still_import():
    """The old hiearchical paths and prompt name resolve to the new ones."""
    from importlib import import_module

    for new_name in (
        "swarms.structs.hierarchical_swarm",
        "swarms.structs.hybrid_hierarchical_peer_swarm",
    ):
        old_name = new_name.replace("hierarchical", "hiearchical")
        assert import_module(old_name) is import_module(new_name)

    prompts = import_module(
        "swarms.prompts.hierarchical_swarm_prompts"
    )
    assert (
        prompts.HIEARCHICAL_SWARM_SYSTEM_PROMPT
        is prompts.HIERARCHICAL_SWARM_SYSTEM_PROMPT
    )


def test_collaboration_prompt_is_appended_once_and_sent():
    worker = Agent(
        agent_name="Worker",
        system_prompt="You research.",
        model_name="gpt-5.4",
        max_loops=1,
        print_on=False,
    )

    for _ in range(2):
        HierarchicalSwarm(
            director=StubAgent("Director", []),
            agents=[worker],
            add_collaboration_prompt=True,
        )

    prompt = worker.system_prompt
    assert prompt.startswith("You research.")
    assert prompt.count("Collaboration Principles") == 1
    assert prompt.count("collaborative multi-agent system") == 1
    assert worker.llm.system_prompt == prompt.strip()


def test_collaboration_prompt_is_off_by_default():
    worker = StubAgent("Worker", [])

    HierarchicalSwarm(
        director=StubAgent("Director", []), agents=[worker]
    )

    assert worker.system_prompt == "Worker test agent"


def test_director_memory_records_its_earlier_orders_as_dispatched():
    seen = []
    swarm = HierarchicalSwarm(
        director=_scripted_hs_agent("Director", seen, director=True),
        agents=[_scripted_hs_agent("W1", seen)],
        max_loops=2,
        director_synthesis=False,
        print_on=False,
    )

    swarm.run("task")

    assert "no result recorded" not in str(seen)
    assert "Orders dispatched to workers." in str(seen)


def test_two_workers_with_one_name_are_rejected():
    with pytest.raises(ValueError, match="name 'Worker'"):
        make_recovery_swarm(
            StubAgent("Director", []),
            [StubAgent("Worker", []), StubAgent("Worker", [])],
        )


def test_concurrent_batched_run_autosaves_the_task_it_ran(
    monkeypatch, tmp_path
):
    get_workspace_dir.cache_clear()
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    swarm = HierarchicalSwarm(
        director=StubAgent("Director", [_orders(("Worker", "go"))]),
        agents=[StubAgent("Worker", ["WORKER-ANSWER"])],
        autosave=True,
        director_synthesis=False,
        print_on=False,
    )

    swarm.batched_run(["TASK-AAA"], max_workers=1)

    saved_path = os.path.join(
        swarm.swarm_workspace_dir, "conversation_history.json"
    )
    with open(saved_path) as saved:
        assert "WORKER-ANSWER" in saved.read()


def test_the_judge_is_told_a_worker_failed():
    judge = RecordingAgent("JudgeAgent", ["report"])
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "go"))]),
        [StubAgent("Worker", [RuntimeError("boom")])],
        max_agent_retries=0,
        max_reassignment_attempts=0,
        agent_as_judge=True,
    )
    swarm._helpers["judge"] = judge

    swarm.run("task")

    assert "[RECOVERY INCOMPLETE]" in str(judge.received[0])


def test_planning_call_is_sent_without_the_order_tool():
    swarm = HierarchicalSwarm(
        agents=[StubAgent("Worker", ["done"])],
        planning_enabled=True,
        director_synthesis=False,
        print_on=False,
    )
    replies = iter(["THE PLAN", _orders(("Worker", "go"))])
    tools_sent = []

    def fake_run(*args, **kwargs):
        tools_sent.append(swarm.director.llm.tools_list_dictionary)
        return next(replies)

    swarm.director.run = fake_run

    swarm.run("task")

    assert tools_sent[0] is None
    assert tools_sent[1] is not None


def test_a_failed_director_report_keeps_the_workers_results():
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "go"))]),
        [StubAgent("Worker", ["WORKER-ANSWER"])],
        director_synthesis=True,
    )
    swarm._helpers["synthesis"] = StubAgent(
        "Director", [RuntimeError("report failed")]
    )

    assert "WORKER-ANSWER" in str(swarm.run("task"))


def test_a_worker_is_told_to_do_only_its_order():
    worker = StubAgent("Worker", [])
    seen = []
    worker.run = lambda task, **kwargs: seen.append(task) or "done"
    swarm = make_recovery_swarm(
        StubAgent("Director", [_orders(("Worker", "go"))]),
        [worker],
    )

    swarm.run("task")

    assert seen == ["go" + WORKER_ORDER_PROMPT]


def test_director_feedback_and_judge_use_the_default_model():
    swarm = HierarchicalSwarm(agents=[StubAgent("Worker", ["ok"])])

    assert (
        swarm.director_model_name
        == swarm.feedback_director_model_name
        == swarm.judge_agent_model_name
        == DEFAULT_MODEL_NAME
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
