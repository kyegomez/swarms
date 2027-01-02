import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from swarms import Agent
from swarms.schemas.agent_errors import AgentLLMError
from swarms.structs.concurrent_workflow import ConcurrentWorkflow
from swarms.utils.workspace_utils import get_workspace_dir


def test_concurrent_workflow_basic_execution():
    """Test basic ConcurrentWorkflow execution with multiple agents"""
    # Create specialized agents for different perspectives
    research_agent = Agent(
        agent_name="Research-Analyst",
        agent_description="Agent specializing in research and data collection",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    strategy_agent = Agent(
        agent_name="Strategy-Consultant",
        agent_description="Agent specializing in strategic planning and analysis",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    risk_agent = Agent(
        agent_name="Risk-Assessment-Specialist",
        agent_description="Agent specializing in risk analysis and mitigation",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    # Create workflow with multiple agents
    workflow = ConcurrentWorkflow(
        name="Multi-Perspective-Analysis-Workflow",
        description="Concurrent analysis from research, strategy, and risk perspectives",
        agents=[research_agent, strategy_agent, risk_agent],
        max_loops=1,
    )

    # Run workflow
    result = workflow.run(
        "Analyze the potential impact of quantum computing on cybersecurity"
    )

    # Verify results - ConcurrentWorkflow with default output_type returns conversation history
    assert result is not None
    assert isinstance(result, list)
    # With default output_type="dict-all-except-first", we get conversation_history[2:]
    # So we should have at least some results, but exact count depends on successful agent runs
    assert len(result) >= 1  # At least one agent should succeed
    for r in result:
        assert isinstance(r, dict)
        assert "role" in r  # Agent name is stored in 'role' field
        assert (
            "content" in r
        )  # Agent output is stored in 'content' field


def test_concurrent_workflow_with_dashboard():
    """Test ConcurrentWorkflow with dashboard visualization"""
    # Create agents with different expertise
    market_agent = Agent(
        agent_name="Market-Analyst",
        agent_description="Agent for market analysis and trends",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    financial_agent = Agent(
        agent_name="Financial-Expert",
        agent_description="Agent for financial analysis and forecasting",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    technology_agent = Agent(
        agent_name="Technology-Specialist",
        agent_description="Agent for technology assessment and innovation",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    workflow = ConcurrentWorkflow(
        name="Dashboard-Analysis-Workflow",
        description="Concurrent analysis with real-time dashboard monitoring",
        agents=[market_agent, financial_agent, technology_agent],
        max_loops=1,
        show_dashboard=True,
    )

    result = workflow.run(
        "Evaluate investment opportunities in renewable energy sector"
    )

    assert result is not None
    assert isinstance(result, list)
    # With default output_type="dict-all-except-first", we get conversation_history[2:]
    assert len(result) >= 1  # At least one agent should succeed
    for r in result:
        assert isinstance(r, dict)
        assert "role" in r  # Agent name is stored in 'role' field
        assert (
            "content" in r
        )  # Agent output is stored in 'content' field


def test_concurrent_workflow_batched_execution():
    """Test batched execution of multiple tasks"""
    # Create agents for comprehensive analysis
    agents = [
        Agent(
            agent_name=f"Analysis-Agent-{i+1}",
            agent_description=f"Agent {i+1} for comprehensive business analysis",
            model_name="gpt-5.4",
            verbose=False,
            print_on=False,
            max_loops=1,
        )
        for i in range(4)
    ]

    workflow = ConcurrentWorkflow(
        name="Batched-Analysis-Workflow",
        description="Workflow for processing multiple analysis tasks",
        agents=agents,
        max_loops=1,
    )

    # Test batched execution
    tasks = [
        "Analyze market trends in AI adoption",
        "Evaluate competitive landscape in cloud computing",
        "Assess regulatory impacts on fintech",
        "Review supply chain vulnerabilities in manufacturing",
    ]

    results = workflow.batch_run(tasks)

    assert results is not None
    assert isinstance(results, list)
    assert len(results) == 4
    # Each result should be a list of agent outputs
    for result in results:
        assert result is not None
        assert isinstance(result, list)


def test_concurrent_workflow_error_handling():
    """Test ConcurrentWorkflow error handling and validation"""
    # Test with empty agents list
    try:
        ConcurrentWorkflow(agents=[])
        assert (
            False
        ), "Should have raised ValueError for empty agents list"
    except ValueError as e:
        assert "No agents provided" in str(e)

    # Test with None agents
    try:
        ConcurrentWorkflow(agents=None)
        assert False, "Should have raised ValueError for None agents"
    except ValueError as e:
        assert "No agents provided" in str(e)
        assert str(e) != ""  # Verify we got an error message


def test_concurrent_workflow_max_loops_configuration():
    """Test ConcurrentWorkflow max_loops configuration"""
    agent1 = Agent(
        agent_name="Loop-Test-Agent-1",
        agent_description="First agent for loop testing",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=2,
    )

    agent2 = Agent(
        agent_name="Loop-Test-Agent-2",
        agent_description="Second agent for loop testing",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=3,
    )

    workflow = ConcurrentWorkflow(
        name="Loop-Configuration-Test",
        description="Testing max_loops configuration",
        agents=[agent1, agent2],
        max_loops=1,  # This should override agent's max_loops
    )

    result = workflow.run("Test workflow loop configuration")

    assert result is not None
    assert isinstance(result, list)
    # With default output_type="dict-all-except-first", we get conversation_history[2:]
    assert len(result) >= 1  # At least one agent should succeed
    for r in result:
        assert isinstance(r, dict)
        assert "role" in r  # Agent name is stored in 'role' field
        assert (
            "content" in r
        )  # Agent output is stored in 'content' field


def test_concurrent_workflow_different_output_types():
    """Test ConcurrentWorkflow with different output types"""
    # Create agents with diverse perspectives
    technical_agent = Agent(
        agent_name="Technical-Analyst",
        agent_description="Agent for technical analysis",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    business_agent = Agent(
        agent_name="Business-Strategist",
        agent_description="Agent for business strategy",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    legal_agent = Agent(
        agent_name="Legal-Expert",
        agent_description="Agent for legal compliance analysis",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    # Test different output types
    for output_type in ["dict", "dict-all-except-first"]:
        workflow = ConcurrentWorkflow(
            name=f"Output-Type-Test-{output_type}",
            description=f"Testing output type: {output_type}",
            agents=[technical_agent, business_agent, legal_agent],
            max_loops=1,
            output_type=output_type,
        )

        result = workflow.run("Evaluate AI implementation strategy")
        assert result is not None
        # The result structure depends on output_type, just ensure it's not None


def test_concurrent_workflow_real_world_scenario():
    """Test ConcurrentWorkflow in a realistic business scenario"""
    # Create agents representing different departments
    marketing_agent = Agent(
        agent_name="Marketing-Director",
        agent_description="Senior marketing director with 15 years experience",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    product_agent = Agent(
        agent_name="Product-Manager",
        agent_description="Product manager specializing in AI/ML products",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    engineering_agent = Agent(
        agent_name="Lead-Engineer",
        agent_description="Senior software engineer and technical architect",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    sales_agent = Agent(
        agent_name="Sales-Executive",
        agent_description="Enterprise sales executive with tech background",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    workflow = ConcurrentWorkflow(
        name="Product-Launch-Review-Workflow",
        description="Cross-functional team reviewing new AI product launch strategy",
        agents=[
            marketing_agent,
            product_agent,
            engineering_agent,
            sales_agent,
        ],
        max_loops=1,
    )

    # Test with a realistic business scenario
    result = workflow.run(
        "Review and provide recommendations for our new AI-powered analytics platform launch. "
        "Consider market positioning, technical feasibility, competitive landscape, and sales strategy."
    )

    assert result is not None
    assert isinstance(result, list)
    # With default output_type="dict-all-except-first", we get conversation_history[2:]
    assert len(result) >= 1  # At least one agent should succeed
    for r in result:
        assert isinstance(r, dict)
        assert "role" in r  # Agent name is stored in 'role' field
        assert (
            "content" in r
        )  # Agent output is stored in 'content' field


def test_concurrent_workflow_team_collaboration():
    """Test ConcurrentWorkflow with team collaboration features"""
    # Create agents that would naturally collaborate
    data_scientist = Agent(
        agent_name="Data-Scientist",
        agent_description="ML engineer and data scientist",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    ux_designer = Agent(
        agent_name="UX-Designer",
        agent_description="User experience designer and researcher",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    product_owner = Agent(
        agent_name="Product-Owner",
        agent_description="Product owner with business and technical background",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    qa_engineer = Agent(
        agent_name="QA-Engineer",
        agent_description="Quality assurance engineer and testing specialist",
        model_name="gpt-5.4",
        verbose=False,
        print_on=False,
        max_loops=1,
    )

    workflow = ConcurrentWorkflow(
        name="Cross-Functional-Development-Workflow",
        description="Cross-functional team collaborating on feature development",
        agents=[
            data_scientist,
            ux_designer,
            product_owner,
            qa_engineer,
        ],
        max_loops=1,
    )

    result = workflow.run(
        "Design and plan a new recommendation system for our e-commerce platform. "
        "Each team member should provide their perspective on implementation, user experience, "
        "business value, and quality assurance considerations."
    )

    assert result is not None
    assert isinstance(result, list)
    # With default output_type="dict-all-except-first", we get conversation_history[2:]
    assert len(result) >= 1  # At least one agent should succeed
    for r in result:
        assert isinstance(r, dict)
        assert "role" in r  # Agent name is stored in 'role' field
        assert (
            "content" in r
        )  # Agent output is stored in 'content' field


def test_concurrent_workflow_autosave_creates_workspace_dir(
    monkeypatch, tmp_path
):
    """Test that ConcurrentWorkflow with autosave=True creates a workspace directory."""
    get_workspace_dir.cache_clear()
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))

    agent1 = Agent(
        agent_name="Autosave-Concurrent-1",
        agent_description="Agent for autosave test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )
    agent2 = Agent(
        agent_name="Autosave-Concurrent-2",
        agent_description="Agent for autosave test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    workflow = ConcurrentWorkflow(
        name="Autosave-Concurrent-Workflow",
        agents=[agent1, agent2],
        max_loops=1,
        autosave=True,
        verbose=False,
    )

    assert workflow.autosave is True
    assert workflow.swarm_workspace_dir is not None
    assert os.path.isdir(workflow.swarm_workspace_dir)
    assert "ConcurrentWorkflow" in workflow.swarm_workspace_dir
    assert (
        "Autosave-Concurrent-Workflow" in workflow.swarm_workspace_dir
    )

    get_workspace_dir.cache_clear()


def test_concurrent_workflow_autosave_saves_conversation_after_run(
    monkeypatch, tmp_path
):
    """Test that ConcurrentWorkflow saves conversation_history.json after run when autosave=True."""
    get_workspace_dir.cache_clear()
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))

    agent1 = Agent(
        agent_name="Autosave-Run-Concurrent-1",
        agent_description="Agent for autosave run test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )
    agent2 = Agent(
        agent_name="Autosave-Run-Concurrent-2",
        agent_description="Agent for autosave run test",
        model_name="gpt-5.4",
        max_loops=1,
        verbose=False,
        print_on=False,
    )

    workflow = ConcurrentWorkflow(
        name="Autosave-Run-Concurrent-Workflow",
        agents=[agent1, agent2],
        max_loops=1,
        autosave=True,
        verbose=False,
    )

    result = workflow.run("Say hello in one short sentence.")
    assert result is not None

    conversation_path = os.path.join(
        workflow.swarm_workspace_dir, "conversation_history.json"
    )
    assert os.path.isfile(
        conversation_path
    ), f"Expected conversation_history.json at {conversation_path}"

    get_workspace_dir.cache_clear()


class _EchoAgent:
    """Minimal stand-in for Agent: names itself and echoes the task it was given."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    def run(self, task: str, img=None, imgs=None, **kwargs) -> str:
        return f"{self.agent_name} answered: {task}"


def test_concurrent_workflow_batch_run_scopes_each_task():
    """batch_run must not carry an earlier task's messages into a later result (#2041)."""
    workflow = ConcurrentWorkflow(
        name="Batch-Scope-Workflow",
        agents=[_EchoAgent("Alpha"), _EchoAgent("Beta")],
        output_type="dict",
    )

    results = workflow.batch_run(
        ["summarise the first filing", "summarise the second filing"]
    )

    assert len(results) == 2
    for result, task in zip(
        results,
        ["summarise the first filing", "summarise the second filing"],
    ):
        assert len(result) == 3
        assert result[0] == {"role": "User", "content": task}
        assert {m["role"] for m in result[1:]} == {"Alpha", "Beta"}

    assert all(
        "first filing" not in message["content"]
        for message in results[1]
    )


def test_concurrent_workflow_batch_run_leaves_the_instance_conversation_alone():
    """The per-task scopes are temporary: batch_run restores the workflow's own conversation (#2041)."""
    workflow = ConcurrentWorkflow(
        name="Batch-Restore-Workflow",
        agents=[_EchoAgent("Alpha"), _EchoAgent("Beta")],
        output_type="dict",
    )
    conversation = workflow.conversation

    workflow.batch_run(["one", "two"])

    assert workflow.conversation is conversation
    assert conversation.conversation_history == []


class _DraftingAgent(_EchoAgent):
    def __init__(self, agent_name: str):
        super().__init__(agent_name)
        self.short_memory = SimpleNamespace(
            get_final_message_content=lambda: "DRAFT 2"
        )

    def run(self, task: str, img=None, imgs=None, **kwargs) -> str:
        return f"{task}\nDRAFT 1\nDRAFT 2"


def test_concurrent_workflow_records_each_agents_answer_not_its_transcript():
    workflow = ConcurrentWorkflow(
        name="Answer-Workflow",
        agents=[_DraftingAgent("Alpha"), _EchoAgent("Beta")],
        output_type="dict",
    )

    result = workflow.run("summarise the filing")

    assert [m["content"] for m in result] == [
        "summarise the filing",
        "DRAFT 2",
        "Beta answered: summarise the filing",
    ]


def test_concurrent_workflow_run_twice_returns_only_each_task():
    workflow = ConcurrentWorkflow(
        name="Rerun-Workflow",
        agents=[_EchoAgent("Alpha"), _EchoAgent("Beta")],
        output_type="dict",
    )

    first = workflow.run("first filing")
    second = workflow.run("second filing")

    assert [m["content"] for m in first] == [
        "first filing",
        "Alpha answered: first filing",
        "Beta answered: first filing",
    ]
    assert [m["content"] for m in second] == [
        "second filing",
        "Alpha answered: second filing",
        "Beta answered: second filing",
    ]


def test_concurrent_workflow_does_not_resend_earlier_runs(
    monkeypatch, tmp_path
):
    """A reused workflow must not send an earlier task to the model (#3269)."""
    from swarms.utils.litellm_wrapper import LiteLLM

    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    requests = []

    def fake_run(self, task=None, messages=None, *args, **kwargs):
        requests.append(
            " ".join(str(m.get("content")) for m in messages or [])
            + str(task or "")
        )
        return "an answer"

    async def fake_arun(self, *args, **kwargs):
        return fake_run(self, *args, **kwargs)

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    monkeypatch.setattr(LiteLLM, "arun", fake_arun)
    agents = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("Alpha", "Beta")
    ]
    workflow = ConcurrentWorkflow(agents=agents)

    workflow.run("FIRSTTASK")
    requests.clear()
    workflow.batch_run(["SECONDTASK", "THIRDTASK"])

    assert len(requests) == 4
    assert not any("FIRSTTASK" in r for r in requests)
    assert not any(
        "SECONDTASK" in r for r in requests if "THIRDTASK" in r
    )


class _SlowEchoAgent(_EchoAgent):
    """Echoes like _EchoAgent, but only after a fixed delay."""

    def __init__(self, agent_name: str, delay: float):
        super().__init__(agent_name)
        self.delay = delay

    def run(self, task: str, img=None, imgs=None, **kwargs) -> str:
        time.sleep(self.delay)
        return super().run(task, img=img, imgs=imgs, **kwargs)


def test_concurrent_workflow_returns_results_in_agent_order():
    """Declared slowest first, so completion order is the reverse of agent order (#2317)."""
    workflow = ConcurrentWorkflow(
        name="Agent-Order-Workflow",
        agents=[
            _SlowEchoAgent("Alpha", 0.30),
            _SlowEchoAgent("Beta", 0.15),
            _SlowEchoAgent("Gamma", 0.01),
        ],
        output_type="dict",
    )

    result = workflow.run("rank these")

    assert [message["role"] for message in result] == [
        "User",
        "Alpha",
        "Beta",
        "Gamma",
    ]


def _channel_agents(names):
    """Agents whose run() answers at once, for channel tests."""
    agents = []
    for name in names:
        agent = Agent(
            agent_name=name,
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
            verbose=False,
            persistent_memory=False,
        )

        def _make(agent_obj, agent_name):
            def _run(task=None, **kwargs):
                answer = f"{agent_name}-answer"
                agent_obj.short_memory.add(
                    role=agent_name, content=answer
                )
                return answer

            return _run

        agent.run = _make(agent, name)
        agents.append(agent)
    return agents


def test_comms_channel_records_answers_in_agent_order(tmp_path):
    from swarms.structs.file_channel import FileChannel

    channel = FileChannel(tmp_path / "run.md")
    workflow = ConcurrentWorkflow(
        agents=_channel_agents(["B", "A"]),
        autosave=False,
        show_dashboard=False,
        channel=channel,
    )

    workflow.run("Go.")

    assert [
        (m["agent_name"], m["content"]) for m in channel.messages()
    ] == [
        ("User", "Go."),
        ("B", "B-answer"),
        ("A", "A-answer"),
    ]


class _LoopModel:
    """Model stub that records the thread of each call and how many overlap."""

    def __init__(self, calls: dict, fail: bool = False):
        self.calls = calls
        self.fail = fail

    def run(self, task=None, *args, **kwargs) -> str:
        self.calls["threads"].append(threading.get_ident())
        return "done"

    async def arun(self, task=None, *args, **kwargs) -> str:
        self.calls["threads"].append(threading.get_ident())
        self.calls["running"] += 1
        self.calls["peak"] = max(
            self.calls["peak"], self.calls["running"]
        )
        await asyncio.sleep(0.01)
        self.calls["running"] -= 1
        if self.fail:
            raise RuntimeError("boom")
        return "done"


@pytest.mark.parametrize(
    "max_workers, on_error, peak",
    [(None, "store", 4), (2, "store", 2), (None, "raise", 4)],
)
def test_concurrent_workflow_awaits_agents_on_the_callers_thread(
    max_workers, on_error, peak
):
    calls = {"threads": [], "running": 0, "peak": 0}
    workflow = ConcurrentWorkflow(
        agents=[
            Agent(
                agent_name=f"agent-{i}",
                llm=_LoopModel(calls, fail=i == 1),
                max_loops=1,
                print_on=False,
            )
            for i in range(4)
        ],
        max_workers=max_workers,
        on_error=on_error,
        output_type="dict",
    )

    if on_error == "raise":
        with pytest.raises(AgentLLMError):
            workflow.run("task")
    else:
        result = workflow.run("task")
        assert [message["role"] for message in result] == [
            "User",
            "agent-0",
            "agent-1 (failed)",
            "agent-2",
            "agent-3",
        ]

    assert set(calls["threads"]) == {threading.get_ident()}
    assert calls["peak"] == peak


def test_concurrent_workflow_reuses_its_event_loop_between_runs():
    """Provider connections belong to a loop: runs in a row share one, runs at once do not."""
    loops = []

    def run(barrier):
        class LoopRecorder(_LoopModel):
            async def arun(self, *args, **kwargs) -> str:
                loops.append(asyncio.get_running_loop())
                barrier.wait(timeout=5)
                return "done"

        agent = Agent(
            agent_name="a", llm=LoopRecorder({}), print_on=False
        )
        ConcurrentWorkflow(agents=[agent]).run("task")

    run(threading.Barrier(1))
    run(threading.Barrier(1))
    assert loops[0] is loops[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [threading.Barrier(2)] * 2))
    assert loops[2] is not loops[3]


class _RecordingAgent(_EchoAgent):
    """Echo agent that raises when named Fail and records every other run."""

    def __init__(self, agent_name: str, ran: list):
        super().__init__(agent_name)
        self.ran = ran

    def run(self, task: str, img=None, imgs=None, **kwargs) -> str:
        if self.agent_name == "Fail":
            raise RuntimeError("boom")
        self.ran.append(self.agent_name)
        time.sleep(0.2)
        return super().run(task, img=img, imgs=imgs, **kwargs)


class _BlockingLLMAgent(Agent):
    """Agent whose model call fails at once when named Fail and takes five seconds otherwise."""

    async def acall_llm(self, *args, **kwargs) -> str:
        if self.agent_name == "Fail":
            raise RuntimeError("boom")
        await asyncio.sleep(5)
        return "too late"


def test_concurrent_workflow_on_error_raise_cancels_agents_on_the_event_loop():
    """A failure under on_error raise reaches the caller without waiting for a slow agent."""
    agents = [
        _BlockingLLMAgent(
            agent_name=name,
            model_name="gpt-5.4-mini",
            max_loops=1,
            print_on=False,
        )
        for name in ("Slow", "Fail")
    ]
    workflow = ConcurrentWorkflow(agents=agents, on_error="raise")
    assert workflow._runs_on_event_loop()

    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="boom"):
        workflow.run("go")

    assert time.perf_counter() - started < 2


def test_concurrent_workflow_on_error_raise_drops_queued_agents_on_threads():
    """A failure under on_error raise never starts an agent still waiting for a thread."""
    ran = []
    agents = [
        _RecordingAgent(name, ran)
        for name in ("Fail", "Next", "Queued")
    ]
    workflow = ConcurrentWorkflow(
        agents=agents, on_error="raise", max_workers=1
    )

    with pytest.raises(RuntimeError, match="boom"):
        workflow.run("go")

    assert "Queued" not in ran


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
