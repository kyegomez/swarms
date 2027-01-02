import json
from collections import Counter
from fractions import Fraction
from operator import attrgetter
from types import MappingProxyType
from unittest.mock import patch

import pytest
from typing import get_args

from swarms.structs.swarm_router import (
    SwarmRouter,
    SwarmRouterConfig,
    SwarmRouterRunError,
    SwarmRouterConfigError,
    SwarmType,
)
from swarms.structs.agent import Agent
from swarms.utils.litellm_wrapper import add_usage


def create_sample_agents():
    """Create sample agents for testing."""
    return [
        Agent(
            agent_name="ResearchAgent",
            agent_description="Specializes in researching topics",
            system_prompt="You are a research specialist.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=False,
            print_on=False,
        ),
        Agent(
            agent_name="CodeAgent",
            agent_description="Expert in coding",
            system_prompt="You are a coding expert.",
            model_name="gpt-5.4",
            max_loops=1,
            verbose=False,
            print_on=False,
        ),
    ]


# ============================================================================
# Initialization Tests
# ============================================================================


def test_initialization_with_heavy_swarm_config():
    """Test SwarmRouter with HeavySwarm specific configuration."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="HeavySwarm",
        heavy_swarm_max_loops=2,
        heavy_swarm_question_agent_model_name="gpt-5.4",
        heavy_swarm_worker_model_name="gpt-5.4",
        heavy_swarm_swarm_show_output=False,
        heavy_swarm_variant="heavy",
    )

    assert router.swarm_type == "HeavySwarm"
    assert router.heavy_swarm_max_loops == 2
    assert router.heavy_swarm_question_agent_model_name == "gpt-5.4"
    assert router.heavy_swarm_worker_model_name == "gpt-5.4"
    assert router.heavy_swarm_swarm_show_output is False
    assert router.heavy_swarm_variant == "heavy"


def test_initialization_with_agent_rearrange_config():
    """Test SwarmRouter with AgentRearrange specific configuration."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="AgentRearrange",
        rearrange_flow="ResearchAgent -> CodeAgent",
    )

    assert router.swarm_type == "AgentRearrange"
    assert router.rearrange_flow == "ResearchAgent -> CodeAgent"


def test_round_robin_returns_the_router_output_type():
    """RoundRobin formats its result with the router's output_type."""
    router = SwarmRouter(
        agents=create_sample_agents(),
        swarm_type="RoundRobin",
        output_type="list",
    )

    with patch.object(Agent, "run", return_value="2"):
        result = router.run("What is 1+1?")

    assert router.swarm.output_type == "list"
    assert [message["role"] for message in result] == [
        "User",
        "ResearchAgent",
        "CodeAgent",
    ]


# ============================================================================
# Configuration Tests
# ============================================================================


def test_initialization_with_worker_tools():
    """Test SwarmRouter with worker tools."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        worker_tools=[],  # Empty list for now
    )

    assert router.worker_tools == []


# ============================================================================
# Configuration Class Tests
# ============================================================================


def test_swarm_router_config_creation():
    """Test SwarmRouterConfig creation."""
    config = SwarmRouterConfig(
        name="test-config",
        description="Test configuration",
        swarm_type="SequentialWorkflow",
        rearrange_flow=None,
        multi_agent_collab_prompt=True,
        task="Test task",
    )

    assert config.name == "test-config"
    assert config.description == "Test configuration"
    assert config.swarm_type == "SequentialWorkflow"
    assert config.task == "Test task"


def test_router_with_config():
    """Test SwarmRouter initialization matches config structure."""
    sample_agents = create_sample_agents()
    config = SwarmRouterConfig(
        name="config-router",
        description="Router from config",
        swarm_type="SequentialWorkflow",
        rearrange_flow=None,
        multi_agent_collab_prompt=False,
        task="Test task",
    )

    # SwarmRouter doesn't accept config directly, but we can verify config is valid
    assert config.name == "config-router"
    assert config.description == "Router from config"
    assert config.swarm_type == "SequentialWorkflow"

    # Create router with matching parameters
    router = SwarmRouter(
        name=config.name,
        description=config.description,
        agents=sample_agents,
        swarm_type=config.swarm_type,
    )

    assert router.name == config.name
    assert router.description == config.description
    assert router.swarm_type == config.swarm_type


# ============================================================================
# Basic Execution Tests
# ============================================================================


def test_run_with_sequential_workflow():
    """Test running SwarmRouter with SequentialWorkflow."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="SequentialWorkflow",
        verbose=False,
    )

    result = router.run("What is 2+2?")
    assert result is not None


def test_run_with_no_agents():
    """Test running SwarmRouter with no agents."""
    router = SwarmRouter()

    with pytest.raises(RuntimeError):
        router.run("Test task")


def test_run_with_empty_task():
    """Test running SwarmRouter with empty task."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(agents=sample_agents, verbose=False)

    with pytest.raises(ValueError):
        router.run("")


def test_run_with_none_task():
    """Test running SwarmRouter with None task."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(agents=sample_agents, verbose=False)

    with pytest.raises(ValueError):
        router.run(None)


# ============================================================================
# Batch Processing Tests
# ============================================================================


def test_batch_run_with_tasks():
    """Test batch processing with multiple tasks."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        verbose=False,
    )

    tasks = ["What is 1+1?", "What is 2+2?"]
    results = router.batch_run(tasks)

    assert len(results) == 2
    assert all(result is not None for result in results)


def test_batch_run_with_empty_tasks():
    """Test batch processing with empty task list."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(agents=sample_agents)

    results = router.batch_run([])
    assert results == []


def test_batch_run_with_no_agents():
    """Test batch processing with no agents."""
    router = SwarmRouter()

    with pytest.raises(RuntimeError):
        router.batch_run(["Test task"])


# ============================================================================
# Call Method Tests
# ============================================================================


def test_call_method():
    """Test __call__ method."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        verbose=False,
    )

    result = router("What is the capital of France?")
    assert result is not None


def test_call_with_image():
    """Test __call__ method with image."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        verbose=False,
    )

    # Test with None image (no actual image processing)
    result = router("Describe this image", img=None)
    assert result is not None


# ============================================================================
# Output Type Tests
# ============================================================================


def test_different_output_types():
    """Test router with different output types."""
    sample_agents = create_sample_agents()

    for output_type in ["dict", "json", "string", "list"]:
        router = SwarmRouter(
            agents=sample_agents,
            output_type=output_type,
            verbose=False,
        )

        result = router.run("Simple test task")
        assert result is not None


# ============================================================================
# Error Handling Tests
# ============================================================================


def test_swarm_router_run_error():
    """Test SwarmRouterRunError exception."""
    error = SwarmRouterRunError("Test error message")
    assert str(error) == "Test error message"


def test_swarm_router_config_error():
    """Test SwarmRouterConfigError exception."""
    error = SwarmRouterConfigError("Config error message")
    assert str(error) == "Config error message"


# ============================================================================
# Integration Tests
# ============================================================================


def test_complete_workflow():
    """Test complete workflow from initialization to execution."""
    # Create agents
    agents = create_sample_agents()

    # Create router with configuration
    router = SwarmRouter(
        name="integration-test-router",
        description="Router for integration testing",
        agents=agents,
        swarm_type="SequentialWorkflow",
        max_loops=1,
        verbose=False,
        output_type="string",
    )

    # Execute single task
    result = router.run("Calculate the sum of 5 and 7")
    assert result is not None

    # Execute batch tasks
    tasks = [
        "What is 10 + 15?",
        "What is 20 - 8?",
        "What is 6 * 7?",
    ]
    batch_results = router.batch_run(tasks)

    assert len(batch_results) == 3
    assert all(result is not None for result in batch_results)


def test_router_reconfiguration():
    """Test reconfiguring router after initialization."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(agents=sample_agents)

    # Change configuration
    router.max_loops = 3
    router.output_type = "json"
    router.verbose = False

    assert router.max_loops == 3
    assert router.output_type == "json"
    assert router.verbose is False

    # Test execution with new configuration
    result = router.run("Test reconfiguration")
    assert result is not None


# ============================================================================
# Swarm Type Coverage — one .run() per supported swarm_type
# ============================================================================
#
# These tests exercise the SwarmRouter dispatch end-to-end for every type the
# router claims to support. Each test uses minimal config and a trivial task
# to keep LLM cost down; we only assert that .run() returns something, since
# correctness of each underlying swarm is its own test file's responsibility.


def test_run_with_agent_rearrange():
    """SwarmRouter dispatches to AgentRearrange."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="AgentRearrange",
        rearrange_flow="ResearchAgent -> CodeAgent",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_mixture_of_agents():
    """SwarmRouter dispatches to MixtureOfAgents."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="MixtureOfAgents",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_mixture_of_agents_keeps_the_aggregator_out_of_the_workers():
    """The last agent only aggregates; it does not also answer as a worker."""
    router = SwarmRouter(
        agents=create_sample_agents(),
        swarm_type="MixtureOfAgents",
        max_loops=1,
    )
    calls = Counter()

    def fake_run(agent, task=None, *args, **kwargs):
        calls[agent.agent_name] += 1
        return f"{agent.agent_name} answer"

    with patch.object(
        Agent, "run", autospec=True, side_effect=fake_run
    ):
        router.run("What is 1+1?")

    assert calls == {"ResearchAgent": 1, "CodeAgent": 1}
    assert [a.agent_name for a in router.swarm.agents] == [
        "ResearchAgent"
    ]
    assert router.swarm.aggregator_agent.agent_name == "CodeAgent"


def test_mixture_of_agents_without_agents_is_rejected_at_construction():
    """MixtureOfAgents has no aggregator without agents."""
    with pytest.raises(SwarmRouterConfigError) as exc_info:
        SwarmRouter(
            agents=[],
            swarm_type="MixtureOfAgents",
            max_loops=1,
            verbose=False,
        )

    assert "at least 1 agent" in str(exc_info.value)

    with pytest.raises(SwarmRouterConfigError):
        SwarmRouter(
            agents=[],
            swarm_type="SequentialWorkflow",
            fallback_swarms=["MixtureOfAgents"],
            max_loops=1,
            verbose=False,
        )


def test_run_with_sequential_workflow_type():
    """SwarmRouter dispatches to SequentialWorkflow."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="SequentialWorkflow",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_concurrent_workflow():
    """SwarmRouter dispatches to ConcurrentWorkflow."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="ConcurrentWorkflow",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_group_chat():
    """SwarmRouter dispatches to GroupChat."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="GroupChat",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_group_chat_lets_an_agent_speak_at_the_default_max_loops():
    """max_loops=1 gives the chat one agent turn, not zero."""
    router = SwarmRouter(
        agents=create_sample_agents(), swarm_type="GroupChat"
    )

    def fake_run(agent, task=None, *args, **kwargs):
        score = 0.9 if agent.agent_name == "ResearchAgent" else 0.0
        arguments = {"score": score, "message": "1+1 is 2."}
        return [
            {
                "function": {
                    "name": "respond",
                    "arguments": json.dumps(arguments),
                }
            }
        ]

    with patch.object(
        Agent, "run", autospec=True, side_effect=fake_run
    ):
        result = router.run("What is 1+1?")

    assert [message["role"] for message in result] == [
        "User",
        "ResearchAgent",
    ]


def test_run_with_multi_agent_router():
    """SwarmRouter dispatches to MultiAgentRouter."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="MultiAgentRouter",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_hierarchical_swarm():
    """SwarmRouter dispatches to HierarchicalSwarm."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="HierarchicalSwarm",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_auto_is_rejected_at_construction():
    from swarms.structs.swarm_router import (
        SwarmRouterConfigError,
        SwarmType,
    )

    assert "auto" not in get_args(SwarmType)

    with pytest.raises(SwarmRouterConfigError):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="auto",
            max_loops=1,
            verbose=False,
        )


def test_run_with_majority_voting():
    """SwarmRouter dispatches to MajorityVoting."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="MajorityVoting",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_council_as_judge():
    """SwarmRouter dispatches to CouncilAsAJudge."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="CouncilAsAJudge",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_run_with_heavy_swarm():
    """SwarmRouter dispatches to HeavySwarm."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="HeavySwarm",
        heavy_swarm_max_loops=1,
        heavy_swarm_swarm_show_output=False,
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


def test_batched_grid_workflow_is_rejected_at_construction():
    """BatchedGridWorkflow is not routable and is not offered as a SwarmType."""
    assert "BatchedGridWorkflow" not in get_args(SwarmType)

    with pytest.raises(SwarmRouterConfigError):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="BatchedGridWorkflow",
            max_loops=1,
            verbose=False,
        )


def test_run_with_llm_council():
    """SwarmRouter dispatches to LLMCouncil."""
    sample_agents = create_sample_agents()

    router = SwarmRouter(
        agents=sample_agents,
        swarm_type="LLMCouncil",
        max_loops=1,
        verbose=False,
    )

    result = router.run("What is 1+1?")
    assert result is not None


class TestBatchRun:
    """batch_run runs a task list in parallel, in task order."""

    @staticmethod
    def _router(run_impl):
        from unittest.mock import patch

        from swarms import Agent, SwarmRouter

        with patch("swarms.agents.tool_manager.LiteLLM"):
            agent = Agent(
                agent_name="A",
                model_name="gpt-5.4",
                max_loops=1,
                autosave=False,
                print_on=False,
            )
            router = SwarmRouter(
                name="r",
                agents=[agent],
                swarm_type="SequentialWorkflow",
                autosave=False,
            )
        router.run = run_impl
        return router

    def test_returns_one_result_per_task(self):
        r = self._router(lambda task=None, **kw: f"ran:{task}")
        assert r.batch_run(["a", "b"]) == ["ran:a", "ran:b"]

    def test_results_are_in_task_order(self):
        """The slowest task is first; it must still come back first."""
        import time

        def slow_first(task=None, **kw):
            time.sleep(0.05 if task == "0" else 0)
            return task

        r = self._router(slow_first)
        tasks = [str(i) for i in range(5)]
        assert r.batch_run(tasks) == tasks

    def test_tasks_actually_run_in_parallel(self):
        import time

        def slow(task=None, **kw):
            time.sleep(0.05)
            return task

        r = self._router(slow)
        start = time.time()
        r.batch_run([str(i) for i in range(6)])
        assert time.time() - start < 0.2

    def test_imgs_are_paired_with_tasks_by_position(self):
        seen = []

        def spy(task=None, img=None, **kw):
            seen.append((task, img))
            return task

        r = self._router(spy)
        r.batch_run(
            ["a", "b"], img="all.png", imgs=["one.png", "two.png"]
        )
        assert sorted(seen) == [
            ("a", "one.png"),
            ("b", "two.png"),
        ]

    def test_mismatched_imgs_length_raises(self):
        """Zipping would silently drop the extra task instead."""
        r = self._router(lambda task=None, **kw: task)
        with pytest.raises(ValueError, match="one image per task"):
            r.batch_run(["a", "b"], imgs=["only-one.png"])

    def test_exceptions_propagate(self):
        def boom(task=None, **kw):
            raise ValueError("nope")

        r = self._router(boom)
        with pytest.raises(ValueError, match="nope"):
            r.batch_run(["a"])

    def test_each_task_gets_its_own_transcript(self):
        """Every task ran on one swarm, so they shared one conversation."""
        import threading

        from swarms import Agent, SwarmRouter

        all_running = threading.Barrier(3, timeout=5)

        class WaitingModel:
            def run(self, task=None, *args, **kwargs):
                all_running.wait()
                return "done"

        agent = Agent(
            agent_name="A",
            llm=WaitingModel(),
            max_loops=1,
            print_on=False,
            persistent_memory=False,
        )
        router = SwarmRouter(
            agents=[agent],
            swarm_type="SequentialWorkflow",
            autosave=False,
            output_type="str",
        )
        tasks = ["TASK-AAA", "TASK-BBB", "TASK-CCC"]

        results = router.batch_run(tasks)

        for task, result in zip(tasks, results):
            others = [other for other in tasks if other != task]
            assert task in result
            assert not any(other in result for other in others)


def test_comms_channel_reaches_the_underlying_swarm(tmp_path):
    from swarms import Agent
    from swarms.structs.file_channel import FileChannel

    channel = FileChannel(tmp_path / "run.md")
    agents = [
        Agent(
            agent_name="A",
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
            persistent_memory=False,
        )
    ]
    router = SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        channel=channel,
    )

    swarm = router._create_swarm()

    assert swarm.channel is channel
    assert swarm.agent_rearrange.conversation.channel is channel


# ============================================================================
# multi_agent_collab_prompt — delivered, not welded onto the caller's agents
# ============================================================================


def _collab_recording_agents(names):
    """Agents whose run() records the system turns it was handed."""
    from swarms import Agent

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


def test_collab_prompt_never_mutates_the_callers_agents():
    """Building routers must not append to the caller's system_prompt.

    The preamble used to be appended with ``+=`` at construction. It never
    reached the model (the prompt is baked into the LLM when the agent is
    built) and it accumulated once per router.
    """
    agents, _ = _collab_recording_agents(["A", "B"])
    originals = [a.system_prompt for a in agents]

    SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        multi_agent_collab_prompt=True,
    )
    SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        multi_agent_collab_prompt=True,
    )

    assert [a.system_prompt for a in agents] == originals


def test_collab_prompt_is_delivered_as_a_system_turn():
    """The preamble must actually reach the agent at run time."""
    from swarms.prompts.multi_agent_collab_prompt import (
        MULTI_AGENT_COLLAB_PROMPT_TWO,
    )

    agents, calls = _collab_recording_agents(["A", "B"])
    router = SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        multi_agent_collab_prompt=True,
    )
    router.run("Go.")

    delivered = [
        m["content"]
        for call in calls
        for m in call["messages"]
        if m["role"] == "system"
    ]
    assert any(
        MULTI_AGENT_COLLAB_PROMPT_TWO in text for text in delivered
    )
    assert [a.system_prompt for a in agents] == [
        "You are A.",
        "You are B.",
    ]


@pytest.mark.parametrize(
    "count, fallback, raises",
    [
        (2, False, True),
        (4, False, True),
        (3, False, False),
        (2, True, True),
    ],
)
def test_debate_with_judge_needs_exactly_three_agents(
    count, fallback, raises
):
    """DebateWithJudge, as the type or a fallback, is checked at construction."""
    agents, _ = _collab_recording_agents(
        [f"A{i}" for i in range(count)]
    )
    kwargs = (
        {
            "swarm_type": "SequentialWorkflow",
            "fallback_swarms": ["DebateWithJudge"],
        }
        if fallback
        else {"swarm_type": "DebateWithJudge"}
    )

    if raises:
        with pytest.raises(
            SwarmRouterConfigError, match="exactly 3 agents"
        ):
            SwarmRouter(agents=agents, **kwargs)
    else:
        SwarmRouter(agents=agents, **kwargs)


@pytest.mark.parametrize(
    "swarm_type, warns",
    [
        ("HeavySwarm", True),
        ("CouncilAsAJudge", True),
        ("SequentialWorkflow", False),
    ],
)
def test_router_warns_when_the_swarm_type_ignores_its_agents(
    swarm_type, warns
):
    """Swarm types that build their own agents say the given ones are not run."""
    agents, _ = _collab_recording_agents(["A", "B"])

    with patch("swarms.structs.swarm_router.logger.warning") as warn:
        SwarmRouter(agents=agents, swarm_type=swarm_type)

    messages = " ".join(str(call) for call in warn.call_args_list)
    assert ("are not run" in messages) is warns


def test_collab_prompt_warns_when_the_swarm_type_cannot_deliver_it():
    """A flag that does nothing must say so, regardless of verbose."""
    agents, _ = _collab_recording_agents(["A", "B"])

    with patch("swarms.structs.swarm_router.logger.warning") as warn:
        SwarmRouter(
            agents=agents,
            swarm_type="ConcurrentWorkflow",
            multi_agent_collab_prompt=True,
            verbose=False,
        )

    assert warn.called
    assert "multi_agent_collab_prompt is ignored" in str(
        warn.call_args
    )


def test_router_warns_about_unknown_constructor_arguments():
    agents, _ = _collab_recording_agents(["A", "B"])

    with patch("swarms.structs.swarm_router.logger.warning") as warn:
        router = SwarmRouter(agents=agents, swarm_typ="GroupChat")

    assert router.swarm_type == "SequentialWorkflow"
    assert "ignored unknown arguments: ['swarm_typ']" in str(
        warn.call_args_list
    )


def test_list_all_agents_does_not_crash_at_construction():
    """The swarm is built lazily, so setup() must not reach for it.

    ``setup()`` used to call ``list_agents_to_eachother()``, which reads
    ``self.swarm`` — created only on the first ``run()`` — so constructing a
    router with ``list_all_agents=True`` raised ``AttributeError``.
    """
    agents, _ = _collab_recording_agents(["A", "B"])

    router = SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        list_all_agents=True,
    )

    assert router.swarm is None


def test_list_all_agents_delivers_the_roster_as_a_system_turn():
    """The roster reaches agents, and the caller's agents are untouched.

    It cannot be seeded into the shared conversation: structures reset that
    conversation per task, which would discard it before any agent ran.
    """
    agents, calls = _collab_recording_agents(["A", "B"])
    originals = [a.system_prompt for a in agents]

    router = SwarmRouter(
        agents=agents,
        swarm_type="SequentialWorkflow",
        list_all_agents=True,
        multi_agent_collab_prompt=False,
    )
    router.run("Go.")

    delivered = [
        m["content"]
        for call in calls
        for m in call["messages"]
        if m["role"] == "system"
    ]
    assert any("Total Agents" in text for text in delivered)
    assert [a.system_prompt for a in agents] == originals


def test_conversation_points_at_the_live_swarm_conversation_after_run():
    """``router.conversation`` must be the conversation the run actually used."""
    agents, _ = _collab_recording_agents(["A", "B"])
    router = SwarmRouter(
        agents=agents, swarm_type="SequentialWorkflow", max_loops=1
    )

    assert router.conversation is None
    router.run("Go.")

    roles = [
        m["role"] for m in router.conversation.conversation_history
    ]
    assert "A" in roles and "B" in roles


# ============================================================================
# fallback_swarms
# ============================================================================


class _FakeSwarm:
    """Stands in for any swarm the factory would build."""

    def __init__(self, name, error=None):
        self.name = name
        self.error = error
        self.calls = []
        self.conversation = None
        # SequentialWorkflow exposes its conversation via agent_rearrange.
        self.agent_rearrange = self

    def run(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return f"{self.name}-result"


def _fallback_router(primary_error=None, fallbacks=None, **outcomes):
    """A router whose factory builds ``_FakeSwarm``s instead of real swarms.

    ``outcomes`` maps swarm type -> exception to raise from ``run()`` (or
    ``None`` to succeed). Types not named succeed.
    """
    with patch("swarms.agents.tool_manager.LiteLLM"):
        agent = Agent(
            agent_name="A",
            model_name="gpt-5.4",
            max_loops=1,
            autosave=False,
            print_on=False,
        )
        router = SwarmRouter(
            name="fallback-router",
            agents=[agent],
            swarm_type="SequentialWorkflow",
            fallback_swarms=fallbacks,
            autosave=False,
        )
    outcomes.setdefault("SequentialWorkflow", primary_error)
    built = {}

    def _factory_for(swarm_type):
        def _build(*args, **kwargs):
            built[swarm_type] = _FakeSwarm(
                swarm_type, outcomes.get(swarm_type)
            )
            return built[swarm_type]

        return _build

    router._swarm_factory = {
        swarm_type: _factory_for(swarm_type)
        for swarm_type in router._swarm_factory
    }
    return router, built


def test_fallback_is_not_touched_when_the_primary_succeeds():
    router, built = _fallback_router(
        fallbacks=["ConcurrentWorkflow", "GroupChat"]
    )

    assert router.run("go") == "SequentialWorkflow-result"
    assert list(built) == ["SequentialWorkflow"]
    assert router.active_swarm_type == "SequentialWorkflow"
    assert router.fallback_attempts == []


def test_primary_failure_runs_the_first_fallback():
    boom = RuntimeError("primary down")
    router, built = _fallback_router(
        primary_error=boom,
        fallbacks=["ConcurrentWorkflow", "GroupChat"],
    )

    assert router.run("go") == "ConcurrentWorkflow-result"
    assert list(built) == ["SequentialWorkflow", "ConcurrentWorkflow"]
    assert router.active_swarm_type == "ConcurrentWorkflow"
    assert router.swarm is built["ConcurrentWorkflow"]
    assert router.fallback_attempts == [
        {"swarm_type": "SequentialWorkflow", "error": boom}
    ]


def test_fallbacks_are_tried_in_list_order():
    router, built = _fallback_router(
        primary_error=RuntimeError("1"),
        fallbacks=[
            "ConcurrentWorkflow",
            "GroupChat",
            "MajorityVoting",
        ],
        ConcurrentWorkflow=RuntimeError("2"),
        GroupChat=RuntimeError("3"),
    )

    assert router.run("go") == "MajorityVoting-result"
    assert [a["swarm_type"] for a in router.fallback_attempts] == [
        "SequentialWorkflow",
        "ConcurrentWorkflow",
        "GroupChat",
    ]
    assert "MajorityVoting" in built


def test_every_swarm_failing_raises_with_the_whole_chain():
    last = ValueError("last one")
    router, _ = _fallback_router(
        primary_error=RuntimeError("first"),
        fallbacks=["ConcurrentWorkflow"],
        ConcurrentWorkflow=last,
    )
    no_traceback = patch(
        "swarms.structs.swarm_router.traceback.format_exc",
        side_effect=AssertionError("formatted with verbose off"),
    )

    with pytest.raises(SwarmRouterRunError) as excinfo, no_traceback:
        router.run("go")

    message = str(excinfo.value)
    assert "SequentialWorkflow: RuntimeError: first" in message
    assert "ConcurrentWorkflow: ValueError: last one" in message
    assert excinfo.value.__cause__ is last
    assert len(router.fallback_attempts) == 2


def test_without_fallbacks_the_original_error_propagates_unchanged():
    boom = KeyError("unchanged")
    router, _ = _fallback_router(primary_error=boom)

    with pytest.raises(KeyError) as excinfo:
        router.run("go")

    assert excinfo.value is boom
    assert router.fallback_attempts == []


def test_a_swarm_that_fails_to_construct_also_falls_back():
    router, built = _fallback_router(fallbacks=["ConcurrentWorkflow"])

    def _broken_factory(*args, **kwargs):
        raise TypeError("cannot build")

    router._swarm_factory["SequentialWorkflow"] = _broken_factory

    assert router.run("go") == "ConcurrentWorkflow-result"
    assert router.fallback_attempts[0]["swarm_type"] == (
        "SequentialWorkflow"
    )
    assert isinstance(
        router.fallback_attempts[0]["error"], RuntimeError
    )


def test_the_run_payload_reaches_the_fallback_swarm():
    router, built = _fallback_router(
        primary_error=RuntimeError("x"),
        fallbacks=["ConcurrentWorkflow"],
    )

    router.run("go", img="chart.png")

    assert built["ConcurrentWorkflow"].calls == [
        {"task": "go", "img": "chart.png"}
    ]


@pytest.mark.parametrize(
    "swarm_type, fallbacks, factory_kwargs, falls_back",
    [
        ("ConcurrentWorkflow", ["SequentialWorkflow"], {}, True),
        ("ConcurrentWorkflow", None, {}, False),
        (
            "ConcurrentWorkflow",
            ["SequentialWorkflow"],
            {"on_error": "store"},
            False,
        ),
        ("MixtureOfAgents", ["ConcurrentWorkflow"], {}, False),
    ],
)
def test_concurrent_agent_failures_reach_the_fallback(
    swarm_type, fallbacks, factory_kwargs, falls_back
):
    with patch("swarms.agents.tool_manager.LiteLLM"):
        agents = [
            Agent(
                agent_name=name,
                model_name="gpt-5.4",
                max_loops=1,
                autosave=False,
                print_on=False,
            )
            for name in ("A", "B")
        ]

    def _boom(*args, **kwargs):
        raise RuntimeError("provider down")

    for agent in agents:
        agent.run = _boom

    router = SwarmRouter(
        agents=agents,
        swarm_type=swarm_type,
        fallback_swarms=fallbacks,
        autosave=False,
    )
    build = router._create_concurrent_workflow
    router._swarm_factory["ConcurrentWorkflow"] = (
        lambda *a, **k: build(*a, **factory_kwargs, **k)
    )
    router._swarm_factory["SequentialWorkflow"] = lambda *a, **k: (
        _FakeSwarm("SequentialWorkflow")
    )
    router._swarm_factory["MixtureOfAgents"] = lambda *a, **k: (
        _FakeSwarm("MixtureOfAgents", RuntimeError("moa down"))
    )

    result = router.run("go")

    if falls_back:
        assert result == "SequentialWorkflow-result"
        assert router.fallback_attempts[0]["swarm_type"] == (
            "ConcurrentWorkflow"
        )
    else:
        assert "Error: provider down" in str(result)
        assert router.active_swarm_type == "ConcurrentWorkflow"


def test_each_swarm_type_is_cached_under_its_own_key():
    router, built = _fallback_router(
        primary_error=RuntimeError("x"),
        fallbacks=["ConcurrentWorkflow"],
    )

    router.run("one")
    router.run("two")

    # Built once each; the second run reused both cached swarms.
    assert list(built) == ["SequentialWorkflow", "ConcurrentWorkflow"]
    assert len(built["ConcurrentWorkflow"].calls) == 2
    assert {key[0] for key in router._swarm_cache} == {
        "SequentialWorkflow",
        "ConcurrentWorkflow",
    }


def test_cached_swarm_is_rebuilt_when_agents_or_settings_change():
    """A same-named new agent or a changed setting gets a new swarm."""
    old_agents, old_calls = _collab_recording_agents(["A"])
    new_agents, new_calls = _collab_recording_agents(["A"])
    router = SwarmRouter(
        agents=old_agents, swarm_type="SequentialWorkflow"
    )

    router.run("one")
    router.agents = new_agents
    router.run("two")
    router.multi_agent_collab_prompt = True
    router.run("three")

    assert [len(old_calls), len(new_calls)] == [1, 2]
    system_turns = [
        [m for m in call["messages"] if m["role"] == "system"]
        for call in new_calls
    ]
    assert [bool(turns) for turns in system_turns] == [False, True]

    # Equal but distinct tools, like two instances of one tool class.
    tools = [Fraction(1), Fraction(1)]
    router.worker_tools = tools[:1]
    router.director_settings = {"k": [1]}
    with patch("builtins.repr", side_effect=AssertionError):
        keys = [router._compute_swarm_cache_key()]
        router.director_settings["k"].append(2)
        keys.append(router._compute_swarm_cache_key())
        router.worker_tools = tools[1:]
        keys.append(router._compute_swarm_cache_key())
        router.director_settings["k"] = [True, 2]
        keys.append(router._compute_swarm_cache_key())
        router.director_settings["p"] = MappingProxyType({})
        keys.append(router._compute_swarm_cache_key())
    assert len(set(keys)) == 5


def test_fallback_swarms_must_be_a_list():
    with pytest.raises(
        SwarmRouterConfigError, match="must be a list"
    ):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="SequentialWorkflow",
            fallback_swarms="ConcurrentWorkflow",
        )


def test_fallback_swarms_entries_must_be_valid_swarm_types():
    with pytest.raises(
        SwarmRouterConfigError, match="not a valid swarm type"
    ):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="SequentialWorkflow",
            fallback_swarms=["ConcurrentWorkflow", "NoSuchSwarm"],
        )


def test_agent_rearrange_fallback_requires_a_flow():
    with pytest.raises(
        SwarmRouterConfigError, match="requires rearrange_flow"
    ):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="SequentialWorkflow",
            fallback_swarms=["AgentRearrange"],
        )


def test_config_model_accepts_fallback_swarms():
    config = SwarmRouterConfig(
        name="r",
        description="d",
        swarm_type="SequentialWorkflow",
        rearrange_flow=None,
        multi_agent_collab_prompt=False,
        fallback_swarms=["ConcurrentWorkflow"],
        task="t",
    )
    assert config.fallback_swarms == ["ConcurrentWorkflow"]


# ============================================================================
# usage
# ============================================================================


def _agent_with_usage(name, input_tokens, output_tokens):
    """An offline agent whose lifetime usage is set directly."""
    with patch("swarms.agents.tool_manager.LiteLLM"):
        agent = Agent(
            agent_name=name,
            model_name="gpt-5.4",
            max_loops=1,
            autosave=False,
            print_on=False,
        )
    agent._usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": input_tokens + output_tokens,
    }
    return agent


def _usage_router(agents):
    with patch("swarms.agents.tool_manager.LiteLLM"):
        return SwarmRouter(
            name="usage-router",
            agents=agents,
            swarm_type="SequentialWorkflow",
            autosave=False,
        )


def test_usage_starts_at_zero():
    router = _usage_router([_agent_with_usage("A", 0, 0)])
    assert router.usage == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }


def test_usage_sums_the_configured_agents():
    router = _usage_router(
        [
            _agent_with_usage("A", 100, 10),
            _agent_with_usage("B", 50, 5),
        ]
    )
    assert router.usage == {
        "input_tokens": 150,
        "output_tokens": 15,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 165,
    }


def test_usage_includes_agents_a_swarm_holds_on_its_own():
    """A HierarchicalSwarm director or an MoA aggregator is not in
    ``router.agents`` but its spend is part of the run."""
    from types import SimpleNamespace

    worker = _agent_with_usage("Worker", 100, 10)
    director = _agent_with_usage("Director", 30, 3)
    router = _usage_router([worker])
    router._swarm_cache["fake"] = SimpleNamespace(
        director=director, agents=[worker], conversation=None
    )

    assert router.usage["input_tokens"] == 130
    assert router.usage["output_tokens"] == 13


def test_usage_counts_a_shared_agent_once():
    agent = _agent_with_usage("A", 100, 10)
    router = _usage_router([agent])
    router._swarm_cache["fake"] = type("S", (), {"agents": [agent]})()

    assert router.usage["input_tokens"] == 100


@pytest.mark.parametrize(
    "swarm_type, attribute",
    [("HeavySwarm", "agents"), ("CouncilAsAJudge", "judge_agents")],
)
def test_usage_includes_agents_a_swarm_holds_in_a_dict(
    swarm_type, attribute
):
    with patch("swarms.agents.tool_manager.LiteLLM"):
        router = SwarmRouter(
            name="usage-router",
            agents=[_agent_with_usage("A", 0, 0)],
            swarm_type=swarm_type,
            autosave=False,
        )
        held = list(
            getattr(router._create_swarm(), attribute).values()
        )
    assert held
    for agent in held:
        add_usage(
            agent._usage, {"input_tokens": 10, "total_tokens": 10}
        )

    assert router.usage["input_tokens"] == 10 * len(held)


def _stub_council_run(agent, reply, calls):
    def _run(task=None, messages=None, **kwargs):
        calls.append(
            {
                "agent": agent.agent_name,
                "task": task,
                "messages": list(messages or []),
            }
        )
        return reply

    agent.run = _run


def test_council_as_judge_aggregator_receives_typed_turns():
    from swarms.structs.council_as_judge import CouncilAsAJudge

    council = CouncilAsAJudge(
        model_name="gpt-5.4-mini",
        random_model_name=False,
        aggregation_model_name="gpt-5.4-mini",
        judge_agent_model_name="gpt-5.4-mini",
    )
    calls = []
    for agent in council.judge_agents.values():
        _stub_council_run(
            agent, f"{agent.agent_name}-rationale", calls
        )
    _stub_council_run(council.aggregator_agent, "final report", calls)

    council.run(task="Evaluate this response for quality.")

    call = next(
        c
        for c in calls
        if c["agent"] == council.aggregator_agent.agent_name
    )
    contents = [m["content"] for m in call["messages"]] + [
        str(call["task"])
    ]
    for agent in council.judge_agents.values():
        assert any(
            f"{agent.agent_name}: {agent.agent_name}-rationale"
            in text
            for text in contents
        ), f"no turn attributed to {agent.agent_name}: {contents}"


def test_council_as_judge_judges_use_council_judge_model_name():
    router = SwarmRouter(
        swarm_type="CouncilAsAJudge",
        agents=create_sample_agents(),
        council_judge_model_name="gpt-5.4-mini",
    )
    council = router._create_council_as_judge()

    assert {
        agent.model_name for agent in council.judge_agents.values()
    } == {"gpt-5.4-mini"}


def test_call_and_batch_run_do_not_send_an_absent_imgs():
    router, built = _fallback_router()

    router("go")
    assert built["SequentialWorkflow"].calls == [{"task": "go"}]

    router.batch_run(["go"])
    assert built["SequentialWorkflow"].calls == [{"task": "go"}]


def test_batch_run_uses_the_swarm_batch_run_by_default():
    router, _ = _fallback_router()
    router._create_swarm().batch_run = lambda tasks, **kw: (tasks, kw)

    assert router.batch_run(["a"]) == (["a"], {})
    assert router.batch_run(["a", "b"], img="x.png") == (
        ["a", "b"],
        {"imgs": ["x.png", "x.png"]},
    )

    ran = ["SequentialWorkflow-result"]
    assert router.batch_run(["a"], max_workers=1) == ran

    router.fallback_swarms = ["GroupChat"]

    assert router.batch_run(["a"]) == ran


def test_batch_run_drops_images_for_multi_agent_router():
    router, _ = _fallback_router()
    router.swarm_type = "MultiAgentRouter"
    router._create_swarm().batch_run = lambda tasks: tasks

    assert router.batch_run(["a"], img="x.png") == ["a"]


def test_run_kwargs_reach_swarm_run_not_its_constructor(monkeypatch):
    from swarms.structs.concurrent_workflow import ConcurrentWorkflow

    seen = {}

    def fake_run(self, task=None, **kwargs):
        seen.update(kwargs)
        return "done"

    def callback(*args):
        return None

    monkeypatch.setattr(ConcurrentWorkflow, "run", fake_run)
    router = SwarmRouter(
        agents=create_sample_agents(),
        swarm_type="ConcurrentWorkflow",
        verbose=False,
    )

    assert router.run("hi", streaming_callback=callback) == "done"
    assert seen["streaming_callback"] is callback


# ============================================================================
# Every swarm type, end to end, against a stubbed model
# ============================================================================

_STUB_ANSWER = "STUB-ANSWER"
_STUB_AGENTS = ("Alpha", "Bravo", "Charlie")


def _stub_fill(schema, defs, key=""):
    """Build a value that satisfies a JSON schema, naming agents where asked.

    Args:
        schema: The JSON schema to satisfy.
        defs: The definitions a $ref in the schema may point at.
        key: The property name the value is for.

    Returns:
        A value valid for the schema.
    """
    if "$ref" in schema:
        return _stub_fill(
            defs[schema["$ref"].split("/")[-1]], defs, key
        )
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema:
        options = [
            s for s in schema["anyOf"] if s.get("type") != "null"
        ]
        return _stub_fill(options[0], defs, key)
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        return {
            name: _stub_fill(sub, defs, name)
            for name, sub in schema.get("properties", {}).items()
        }
    if kind == "array":
        if "depend" in key:
            return []
        return [_stub_fill(schema.get("items", {}), defs, key)]
    if kind == "integer":
        return 1
    if kind == "number":
        return 0.9
    if kind == "boolean":
        return True
    if "agent" in key.lower():
        return _STUB_AGENTS[0]
    return _STUB_ANSWER


def _stub_tool_call(name, schema):
    """Build one provider tool call to name with schema-valid arguments.

    Args:
        name: The function to call.
        schema: The function's parameter schema.

    Returns:
        A LiteLLM tool-call object.
    """
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Function,
    )

    args = _stub_fill(schema, schema.get("$defs", {}))
    return ChatCompletionMessageToolCall(
        id=f"call-{name}",
        type="function",
        function=Function(name=name, arguments=json.dumps(args)),
    )


def _stub_completion(**params):
    """Answer any request the structures make, without a network call.

    Args:
        **params: The keyword arguments LiteLLM's completion receives.

    Returns:
        A completion-shaped response.
    """
    from types import SimpleNamespace

    # The Responses API format has no nested function dict.
    specs = [t.get("function", t) for t in params.get("tools") or []]
    tools = {spec["name"]: spec["parameters"] for spec in specs}
    choice = params.get("tool_choice")
    content, tool_calls = _STUB_ANSWER, None

    if isinstance(choice, dict) and tools:
        name = choice["function"]["name"]
        tool_calls = [_stub_tool_call(name, tools[name])]
        content = None
    elif "create_plan" in tools:
        planned = any(
            "create_plan" in json.dumps(m.get("tool_calls") or [])
            for m in params.get("messages", [])
        )
        name = "complete_task" if planned else "create_plan"
        tool_calls = [_stub_tool_call(name, tools[name])]
        content = None
    elif tools and choice in ("auto", "required"):
        name = next(iter(tools))
        tool_calls = [_stub_tool_call(name, tools[name])]
        content = None
    elif params.get("response_format") is not None:
        schema = params["response_format"].model_json_schema()
        content = json.dumps(
            _stub_fill(schema, schema.get("$defs", {}))
        )

    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=None,
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message, finish_reason="stop")
        ],
        usage=None,
    )


async def _stub_acompletion(**params):
    """Async form of the stubbed completion.

    Args:
        **params: The keyword arguments LiteLLM's acompletion receives.

    Returns:
        A completion-shaped response.
    """
    return _stub_completion(**params)


def _swarm_classes():
    """Map every swarm type to the class SwarmRouter should build for it.

    Returns:
        Each swarm type's class and the extra router settings it needs.
    """
    from swarms import (
        AgentRearrange,
        ConcurrentWorkflow,
        CouncilAsAJudge,
        DebateWithJudge,
        HeavySwarm,
        HierarchicalSwarm,
        LLMCouncil,
        MajorityVoting,
        MixtureOfAgents,
        MultiAgentRouter,
        PlannerWorkerSwarm,
        RoundRobinSwarm,
        SequentialWorkflow,
    )
    from swarms.structs.groupchat import GroupChat

    return {
        "AgentRearrange": (
            AgentRearrange,
            {"rearrange_flow": "Alpha -> Bravo -> Charlie"},
        ),
        "MixtureOfAgents": (MixtureOfAgents, {}),
        "SequentialWorkflow": (SequentialWorkflow, {}),
        "ConcurrentWorkflow": (ConcurrentWorkflow, {}),
        "GroupChat": (GroupChat, {}),
        "MultiAgentRouter": (MultiAgentRouter, {}),
        "HierarchicalSwarm": (HierarchicalSwarm, {}),
        "MajorityVoting": (MajorityVoting, {}),
        "CouncilAsAJudge": (CouncilAsAJudge, {}),
        "HeavySwarm": (HeavySwarm, {}),
        "LLMCouncil": (LLMCouncil, {}),
        "DebateWithJudge": (DebateWithJudge, {}),
        "RoundRobin": (RoundRobinSwarm, {}),
        "PlannerWorkerSwarm": (PlannerWorkerSwarm, {}),
    }


@pytest.mark.parametrize("swarm_type", get_args(SwarmType))
def test_every_swarm_type_runs_and_returns_the_model_answer(
    swarm_type,
):
    """Each swarm type builds its own structure and returns the model's answer."""
    from swarms.utils import litellm_wrapper

    expected_class, settings = _swarm_classes()[swarm_type]
    agents = [
        Agent(
            agent_name=name,
            system_prompt=f"You are {name}.",
            model_name="gpt-5.4-mini",
            max_loops=1,
            print_on=False,
            persistent_memory=False,
        )
        for name in _STUB_AGENTS
    ]
    router = SwarmRouter(
        agents=agents,
        swarm_type=swarm_type,
        max_loops=1,
        verbose=False,
        **settings,
    )

    with (
        patch.object(litellm_wrapper, "completion", _stub_completion),
        patch.object(
            litellm_wrapper, "acompletion", _stub_acompletion
        ),
    ):
        output = router.run("What is the capital of France?")

    assert isinstance(router.swarm, expected_class)
    assert _STUB_ANSWER in json.dumps(output, default=str)


def test_model_name_reaches_every_internal_agent():
    internal_models = {
        "MultiAgentRouter": "model",
        "MajorityVoting": "consensus_agent.model_name",
        "PlannerWorkerSwarm": "planner_model_name judge_model_name",
        "HierarchicalSwarm": "feedback_director_model_name"
        " judge_agent_model_name director_model_name",
        "CouncilAsAJudge": "model_name aggregator_agent.model_name",
        "HeavySwarm": "question_agent_model_name worker_model_name",
        "LLMCouncil": "chairman.model_name",
    }

    for swarm_type, attrs in internal_models.items():
        router = SwarmRouter(
            agents=create_sample_agents(),
            swarm_type=swarm_type,
            model_name="m",
        )
        swarm = router._create_swarm(swarm_type=swarm_type)
        models = [attrgetter(a)(swarm) for a in attrs.split()]

        assert models == ["m"] * len(models), swarm_type


def test_to_dict_excludes_internal_runtime_state():
    router = SwarmRouter(
        agents=create_sample_agents(),
        swarm_type="SequentialWorkflow",
    )

    dumped = router.to_dict()

    for name in (
        "_swarm_factory",
        "_swarm_cache",
        "workspace",
        "swarm",
    ):
        assert name not in dumped
    assert "name" in dumped


@pytest.mark.parametrize("max_loops", [0, -1, None])
def test_swarm_router_rejects_non_positive_max_loops(max_loops):
    from swarms.structs.swarm_router import SwarmRouterConfigError

    with pytest.raises(
        SwarmRouterConfigError,
        match="max_loops must be greater than 0",
    ):
        SwarmRouter(
            agents=create_sample_agents(),
            swarm_type="SequentialWorkflow",
            max_loops=max_loops,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
