import traceback
from typing import List, Optional

from loguru import logger

from swarms.structs.agent import reset_agents
from swarms.structs.multi_agent_exec import (
    batched_grid_agent_execution,
)
from swarms.structs.omni_agent_types import AgentType
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import capture_init, trace_run
from swarms.utils.generate_id import generate_id


class BatchedGridWorkflow:
    """
    A workflow class for executing tasks in a batched grid pattern.

    This class implements a batched grid workflow where multiple agents can execute
    tasks concurrently in a grid-like fashion. Each agent processes tasks independently,
    and the workflow can be run for multiple loops to enable iterative processing.

    The workflow supports:
    - Concurrent task execution across multiple agents
    - Configurable number of execution loops
    - Error handling and logging for robust operation
    - Unique identification and naming for workflow instances

    Attributes:
        id (str): Unique identifier for the workflow instance.
        name (str): Human-readable name for the workflow.
        description (str): Description of the workflow's purpose.
        agents (List[AgentType]): List of agents to execute tasks.
        max_loops (int): Maximum number of execution loops to perform.

    Example:
        >>> from swarms.structs.batched_grid_workflow import BatchedGridWorkflow
        >>> workflow = BatchedGridWorkflow(
        ...     name="Data Processing Workflow",
        ...     agents=[agent1, agent2, agent3],
        ...     max_loops=3
        ... )
        >>> results = workflow.run(["task1", "task2", "task3"])
    """

    def __init__(
        self,
        id: Optional[str] = None,
        name: str = "BatchedGridWorkflow",
        description: str = "For every agent, run the task on a different task",
        agents: Optional[List[AgentType]] = None,
        max_loops: int = 1,
    ):
        """
        Initialize a BatchedGridWorkflow instance.

        Args:
            id: Unique identifier for the workflow.
            name: Name of the workflow.
            description: Description of what the workflow does.
            agents: List of agents to execute tasks. Required and must not be empty.
            max_loops: Maximum number of execution loops to run (must be >= 1).

        Raises:
            ValueError: If agents is empty or max_loops is not a positive integer.
        """
        if not agents:
            raise ValueError(
                "BatchedGridWorkflow requires a non-empty list of agents."
            )

        self.id = id or generate_id("batched-grid-workflow")
        self.name = name
        self.description = description
        self.agents = agents
        self.max_loops = max_loops

        # Validate max_loops parameter
        if not isinstance(max_loops, int) or max_loops < 1:
            raise ValueError("max_loops must be a positive integer")

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def step(self, tasks: List[str]):
        """
        Execute one step of the batched grid workflow.

        Args:
            tasks: List of tasks to execute.

        Returns:
            Output from the batched grid agent execution.
        """
        return batched_grid_agent_execution(self.agents, tasks)

    def run_(self, tasks: List[str]):
        """
        Run the batched grid workflow with the given tasks.

        Each call starts every Agent from a clean history, so messages
        added to its short_memory by hand before the call are
        dropped. The system prompt and seeded messages are kept.

        Args:
            tasks: List of tasks to execute.

        Returns:
            List: Results from all execution loops.
        """
        reset_agents(self.agents)

        results = []
        current_loop = 0

        while current_loop < self.max_loops:
            # Run the step with the original tasks
            output = self.step(tasks)
            results.append(output)
            current_loop += 1

        return results

    @trace_run(
        "BatchedGridWorkflow.run",
        input_params=("tasks",),
    )
    def run(self, tasks: List[str]):
        """
        Run the batched grid workflow with the given tasks.

        Each call starts every Agent from a clean history, so messages
        added to its short_memory by hand before the call are
        dropped. The system prompt and seeded messages are kept.

        Args:
            tasks: List of tasks to execute.

        Returns:
            List: Results from all execution loops.

        Raises:
            Exception: If an error occurs during workflow execution.
        """
        try:
            return self.run_(tasks)
        except Exception as e:
            logger.error(
                (
                    f"BatchedGridWorkflow Error: {self.name}\n"
                    f"Id: {self.id}\n"
                    f"An error occurred while running the batched grid workflow: {e}\n"
                    f"Traceback:\n{traceback.format_exc()}"
                )
            )
            raise

    @property
    def usage(self) -> dict:
        """
        Provider token usage summed over every agent this structure holds.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
