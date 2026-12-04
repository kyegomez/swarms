import ast
import asyncio
import json
import os
from concurrent.futures import as_completed
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Union

from swarms.prompts.agent_acknowledgement_prompt import (
    AGENT_COLLAB_PROMPT,
)
from swarms.structs.agent import Agent
from swarms.structs.agent_rearrange import AgentRearrange
from swarms.structs.comms_channel import CommsChannel
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.utils.loguru_logger import initialize_logger
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager

logger = initialize_logger(log_folder="sequential_workflow")

DRIFT_DETECTION_PROMPT = """You are a semantic alignment judge. Evaluate how well a pipeline's final output addresses the original task.

Score the alignment on a scale from 0.0 to 1.0:
- 1.0  fully and precisely addresses the task
- 0.75 mostly addresses the task with minor gaps
- 0.5  partially addresses the task
- 0.25 barely addresses the task
- 0.0  completely unrelated to the task

Call the score_drift function with your score."""

DRIFT_SCORE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "score_drift",
            "description": "Record the semantic alignment score between the original task and the final output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "score": {
                        "type": "number",
                        "description": "Alignment score between 0.0 and 1.0.",
                    }
                },
                "required": ["score"],
            },
        },
    }
]


class SequentialWorkflow:
    """
    Orchestrates the execution of a sequence of agents in a defined workflow.

    This class enables the construction and execution of a workflow where multiple agents
    (or callables) are executed in a specified order, passing tasks and optional data
    through the chain. It supports both synchronous and asynchronous execution, as well as
    batched and concurrent task processing.

    Attributes:
        id (str): Unique identifier for the workflow instance.
        name (str): Human-readable name for the workflow.
        description (str): Description of the workflow's purpose.
        agents (List[Union[Agent, Callable]]): List of agents or callables to execute in sequence.
        max_loops (int): Maximum number of times to execute the workflow.
        output_type (OutputType): Format of the output from the workflow.
        multi_agent_collab_prompt (bool): Whether to append a collaborative prompt to each agent.
        flow (str): String representation of the agent execution order.
        agent_rearrange (AgentRearrange): Internal helper for managing agent execution.

    Raises:
        ValueError: If the agents list is None or empty, or if max_loops is set to 0.
    """

    def __init__(
        self,
        id: str = "sequential_workflow",
        name: str = "SequentialWorkflow",
        description: str = "Sequential Workflow, where agents are executed in a sequence.",
        agents: List[Union[Agent, Callable]] = None,
        max_loops: int = 1,
        output_type: OutputType = "dict",
        multi_agent_collab_prompt: bool = False,
        collab_prompt: Optional[str] = None,
        team_awareness: bool = False,
        autosave: bool = False,
        verbose: bool = False,
        drift_detection: bool = False,
        drift_threshold: float = 0.75,
        drift_model: str = "claude-sonnet-5-5",
        drift_max_retries: int = 3,
        channel: Optional[CommsChannel] = None,
        *args,
        **kwargs,
    ):
        """
        Initialize a SequentialWorkflow instance.

        Args:
            id (str, optional): Unique identifier for the workflow. Defaults to "sequential_workflow".
            name (str, optional): Name of the workflow. Defaults to "SequentialWorkflow".
            description (str, optional): Description of the workflow. Defaults to a standard description.
            agents (List[Union[Agent, Callable]], optional): List of agents or callables to execute in sequence.
            max_loops (int, optional): Maximum number of times to execute the workflow. Defaults to 1.
            output_type (OutputType, optional): Output format for the workflow. Defaults to "dict".
            multi_agent_collab_prompt (bool, optional): If True, each agent receives a collaboration
                preamble as a system turn for the duration of the run.
            collab_prompt (str, optional): Overrides the default preamble text. Ignored unless
                multi_agent_collab_prompt is True.
            autosave (bool, optional): Whether to enable autosaving of conversation history. Defaults to False.
            verbose (bool, optional): Whether to enable verbose logging. Defaults to False.
            drift_detection (bool, optional): If True, a judge agent scores the final output's semantic
                alignment with the original task after the pipeline completes. Defaults to False.
            drift_threshold (float, optional): Minimum alignment score (0–1) to consider output acceptable.
                A warning is logged when the score falls below this value. Defaults to 0.75.
            drift_model (str, optional): Model used by the drift detection judge agent.
                Defaults to "claude-sonnet-5-5".
            drift_max_retries (int, optional): Maximum number of pipeline reruns when the
                drift score stays below drift_threshold. Once exhausted the last output is
                returned with a warning instead of rerunning forever. 0 disables reruns, so
                the output is scored and reported but never regenerated. Defaults to 3.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If the agents list is None or empty, or if max_loops is set to 0.
        """
        self.id = id
        self.name = name
        self.description = description
        self.agents = agents
        self.max_loops = max_loops
        self.output_type = output_type
        self.multi_agent_collab_prompt = multi_agent_collab_prompt
        self.collab_prompt = collab_prompt
        self.team_awareness = team_awareness
        self.autosave = autosave
        self.verbose = verbose
        self.drift_threshold = drift_threshold
        self.drift_max_retries = drift_max_retries
        self._drift_lock = Lock()
        self.drift_agent = (
            Agent(
                agent_name="DriftDetector",
                system_prompt=DRIFT_DETECTION_PROMPT,
                model_name=drift_model,
                max_loops=1,
                thinking_tokens=1024,
                temperature=1,
                tools_list_dictionary=DRIFT_SCORE_TOOL,
            )
            if drift_detection
            else None
        )
        self.workspace = WorkspaceManager(
            self,
            name=self.name or "sequential-workflow",
            verbose=self.verbose,
            enabled=self.autosave,
        )
        self.swarm_workspace_dir = self.workspace.dir

        self.reliability_check()
        self.flow = self.sequential_flow()

        self.channel = channel
        self.agent_rearrange = AgentRearrange(
            name=self.name,
            description=self.description,
            agents=self.agents,
            flow=self.flow,
            max_loops=self.max_loops,
            output_type=self.output_type,
            team_awareness=self.team_awareness,
            collab_prompt=(
                (self.collab_prompt or AGENT_COLLAB_PROMPT)
                if self.multi_agent_collab_prompt
                else None
            ),
            channel=channel,
        )

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def reliability_check(self):
        """
        Validates the workflow configuration and prepares agents for execution.

        Raises:
            ValueError: If the agents list is None or empty, or if max_loops is set to 0.
        """
        if self.agents is None or len(self.agents) == 0:
            raise ValueError("Agents list cannot be None or empty")

        if self.max_loops == 0:
            raise ValueError("max_loops cannot be 0")

        if self.drift_max_retries < 0:
            raise ValueError(
                "drift_max_retries must be greater than or equal to 0"
            )

        if self.multi_agent_collab_prompt is True:
            for agent in self.agents:
                if not hasattr(agent, "system_prompt"):
                    logger.warning(
                        f"Agent {getattr(agent, 'name', str(agent))} does not have a 'system_prompt' attribute."
                    )

        logger.info(
            f"Sequential Workflow Name: {self.name} is ready to run."
        )

    def sequential_flow(self):
        """
        Constructs a string representation of the agent execution order.

        Returns:
            str: A string showing the order of agent execution (e.g., "AgentA -> AgentB -> AgentC").
                 Returns an empty string if no valid agent names are found.
        """
        if self.agents:
            agent_names = []
            owners = {}
            for agent in self.agents:
                try:
                    # Try to get agent_name, fallback to name if not available
                    agent_name = (
                        getattr(agent, "agent_name", None)
                        or agent.name
                    )
                    if (
                        owners.setdefault(agent_name, agent)
                        is not agent
                    ):
                        raise ValueError(
                            f"Two different agents are named '{agent_name}'. "
                            "SequentialWorkflow runs each step by name, so "
                            "only the first of them would run. Give each "
                            "one its own name."
                        )
                    agent_names.append(agent_name)
                except AttributeError:
                    logger.warning(
                        f"Could not get name for agent {agent}"
                    )
                    continue

            if agent_names:
                flow = " -> ".join(agent_names)
            else:
                flow = ""
                logger.warning(
                    "No valid agent names found to create flow"
                )
        else:
            flow = ""
            logger.warning("No agents provided to create flow")

        return flow

    def _run_drift_detection(
        self,
        task: str,
        result: str,
        run_kwargs: dict,
        agent_rearrange: Optional[AgentRearrange] = None,
    ) -> str:
        """Score the final output and rerun the pipeline while it drifts.

        Bounded by ``drift_max_retries``. An output that never reaches
        ``drift_threshold`` -- an impossible task, a threshold set too high, a
        judge that always scores low -- would otherwise rerun every agent
        forever, so the last attempt is returned with a warning once the retry
        budget is spent.
        """
        pipeline = agent_rearrange or self.agent_rearrange
        for attempt in range(self.drift_max_retries + 1):
            self.drift_agent.reset()
            try:
                raw = self.drift_agent.run(
                    f"Original task: {task}\n\nFinal output: {result}"
                )
                tool_calls = ast.literal_eval(raw)
                score = float(
                    json.loads(
                        tool_calls[0]["function"]["arguments"]
                    )["score"]
                )
            except Exception as e:
                logger.warning(
                    f"Drift detection failed ({e}); skipping"
                )
                return result
            if score >= self.drift_threshold:
                logger.info(f"Drift check passed: score={score:.2f}")
                return result
            if attempt == self.drift_max_retries:
                logger.warning(
                    f"Drift detected: score={score:.2f} below threshold="
                    f"{self.drift_threshold}, but drift_max_retries="
                    f"{self.drift_max_retries} is exhausted; returning the "
                    "last output as-is"
                )
                return result
            logger.warning(
                f"Drift detected: score={score:.2f} below threshold={self.drift_threshold}, rerunning pipeline"
            )
            result = pipeline.run(**run_kwargs)
        return result

    def _autosave_conversation(self, conversation: Any = None) -> None:
        """Persist a workflow conversation when autosave is enabled.

        Args:
            conversation: Conversation to persist. Defaults to the workflow
                conversation.

        Returns:
            None.
        """
        if conversation is None:
            conversation = getattr(self.agent_rearrange, "conversation", None)
        self.workspace.save_conversation(conversation)

    def _run_isolated_task(
        self,
        task: str,
        img: Optional[str] = None,
        *args,
        **kwargs,
    ) -> Any:
        """Run one task with workflow-level post-processing.

        Args:
            task: Task for the first workflow agent.
            img: Optional image forwarded to every workflow agent.
            *args: Additional positional arguments accepted for compatibility.
            **kwargs: Additional keyword arguments accepted for compatibility.

        Returns:
            Any: The task result after drift detection and autosave.
        """
        run_kwargs: Dict[str, Any] = {"task": task}
        if img is not None:
            run_kwargs["img"] = img

        agent_rearrange = self.agent_rearrange._clone_for_task()
        try:
            result = agent_rearrange.run(**run_kwargs)

            if self.drift_agent is not None:
                with self._drift_lock:
                    result = self._run_drift_detection(
                        task, result, run_kwargs, agent_rearrange
                    )

            self._autosave_conversation(agent_rearrange.conversation)
            return result
        except Exception as error:
            logger.error(
                f"An error occurred while executing an isolated task: {error}"
            )
            self._autosave_conversation(agent_rearrange.conversation)
            raise

    @trace_run(
        "SequentialWorkflow.run",
        input_params=("task", "img", "imgs"),
        conversation=lambda workflow: (
            workflow.agent_rearrange.conversation.conversation_history
        ),
    )
    def run(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        *args,
        **kwargs,
    ):
        """
        Executes a specified task through the agents in the dynamically constructed flow.

        If drift_detection is configured, a judge agent scores the final output's semantic
        alignment with the original task after the pipeline completes. If the score falls
        below drift_threshold, the pipeline reruns, for at most drift_max_retries attempts,
        after which the last output is returned with a warning. If the judge output cannot
        be parsed, drift checking is skipped and the last result is returned as-is.

        Args:
            task (str): The task for the agents to execute.
            img (Optional[str], optional): An optional image input for the agents.
            imgs (Optional[List[str]], optional): Optional list of images for the agents.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            The final result after processing through all agents.

        Raises:
            Exception: If any error occurs during task execution.
        """
        try:
            # Ensure imgs is annotated since it's a list; otherwise type inference assumes Dict[str, str].

            run_kwargs: Dict[str, Any] = {"task": task}

            if img is not None:
                run_kwargs["img"] = img
            if imgs is not None:
                run_kwargs["imgs"] = imgs

            result = self.agent_rearrange.run(**run_kwargs)

            # Run drift detection if configured
            if self.drift_agent is not None:
                with self._drift_lock:
                    result = self._run_drift_detection(
                        task, result, run_kwargs
                    )

            self._autosave_conversation()

            return result

        except Exception as e:
            self._autosave_conversation()

            logger.error(
                f"An error occurred while executing the task: {e}"
            )
            raise e

    def run_stream(
        self,
        task: str,
        img: Optional[str] = None,
        with_events: bool = False,
        **kwargs,
    ):
        """Stream tokens from each agent in sequence as they are generated.

        Delegates to ``AgentRearrange.run_stream``.

        Args:
            task: Initial task passed to the first agent.
            img: Optional image input forwarded to every agent.
            with_events: When False (default), yield plain token strings.
                When True, yield structured event dicts (``agent_start``,
                ``token``, ``agent_end``) — useful for UIs that need to
                render per-agent panels.

        Note: ``max_loops > 1`` and ``drift_detection`` are not applied in
        streaming mode. Use ``run()`` if you need those.

        Yields:
            str | dict: Plain token strings, or event dicts when
            ``with_events=True``.

        Example::

            for token in workflow.run_stream("Analyse NVDA"):
                print(token, end="", flush=True)
        """
        if with_events:
            for evt in self.agent_rearrange.run_stream(
                task=task, img=img, with_events=True, **kwargs
            ):
                yield evt
        else:
            for _name, token in self.agent_rearrange.run_stream(
                task=task, img=img, **kwargs
            ):
                yield token

    async def arun_stream(
        self,
        task: str,
        img: Optional[str] = None,
        with_events: bool = False,
        **kwargs,
    ):
        """Async generator version of run_stream — drop-in for FastAPI StreamingResponse.

        Args:
            task: Initial task passed to the first agent.
            img: Optional image input forwarded to every agent.
            with_events: When False (default), yield plain token strings.
                When True, yield structured event dicts (``agent_start``,
                ``token``, ``agent_end``).

        Yields:
            str | dict: Plain token strings, or event dicts when
            ``with_events=True``.
        """
        if with_events:
            async for evt in self.agent_rearrange.arun_stream(
                task=task, img=img, with_events=True, **kwargs
            ):
                yield evt
        else:
            async for (
                _name,
                token,
            ) in self.agent_rearrange.arun_stream(
                task=task, img=img, **kwargs
            ):
                yield token

    def __call__(self, task: str, *args, **kwargs):
        """
        Allows the SequentialWorkflow instance to be called as a function.

        Args:
            task (str): The task for the agents to execute.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            str: The final result after processing through all agents.
        """
        return self.run(task, *args, **kwargs)

    def run_batched(self, tasks: List[str]) -> List[str]:
        """
        Executes a batch of tasks through the agents in the dynamically constructed flow.

        Args:
            tasks (List[str]): A list of tasks for the agents to execute.

        Returns:
            List[str]: A list of final results after processing through all agents.

        Raises:
            ValueError: If tasks is None, empty, or contains non-string elements.
            Exception: If any error occurs during task execution.
        """
        if not tasks or not all(
            isinstance(task, str) for task in tasks
        ):
            raise ValueError(
                "Tasks must be a non-empty list of strings"
            )

        try:
            # One clone per task, a reused instance carries every earlier transcript
            return [
                self._run_isolated_task(task)
                for task in tasks
            ]
        except Exception as e:
            logger.error(
                f"An error occurred while executing the batch of tasks: {e}"
            )
            raise

    async def run_async(self, task: str) -> str:
        """
        Executes the specified task through the agents in the dynamically constructed flow asynchronously.

        Args:
            task (str): The task for the agents to execute.

        Returns:
            str: The final result after processing through all agents.

        Raises:
            ValueError: If task is None or not a string.
            Exception: If any error occurs during task execution.
        """
        if not task or not isinstance(task, str):
            raise ValueError("Task must be a non-empty string")

        try:
            return await asyncio.to_thread(
                self._run_isolated_task, task=task
            )
        except Exception as e:
            logger.error(
                f"An error occurred while executing the task asynchronously: {e}"
            )
            raise

    async def run_concurrent(self, tasks: List[str]) -> List[str]:
        """
        Executes a batch of tasks through the agents in the dynamically constructed flow concurrently.

        Args:
            tasks (List[str]): A list of tasks for the agents to execute.

        Returns:
            List[str]: A list of final results after processing through all agents.

        Raises:
            ValueError: If tasks is None, empty, or contains non-string elements.
            Exception: If any error occurs during task execution.
        """
        if not tasks or not all(
            isinstance(task, str) for task in tasks
        ):
            raise ValueError(
                "Tasks must be a non-empty list of strings"
            )

        try:
            with ContextThreadPoolExecutor(
                max_workers=os.cpu_count()
            ) as executor:
                results = [
                    executor.submit(
                        self._run_isolated_task,
                        task,
                    )
                    for task in tasks
                ]
                return [
                    result.result()
                    for result in as_completed(results)
                ]
        except Exception as e:
            logger.error(
                f"An error occurred while executing the batch of tasks concurrently: {e}"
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
