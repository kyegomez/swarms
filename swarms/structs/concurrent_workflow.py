import asyncio
import atexit
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Coroutine, List, Optional, Union

from swarms.structs.agent import Agent, reset_agents
from swarms.structs.comms_channel import (
    CommsChannel,
    claim_agents,
)
from swarms.structs.context_utils import agent_answer
from swarms.structs.conversation import Conversation
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_error,
    capture_init,
    trace_run,
)
from swarms.utils.formatter import formatter
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.loguru_logger import initialize_logger
from swarms.utils.workspace_manager import WorkspaceManager

logger = initialize_logger(log_folder="concurrent_workflow")

# Kept to tell when run or arun has been replaced on Agent, a subclass or an instance.
AGENT_RUN, AGENT_ARUN = Agent.run, Agent.arun

# Loops no run is using, by process id: a forked child must not touch its parent's loops.
_idle_loops = defaultdict(list)


def _close_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel what is left on a loop, wait for it, and close the loop."""
    tasks = asyncio.all_tasks(loop)
    for task in tasks:
        task.cancel()
    loop.run_until_complete(
        asyncio.wait(tasks) if tasks else asyncio.sleep(0)
    )
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


@atexit.register
def _close_idle_loops() -> None:
    """Close this process's idle loops."""
    while _idle_loops[os.getpid()]:
        _close_loop(_idle_loops[os.getpid()].pop())


def _run_on_idle_loop(coro: Coroutine) -> Any:
    """Run a coroutine like asyncio.run, but keep the loop, and its open connections, for the next run."""
    idle = _idle_loops[os.getpid()]
    try:
        loop = idle.pop()
    except IndexError:
        loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(coro)
    except BaseException:
        _close_loop(loop)
        raise
    idle.append(loop)
    return result


class ConcurrentWorkflow:
    """
    A concurrent workflow system for running multiple agents simultaneously.

    This class provides a framework for executing multiple agents concurrently on the same task,
    with optional dashboard monitoring, streaming callbacks, and various output formatting options.
    It uses ThreadPoolExecutor to manage concurrent execution and provides real-time status
    tracking for each agent.

    Attributes:
        id (str): Unique identifier for the workflow instance
        name (str): Human-readable name for the workflow
        description (str): Description of the workflow's purpose
        agents (List[Union[Agent, Callable]]): List of agents to execute concurrently
        output_type (str): Format for output formatting (e.g., "dict-all-except-first")
        max_loops (int): Maximum number of execution loops (currently unused)
        show_dashboard (bool): Whether to display real-time dashboard during execution
        agent_statuses (dict): Dictionary tracking status and output of each agent
        autosave (bool): Whether to persist conversation history to the workflow
            workspace directory after each run. Defaults to False
        verbose (bool): Whether to emit debug-level logging for workspace and
            autosave operations
        on_error (str): Failure policy for an agent that raises. ``"store"``
            records the error string as that agent's output and lets the other
            agents finish; ``"raise"`` propagates the exception and aborts the run
        max_workers (Optional[int]): Most agents running at once. Agent calls
            are network-bound, so this defaults to ``len(agents)`` rather
            than deriving from CPU count.
        swarm_workspace_dir (Optional[str]): Resolved workspace directory used for
            autosave, or None when autosave is disabled or setup failed
        conversation (Conversation): Conversation object for storing agent interactions

    Methods:
        run: Execute all agents concurrently on a given task
        batch_run: Execute workflow on multiple tasks sequentially
        run_with_dashboard: Execute agents with real-time dashboard monitoring
        cleanup: Clean up resources and connections
        fix_agents: Configure agents for dashboard mode
        reliability_check: Validate workflow configuration
        display_agent_dashboard: Display real-time dashboard

    Example:
        >>> from swarms import Agent, ConcurrentWorkflow
        >>>
        >>> # Create agents
        >>> agent1 = Agent(agent_name="Agent1", model_name="gpt-5.4")
        >>> agent2 = Agent(agent_name="Agent2", model_name="gpt-5.4")
        >>>
        >>> # Create workflow
        >>> workflow = ConcurrentWorkflow(
        ...     agents=[agent1, agent2],
        ...     show_dashboard=True
        ... )
        >>>
        >>> # Run workflow
        >>> result = workflow.run("Analyze this data")
    """

    def __init__(
        self,
        id: str = None,
        name: str = "ConcurrentWorkflow",
        description: str = "Execution of multiple agents concurrently",
        agents: List[Union[Agent, Callable]] = None,
        output_type: str = "dict-all-except-first",
        max_loops: int = 1,
        show_dashboard: bool = False,
        autosave: bool = False,
        verbose: bool = False,
        on_error: str = "store",
        max_workers: Optional[int] = None,
        channel: Optional[CommsChannel] = None,
    ):
        """
        Initialize a ConcurrentWorkflow.

        Args:
            id (str, optional): Unique identifier for this workflow instance.
                Generated automatically when omitted.
            name (str): Human-readable name for the workflow.
            description (str): Description of the workflow's purpose.
            agents (List[Union[Agent, Callable]], optional): Agents to execute
                concurrently on each task. Must be non-empty; validated by
                :meth:`reliability_check`.
            output_type (str): Output formatting mode passed to
                ``history_output_formatter`` (e.g. ``"dict-all-except-first"``).
            max_loops (int): Maximum number of execution loops. Currently unused.
            show_dashboard (bool): Whether to display a real-time dashboard during
                execution. Enabling this disables per-agent stdout printing to
                avoid conflicting with the dashboard.
            autosave (bool): Whether to persist conversation history to the
                workflow workspace directory after each run. Defaults to
                False.
            verbose (bool): Whether to emit debug-level logging for workspace and
                autosave operations.
            on_error (str): Failure policy for an agent that raises. ``"store"``
                records the error string as that agent's output and lets the
                remaining agents finish; ``"raise"`` propagates the exception and
                aborts the run.
            max_workers (Optional[int]): Most agents running at once. Agent
                calls are network-bound rather than CPU-bound, so when omitted
                every agent runs at once. Set it to throttle large rosters.

        Raises:
            ValueError: If no agents are provided or the agents list is empty.
        """
        self.id = id or generate_id("concurrent-workflow")
        self.name = name
        self.description = description
        self.agents = agents
        self.max_loops = max_loops
        self.output_type = output_type
        self.show_dashboard = show_dashboard
        self.autosave = autosave
        self.verbose = verbose
        self.on_error = on_error
        self.max_workers = max_workers

        # Initialize agent statuses if agents are provided
        if agents is not None:
            self.agent_statuses = {
                agent.agent_name: {"status": "pending", "output": ""}
                for agent in agents
            }
        else:
            self.agent_statuses = {}

        self.reliability_check()
        self.channel = channel
        claim_agents(self.agents, channel, self.name)
        self.conversation = Conversation(
            name=f"concurrent_workflow_name_{self.name}_id_{self.id}_conversation",
            channel=channel,
        )

        if self.show_dashboard is True:
            self.agents = self.fix_agents()

        self.workspace = WorkspaceManager(
            self,
            name=self.name or "concurrent-workflow",
            verbose=self.verbose,
            enabled=self.autosave,
        )
        self.swarm_workspace_dir = self.workspace.dir

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def fix_agents(self):
        """
        Configure agents for dashboard mode.

        Disables printing for all agents when dashboard mode is enabled to prevent
        console output conflicts with the dashboard display.

        Returns:
            List[Union[Agent, Callable]]: The configured list of agents.
        """
        if self.show_dashboard is True:
            for agent in self.agents:
                agent.print_on = False
        return self.agents

    def _resolve_max_workers(self) -> int:
        """
        Determine the thread pool size for concurrent agent execution.

        Each submitted task is one agent's LLM call, which is network-bound, so
        CPU count is not the limiting factor. The pool never receives more than
        ``len(self.agents)`` tasks, making that the natural size. Pass
        max_workers to throttle against provider rate limits.

        Returns:
            int: Number of worker threads to use, at least 1.
        """
        if self.max_workers is not None:
            return max(1, self.max_workers)
        return max(1, len(self.agents))

    def reliability_check(self):
        """
        Validate workflow configuration.

        Performs various validation checks to ensure the workflow is properly configured:
        - Checks that agents are provided
        - Validates that agents list is not empty
        - Warns if only one agent is provided (concurrent execution not beneficial)

        Raises:
            ValueError: If no agents are provided or agents list is empty.
            Exception: If any other validation error occurs.
        """
        try:
            if not self.agents or len(self.agents) == 0:
                raise ValueError(
                    "ConcurrentWorkflow: No agents provided"
                )
            if len(self.agents) == 1:
                logger.warning(
                    "ConcurrentWorkflow: Only one agent provided; concurrent execution may not be beneficial."
                )

        except Exception as e:
            logger.error(
                f"ConcurrentWorkflow: Reliability check failed: {e}"
            )
            raise

    def display_agent_dashboard(
        self,
        title: str = "ConcurrentWorkflow Dashboard",
        is_final: bool = False,
    ):
        """
        Display real-time dashboard showing agent status and outputs.

        Creates and displays a dashboard showing the current status and output
        of each agent in the workflow. This is used for monitoring concurrent execution.

        Args:
            title (str): Title to display for the dashboard. Defaults to "ConcurrentWorkflow Dashboard".
            is_final (bool): Whether this is the final dashboard display. Defaults to False.
        """
        agents_data = [
            {
                "name": agent.agent_name,
                "status": self.agent_statuses[agent.agent_name][
                    "status"
                ],
                "output": self.agent_statuses[agent.agent_name][
                    "output"
                ],
            }
            for agent in self.agents
        ]
        formatter.print_agent_dashboard(agents_data, title, is_final)

    def run_with_dashboard(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Execute agents with dashboard monitoring.

        Runs all agents concurrently while displaying a real-time dashboard that shows
        the status and output of each agent. This method provides visual feedback during
        execution and supports streaming callbacks for real-time updates.

        Args:
            task (str): The task to be executed by all agents.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.
                Called with (agent_name, chunk, is_final) parameters.

        Returns:
            Union[Dict, List, str]: Formatted conversation history based on output_type.
        """
        display = (
            self.display_agent_dashboard
            if self.show_dashboard
            else lambda *args, **kwargs: None
        )

        def run_agent_with_status(
            agent, task, img, imgs, streaming_callback
        ):
            status = self.agent_statuses[agent.agent_name]
            status["status"] = "running"
            display()
            last_update_time = [0]

            def dashboard_callback(name, chunk, is_final):
                if chunk and not is_final:
                    status["output"] += chunk
                    if time.time() - last_update_time[0] >= 0.1:
                        display()
                        last_update_time[0] = time.time()
                if streaming_callback:
                    streaming_callback(name, chunk, is_final)

            try:
                output = self._run_agent_with_streaming(
                    agent, task, img, imgs, dashboard_callback
                )
            except Exception as e:
                status.update(status="error", output=f"Error: {e}")
                display()
                raise
            status.update(status="completed", output=output)
            display()
            return output

        try:
            for agent in self.agents:
                self.agent_statuses[agent.agent_name] = {
                    "status": "pending",
                    "output": "",
                }
            display()
            result = self._run(
                task,
                img,
                imgs,
                streaming_callback,
                run_agent_with_status,
            )
            display(
                "Final ConcurrentWorkflow Dashboard", is_final=True
            )
            return result
        finally:
            if self.show_dashboard:
                formatter.stop_dashboard()

    def _run(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
        run_agent: Optional[Callable] = None,
    ):
        """
        Execute agents concurrently.

        Internal method that runs all agents concurrently using ThreadPoolExecutor.
        This is the core execution logic for both the plain and the dashboard runs.

        Args:
            task (str): The task to be executed by all agents.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.
            run_agent (Optional[Callable]): Runs one agent, with the same arguments as
                :meth:`_run_agent_with_streaming`, which is the default. The dashboard
                passes one that updates each agent's status.

        Returns:
            Union[Dict, List, str]: Formatted conversation history based on output_type.
        """
        self.conversation.add(role="User", content=task)
        run_agent = run_agent or self._run_agent_with_streaming

        with ContextThreadPoolExecutor(
            max_workers=self._resolve_max_workers()
        ) as executor:
            futures = [
                executor.submit(
                    run_agent,
                    agent,
                    task,
                    img,
                    imgs,
                    streaming_callback,
                )
                for agent in self.agents
            ]

            if self.on_error == "raise":
                try:
                    for future in as_completed(futures):
                        future.result()
                finally:
                    # Queued agents are dropped; the pool still waits for running ones.
                    for future in futures:
                        future.cancel()

            for future, agent in zip(futures, self.agents):
                try:
                    outcome = future.result()
                except Exception as error:
                    outcome = error
                self._record_outcome(agent, outcome)

        return history_output_formatter(
            conversation=self.conversation, type=self.output_type
        )

    def _record_outcome(
        self, agent: Union[Agent, Callable], outcome: Any
    ) -> None:
        """
        Add one agent's answer or failure to the conversation.

        Args:
            agent (Union[Agent, Callable]): The agent that ran.
            outcome (Any): What the agent returned, or the exception it raised.

        Raises:
            BaseException: The agent's exception, when on_error is "raise".
        """
        if not isinstance(outcome, BaseException):
            self.conversation.add(
                role=agent.agent_name,
                content=agent_answer(agent, fallback=outcome),
            )
            return

        if self.on_error == "raise" or not isinstance(
            outcome, Exception
        ):
            raise outcome

        # Track the swallowed per-agent failure so it isn't lost.
        capture_error(
            outcome,
            self,
            name="ConcurrentWorkflow.agent_error",
            agent=getattr(agent, "agent_name", None),
        )
        logger.error(f"Agent {agent.agent_name} failed: {outcome}")
        self.conversation.add(
            role=f"{agent.agent_name} (failed)",
            content=f"Error: {outcome}",
        )

    def _runs_on_event_loop(self) -> bool:
        """
        Decide whether this run can await every agent on one event loop.

        Returns:
            bool: True when no event loop is running in this thread and every
                agent is an Agent that uses its own run and arun.
        """
        try:
            asyncio.get_running_loop()
            return False
        except RuntimeError:
            pass

        return all(
            isinstance(agent, Agent)
            and type(agent).run is AGENT_RUN
            and type(agent).arun is AGENT_ARUN
            and not {"run", "arun"} & vars(agent).keys()
            for agent in self.agents
        )

    async def _arun(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Execute agents concurrently on the running event loop.

        Args:
            task (str): The task to be executed by all agents.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.

        Returns:
            Union[Dict, List, str]: Formatted conversation history based on output_type.
        """
        limit = self._resolve_max_workers()
        # A blocking step inside an agent still gets its own thread, as on the thread path.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=limit)
        )
        self.conversation.add(role="User", content=task)
        semaphore = asyncio.Semaphore(limit)

        async def run_agent(agent: Agent) -> Any:
            async with semaphore:
                return await self._arun_agent_with_streaming(
                    agent, task, img, imgs, streaming_callback
                )

        tasks = [
            asyncio.ensure_future(run_agent(agent))
            for agent in self.agents
        ]
        try:
            outcomes = await asyncio.gather(
                *tasks, return_exceptions=self.on_error != "raise"
            )
        finally:
            for pending in tasks:
                pending.cancel()

        for agent, outcome in zip(self.agents, outcomes):
            self._record_outcome(agent, outcome)

        return history_output_formatter(
            conversation=self.conversation, type=self.output_type
        )

    async def _arun_agent_with_streaming(
        self,
        agent: Agent,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Await a single agent with streaming support.

        Args:
            agent (Agent): The agent to execute.
            task (str): The task to be executed by the agent.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.

        Returns:
            str: The output from the agent.

        Raises:
            Exception: If the agent execution fails.
        """
        if streaming_callback is None:
            return await agent.arun(task=task, img=img, imgs=imgs)

        def emit(chunk: str, is_final: bool) -> None:
            try:
                streaming_callback(agent.agent_name, chunk, is_final)
            except Exception as callback_error:
                logger.warning(
                    f"Streaming callback failed for {agent.agent_name}: {str(callback_error)}"
                )

        def agent_streaming_callback(chunk: str) -> None:
            if chunk is not None:
                emit(chunk, False)

        try:
            output = await agent.arun(
                task=task,
                img=img,
                imgs=imgs,
                streaming_callback=agent_streaming_callback,
            )
        except Exception as e:
            logger.error(f"Agent {agent.agent_name} failed: {str(e)}")
            emit(f"Error: {str(e)}", True)
            raise

        emit("", True)
        return output

    def _run_agent_with_streaming(
        self,
        agent: Union[Agent, Callable],
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Run single agent with streaming support.

        Executes a single agent with optional streaming callback support.
        Handles errors gracefully and ensures completion callbacks are called.

        Args:
            agent (Union[Agent, Callable]): The agent to execute.
            task (str): The task to be executed by the agent.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.

        Returns:
            str: The output from the agent.

        Raises:
            Exception: If the agent execution fails.
        """
        if streaming_callback is None:
            return agent.run(task=task, img=img, imgs=imgs)

        def agent_streaming_callback(chunk: str):
            try:
                # Safely call the streaming callback
                if streaming_callback and chunk is not None:
                    streaming_callback(agent.agent_name, chunk, False)
            except Exception as callback_error:
                logger.warning(
                    f"Streaming callback failed for {agent.agent_name}: {str(callback_error)}"
                )

        try:
            output = agent.run(
                task=task,
                img=img,
                imgs=imgs,
                streaming_callback=agent_streaming_callback,
            )
            # Ensure completion callback is called even if there were issues
            try:
                streaming_callback(agent.agent_name, "", True)
            except Exception as callback_error:
                logger.warning(
                    f"Completion callback failed for {agent.agent_name}: {str(callback_error)}"
                )
            return output
        except Exception as e:
            error_msg = f"Agent {agent.agent_name} failed: {str(e)}"
            logger.error(error_msg)
            # Try to send error through callback
            try:
                streaming_callback(
                    agent.agent_name, f"Error: {str(e)}", True
                )
            except Exception as callback_error:
                logger.warning(
                    f"Error callback failed for {agent.agent_name}: {str(callback_error)}"
                )
            raise

    @trace_run(
        "ConcurrentWorkflow.run", input_params=("task", "img", "imgs")
    )
    def run(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Execute all agents concurrently.

        Main entry point for running the concurrent workflow. Executes all agents
        simultaneously on the given task, with optional dashboard monitoring and
        streaming callbacks. Automatically cleans up resources after execution.

        Agents are awaited on one event loop, so a model call holds no thread
        while it waits. The run uses one thread per agent instead when the
        dashboard is on, when an event loop is already running in the calling
        thread, or when an agent is not a plain Agent.

        Args:
            task (str): The task to be executed by all agents.
            img (Optional[str]): Single image path for agents that support image input.
            imgs (Optional[List[str]]): List of image paths for agents that support multiple images.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.
                Called with (agent_name, chunk, is_final) parameters.

        Returns:
            Union[Dict, List, str]: Formatted conversation history based on output_type.

        Example:
            >>> workflow = ConcurrentWorkflow(agents=[agent1, agent2])
            >>> result = workflow.run("Analyze this data")
        """
        self.conversation.reset()
        reset_agents(self.agents)
        try:
            if self.show_dashboard:
                result = self.run_with_dashboard(
                    task, img, imgs, streaming_callback
                )
            elif self._runs_on_event_loop():
                result = _run_on_idle_loop(
                    self._arun(task, img, imgs, streaming_callback)
                )
            else:
                result = self._run(
                    task, img, imgs, streaming_callback
                )

            return result
        finally:
            self.workspace.save_conversation()

    def batch_run(
        self,
        tasks: List[str],
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ):
        """
        Execute workflow on multiple tasks sequentially.

        Runs the concurrent workflow on multiple tasks one after another.
        Each task is executed with all agents running concurrently, but the tasks
        themselves are processed sequentially.

        Every task starts on an emptied conversation, so a result holds that
        task's messages and nothing from the tasks before it. The workflow's own
        history is put back afterwards, as it was before the batch.

        Args:
            tasks (List[str]): List of tasks to be executed.
            imgs (Optional[List[str]]): List of image paths corresponding to each task.
            streaming_callback (Optional[Callable[[str, str, bool], None]]): Callback function for streaming updates.

        Returns:
            List[Union[Dict, List, str]]: List of results for each task.

        Example:
            >>> workflow = ConcurrentWorkflow(agents=[agent1, agent2])
            >>> results = workflow.batch_run(["Task 1", "Task 2", "Task 3"])
        """
        results = []
        history_before = self.conversation.conversation_history
        try:
            for idx, task in enumerate(tasks):
                img = None
                if imgs is not None and idx < len(imgs):
                    img = imgs[idx]
                results.append(
                    self.run(
                        task=task,
                        img=img,
                        streaming_callback=streaming_callback,
                    )
                )
        finally:
            self.conversation.clear()
            self.conversation.conversation_history = history_before
        return results

    @property
    def usage(self) -> dict:
        """
        Provider token usage summed over every agent this structure holds.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
