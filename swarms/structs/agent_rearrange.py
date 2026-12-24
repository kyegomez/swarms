import asyncio
import contextlib
import copy
from concurrent.futures import as_completed
from typing import Any, Dict, List, Optional, get_args

from swarms.structs.agent import Agent
from swarms.structs.comms_channel import (
    CommsChannel,
    claim_agents,
)
from swarms.structs.context_utils import (
    agent_answer,
    messages_for,
    split_last_turn,
)
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import run_concurrently
from swarms.structs.ma_blocks import find_agent_by_name
from swarms.structs.serialization import SerializableMixin
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.utils.any_to_str import any_to_str
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager


def _split_steps(segments: List[str]) -> List[List[str]]:
    """Split arrow segments into their comma-separated agent names.

    Args:
        segments (List[str]): Flow segments, already split on the arrow.

    Returns:
        List[List[str]]: One inner list of agent names per segment.
    """
    return [
        [name.strip() for name in seg.split(",") if name.strip()]
        for seg in segments
    ]


class _SwarmMember:
    """
    A nested swarm that a flow runs like an agent.

    Args:
        swarm (Any): A structure with a name and a run method that takes a task.
    """

    def __init__(self, swarm: Any):
        name = getattr(swarm, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"{type(swarm).__name__} needs a name to appear in a flow"
            )
        self.swarm = swarm
        self.name = name
        self.agent_name = name

    def run(
        self,
        task: str = None,
        messages: Optional[List[Dict[str, str]]] = None,
        img: str = None,
        *args,
        **kwargs,
    ) -> str:
        """
        Run the swarm on the conversation so far, flattened into one task.

        Args:
            task (str): The newest turn of the shared conversation.
            messages (Optional[List[Dict[str, str]]]): The earlier turns.
            img (str): Optional image input.

        Returns:
            str: The swarm's output.
        """
        turns = [
            (
                f"{self.name}: {m['content']}"
                if m["role"] == "assistant"
                else m["content"]
            )
            for m in messages or []
        ]
        text = "\n\n".join([*turns, task or ""]).strip()
        if img is not None:
            kwargs["img"] = img
        output = self.swarm.run(text, *args, **kwargs)
        return (
            output if isinstance(output, str) else any_to_str(output)
        )

    async def arun_stream(
        self,
        task: str = None,
        messages: Optional[List[Dict[str, str]]] = None,
        img: str = None,
        **kwargs,
    ):
        """
        Yield the swarm's whole output as one chunk.

        Args:
            task (str): The newest turn of the shared conversation.
            messages (Optional[List[Dict[str, str]]]): The earlier turns.
            img (str): Optional image input.

        Returns:
            AsyncIterator[str]: A single chunk holding the output.
        """
        yield await asyncio.to_thread(
            self.run, task, messages, img, **kwargs
        )


def _as_member(member: Any) -> Any:
    """
    Wrap a swarm so the flow can run it, leaving agents as they are.

    Args:
        member (Any): An agent, or a swarm with a name and a run method.

    Returns:
        Any: The agent itself, or the wrapped swarm.
    """
    if hasattr(member, "agent_name"):
        return member
    return _SwarmMember(member)


# Derived from the Literal so it cannot drift from HistoryOutputType
_VALID_OUTPUT_TYPES = set(get_args(OutputType))


class AgentRearrange(SerializableMixin):
    """Run agents and nested swarms in the order a flow string gives.

    In the flow, an arrow separates steps that run one after another,
    and a comma separates names that run at the same time in one step.

    Args:
        id (Optional[str]): Unique id, generated when not given.
        name (str): Name of the swarm.
        description (str): What the swarm is for.
        agents (List[Any]): The agents and nested swarms the flow names.
        flow (str): The execution order, such as "A -> B, C".
        max_loops (int): How many times to run the whole flow.
        verbose (bool): Log each step.
        output_type (OutputType): Format of the returned conversation.
        autosave (bool): Save the conversation to the workspace when
            run finishes.
        team_awareness (bool): Start the conversation with the flow
            structure.
        collab_prompt (Optional[str]): System text given to every agent.
        channel (Optional[CommsChannel]): Channel the swarm posts to in
            place of its agents.

    Raises:
        ValueError: The agents, flow or output_type is invalid, or two
            different agents share a name.
    """

    def __init__(
        self,
        id: Optional[str] = None,
        name: str = "AgentRearrange",
        description: str = "A swarm of agents for rearranging tasks.",
        agents: List[Any] = None,
        flow: str = None,
        max_loops: int = 1,
        verbose: bool = False,
        output_type: OutputType = "all",
        autosave: bool = False,
        team_awareness: bool = False,
        collab_prompt: Optional[str] = None,
        channel: Optional[CommsChannel] = None,
    ):
        self.name = name
        self.description = description
        self.id = id or generate_id("agent-rearrange")
        self.agents = [_as_member(a) for a in agents or []]
        self.flow = flow if flow is not None else ""
        self.verbose = verbose
        self.max_loops = max_loops if max_loops > 0 else 1
        self.output_type = output_type
        self.autosave = autosave
        self.team_awareness = team_awareness
        self.collab_prompt = collab_prompt
        self.channel = channel

        # Reliability check ensures the system is configured correctly before running
        self.reliability_check()

        # Claim agents ensures that the agents are registered and ready to use
        claim_agents(self.agents, channel, self.name)
        self._reset_conversation()

        self.workspace = WorkspaceManager(
            self,
            name=self.name or "agent-rearrange",
            verbose=self.verbose,
            enabled=self.autosave,
        )

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def reliability_check(self):
        """Check the agents, flow and output_type before any run.

        Raises:
            ValueError: A setting is missing or invalid, or two different
                agents share a name.
        """
        if self.agents is None or len(self.agents) == 0:
            raise ValueError("Agents list cannot be None or empty")

        self._require_unique_agent_names()

        if self.flow is None or self.flow == "":
            raise ValueError("flow cannot be None or empty")

        if not all(self.steps):
            raise ValueError(f"flow {self.flow!r} has an empty step")

        if self.output_type is None or self.output_type == "":
            raise ValueError("output_type cannot be None or empty")

        if self.output_type not in _VALID_OUTPUT_TYPES:
            raise ValueError(
                f"output_type must be one of "
                f"{sorted(_VALID_OUTPUT_TYPES)}; got {self.output_type!r}"
            )

    def _require_unique_agent_names(self) -> None:
        """Reject two different members that share a name.

        Steps run by name, so a repeated name would run only the first
        member for every step that names it. The same member listed
        twice is allowed.

        Raises:
            ValueError: Two different members have the same name.
        """
        owners: Dict[str, Any] = {}

        for member in self.agents:
            # Each nested swarm gets a new wrapper, so compare what was passed
            source = (
                member.swarm
                if isinstance(member, _SwarmMember)
                else member
            )

            if (
                owners.setdefault(member.agent_name, source)
                is not source
            ):
                raise ValueError(
                    f"Two different agents are named '{member.agent_name}'. "
                    "AgentRearrange runs each step by name, so only the "
                    "first of them would run. Give each one its own name."
                )

    def set_custom_flow(self, flow: str):
        """Set a new flow, keeping the old one if it fails validation.

        Args:
            flow (str): The new flow pattern.

        Raises:
            ValueError: The new flow is invalid.
        """
        previous_flow = self.flow
        self.flow = flow
        try:
            self.validate_flow()
        except ValueError:
            self.flow = previous_flow
            raise
        self._log("info", f"Custom flow set: {flow}")

    def explain(self, return_str: bool = False) -> Optional[str]:
        """Print or return the execution plan without running any agent.

        Args:
            return_str (bool): Return the plan instead of printing it.

        Returns:
            Optional[str]: The plan when return_str is True, else None.

        Raises:
            ValueError: The flow is invalid.
        """
        self.validate_flow()

        total_invocations = 0
        rows: List[tuple] = []
        for i, agent_names in enumerate(self.steps, start=1):
            total_invocations += len(agent_names)
            label = ", ".join(agent_names)
            if len(agent_names) == 1:
                kind = "[sequential]"
            else:
                kind = f"[parallel, {len(agent_names)} agents]"
            rows.append((i, label, kind))

        width = max((len(label) for _, label, _ in rows), default=0)
        lines: List[str] = [f"Flow: {self.flow}", ""]
        for i, label, kind in rows:
            lines.append(f"Step {i}: {label:<{width}}  {kind}")
        lines.append("")
        lines.append(
            f"{len(self.steps)} steps, {total_invocations} agent invocations "
            f"across {self.max_loops} loop(s)."
        )

        plan = "\n".join(lines)
        if return_str:
            return plan
        print(plan)
        return None

    def add_agent(self, agent: Any):
        """
        Adds an agent, or a nested swarm, to the swarm.

        Args:
            agent (Any): The agent or swarm to be added.

        Raises:
            ValueError: A swarm has no name.
        """
        agent = _as_member(agent)
        self._log(
            "info", f"Adding agent {agent.agent_name} to the swarm."
        )
        self.agents.append(agent)

    def remove_agent(self, agent_name: str):
        """
        Removes an agent from the swarm.

        Args:
            agent_name (str): The name of the agent to be removed.

        Raises:
            ValueError: No agent has that name.
        """
        agent = find_agent_by_name(self.agents, agent_name)
        self._log(
            "info", f"Removing agent {agent_name} from the swarm."
        )
        self.agents.remove(agent)

    def add_agents(self, agents: List[Any]):
        """
        Adds multiple agents, or nested swarms, to the swarm.

        Args:
            agents (List[Any]): The agents or swarms to be added.

        Raises:
            ValueError: A swarm has no name.
        """
        self.agents.extend(_as_member(a) for a in agents)

    @property
    def steps(self) -> List[List[str]]:
        """The flow as steps, each a list of agent names that run together.

        Cached until flow changes.

        Returns:
            List[List[str]]: One list of names per arrow-separated step.
        """
        if getattr(self, "_steps_for", None) != self.flow:
            self._steps = _split_steps((self.flow or "").split("->"))
            self._steps_for = self.flow
        return self._steps

    def validate_flow(self):
        """Check that every step of the flow names registered agents.

        Returns:
            bool: True when the flow is valid.

        Raises:
            ValueError: The flow is empty, has an empty step or names an
                unregistered agent.
        """
        if not self.flow or not self.flow.strip():
            raise ValueError("flow cannot be empty")

        for raw_step, agent_names in zip(
            self.flow.split("->"), self.steps
        ):
            if not agent_names:
                raise ValueError(
                    f"Empty agent name in flow segment {raw_step!r}"
                )
            for agent_name in agent_names:
                try:
                    find_agent_by_name(self.agents, agent_name)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Agent '{agent_name}' is not registered."
                    )

        self._log("info", f"Flow: {self.flow} is valid.")
        return True

    def _get_sequential_awareness(
        self,
        agent_name: str,
        steps: List[List[str]],
        task_idx: int = None,
    ) -> str:
        """Describe the steps just before and after an agent's step.

        Args:
            agent_name (str): The agent to describe.
            steps (List[List[str]]): The parsed flow, including any
                custom_tasks splice.
            task_idx (int, optional): The step's index. When given, it is used
                instead of a search by name, so a repeated agent gets the
                right position.

        Returns:
            str: The awareness line, or an empty string.
        """
        if task_idx is not None:
            position = task_idx
        else:
            position = next(
                (
                    i
                    for i, names in enumerate(steps)
                    if agent_name in names
                ),
                None,
            )

        if position is None:
            return ""

        parts = []
        if position > 0:
            parts.append(
                f"Agent ahead: {', '.join(steps[position - 1])}"
            )
        if position < len(steps) - 1:
            parts.append(
                f"Agent behind: {', '.join(steps[position + 1])}"
            )

        if parts:
            return f"Sequential awareness: {' | '.join(parts)}"
        return ""

    def _get_sequential_flow_info(self) -> str:
        """
        Gets information about the overall sequential flow structure.

        Returns:
            str: A string describing the sequential flow structure.
        """
        if not self.flow or "->" not in self.flow:
            return ""

        steps = self.steps
        flow_info = []

        for i, agent_names in enumerate(steps):
            if not agent_names:
                continue
            line = f"Step {i + 1}: {', '.join(agent_names)}"
            if i > 0:
                line += f" (follows: {', '.join(steps[i - 1])})"
            if i < len(steps) - 1:
                line += f" (leads to: {', '.join(steps[i + 1])})"
            flow_info.append(line)

        if flow_info:
            return "Sequential Flow Structure:\n" + "\n".join(
                flow_info
            )
        return ""

    def get_agent_sequential_awareness(self, agent_name: str) -> str:
        """
        Gets the sequential awareness information for a specific agent.

        Args:
            agent_name (str): The name of the agent to get awareness for.

        Returns:
            str: A string describing the agents ahead and behind in the sequence.
        """
        if not self.flow or "->" not in self.flow:
            return ""

        return self._get_sequential_awareness(agent_name, self.steps)

    def get_sequential_flow_structure(self) -> str:
        """
        Gets the overall sequential flow structure information.

        Returns:
            str: A string describing the complete sequential flow structure.
        """
        return self._get_sequential_flow_info()

    def _reset_conversation(self) -> None:
        """Start a fresh shared conversation, re-seeding team awareness."""
        self.conversation = Conversation(
            time_enabled=True,
            token_count=False,
            message_id_on=True,
            channel=self.channel,
        )

        if self.team_awareness is True:
            sequential_info = self._get_sequential_flow_info()
            if sequential_info:
                self.conversation.add("system", sequential_info)

    def _messages_for(
        self, agent_name: str, extra_system: Optional[str] = None
    ) -> tuple:
        """
        The shared conversation as typed turns for one agent.

        Args:
            agent_name: The agent about to run.
            extra_system: Per-agent guidance - collaboration rules, flow
                position - prepended as a system turn. It is not written to
                the shared conversation, so other agents never see it.

        Returns:
            A tuple of prior messages and task: the conversation prefix as
            chat messages, and the newest turn as this run's task.
        """
        prior, task = split_last_turn(
            messages_for(agent_name, self.conversation)
        )

        preamble = "\n\n".join(
            part
            for part in (self.collab_prompt, extra_system)
            if part
        )
        if preamble:
            prior = [{"role": "system", "content": preamble}] + prior

        return prior, task

    def _run_concurrent_workflow(
        self,
        agent_names: List[str],
        img: str = None,
        *args,
        **kwargs,
    ) -> Dict[str, str]:
        """Run one step's agents in parallel and record their answers.

        Args:
            agent_names (List[str]): The agents in this step.
            img (str, optional): Image input for every agent.
            *args: Ignored.
            **kwargs: Passed to each agent's run.

        Returns:
            Dict[str, str]: Each agent's answer, keyed by name.
        """
        self._log(
            "info", f"Running agents in parallel: {agent_names}"
        )

        agents_to_run = []
        missing = []
        for name in agent_names:
            try:
                agents_to_run.append(
                    find_agent_by_name(self.agents, name)
                )
            except (TypeError, ValueError):
                missing.append(name)
        if missing:
            raise ValueError(
                f"Agent(s) {missing} not registered in this AgentRearrange instance."
            )

        # Built per agent, not shared: each sees its own turns as `assistant`.
        results = [None] * len(agents_to_run)
        with ContextThreadPoolExecutor(
            max_workers=len(agents_to_run)
        ) as executor:
            future_to_index = {}
            for index, (agent, name) in enumerate(
                zip(agents_to_run, agent_names)
            ):
                prior, step_task = self._messages_for(name)
                future = executor.submit(
                    agent.run,
                    task=step_task,
                    messages=prior,
                    img=img,
                    **kwargs,
                )
                future_to_index[future] = index

            for future in as_completed(future_to_index):
                results[future_to_index[future]] = future.result()

        response_dict = {}
        for i, agent_name in enumerate(agent_names):
            result = results[i]

            # run() returns the agent's whole conversation by default, record the answer
            result = agent_answer(agents_to_run[i], fallback=result)

            self.conversation.add(agent_name, result)
            response_dict[agent_name] = result
            self._log("debug", f"Agent {agent_name} output: {result}")

        return response_dict

    def _run_sequential_workflow(
        self,
        agent_name: str,
        steps: List[List[str]],
        task_idx: int = None,
        img: str = None,
        *args,
        **kwargs,
    ) -> str:
        """Run one agent as its own step and record its answer.

        Args:
            agent_name (str): The agent to run.
            steps (List[List[str]]): The parsed flow, used to tell the agent
                which steps come before and after it.
            task_idx (int, optional): This step's index in steps.
            img (str, optional): Image input for the agent.
            *args: Passed to the agent's run.
            **kwargs: Passed to the agent's run.

        Returns:
            str: The agent's answer.
        """
        self._log("info", f"Running agent sequentially: {agent_name}")

        try:
            agent = find_agent_by_name(self.agents, agent_name)
        except (TypeError, ValueError):
            raise ValueError(
                f"Agent '{agent_name}' is not registered in this AgentRearrange instance."
            )

        # The system_prompt is baked into the LLM at build time, so assigning to it here never reaches the request.
        awareness_info = (
            self._get_sequential_awareness(
                agent_name, steps, task_idx=task_idx
            )
            if self.team_awareness
            else None
        )
        if awareness_info:
            self._log(
                "info",
                f"Added sequential awareness for {agent_name}: {awareness_info}",
            )

        prior, step_task = self._messages_for(
            agent_name, extra_system=awareness_info
        )
        current_task = agent.run(
            task=step_task,
            messages=prior,
            img=img,
            *args,
            **kwargs,
        )

        if not isinstance(current_task, str):
            current_task = any_to_str(current_task)

        # Record the answer: run() honours output_type, which defaults to the whole transcript.
        current_task = agent_answer(agent, fallback=current_task)

        self.conversation.add(agent.agent_name, current_task)

        return current_task

    def _run(
        self,
        task: str = None,
        img: str = None,
        custom_tasks: Dict[str, str] = None,
        *args,
        **kwargs,
    ):
        """Run the flow on a task, max_loops times.

        Args:
            task (str, optional): The task that starts the conversation.
            img (str, optional): Image input for every agent.
            custom_tasks (Dict[str, str], optional): Its first entry maps an
                agent in the flow to a step inserted just before it.
            *args: Unsupported; any value raises TypeError.
            **kwargs: Passed to each step.

        Returns:
            Any: The conversation, in the format output_type names.
        """
        # A reused instance would otherwise carry the previous task's transcript
        self._reset_conversation()

        self.conversation.add("User", task)

        # A raw copy, custom_tasks splices into it and self.steps stays unmutated
        tasks = self.flow.split("->")
        response_dict = {}

        self._log(
            "info", f"Starting task execution with {len(tasks)} steps"
        )

        # Handle custom tasks
        if custom_tasks is not None:
            self._log("info", "Processing custom tasks")
            c_agent_name, c_task = next(iter(custom_tasks.items()))
            position = tasks.index(c_agent_name)

            if position > 0:
                tasks[position - 1] += "->" + c_task
            else:
                tasks.insert(position, c_task)

        loop_count = 0
        while loop_count < self.max_loops:
            self._log(
                "info",
                f"Starting loop {loop_count + 1}/{self.max_loops}",
            )

            steps = _split_steps(tasks)

            for task_idx, agent_names in enumerate(steps):

                if len(agent_names) > 1:
                    # Concurrent processing - comma detected
                    concurrent_results = (
                        self._run_concurrent_workflow(
                            agent_names=agent_names,
                            img=img,
                            *args,
                            **kwargs,
                        )
                    )
                    response_dict.update(concurrent_results)

                else:
                    # Sequential processing
                    agent_name = agent_names[0]
                    result = self._run_sequential_workflow(
                        agent_name=agent_name,
                        steps=steps,
                        task_idx=task_idx,
                        img=img,
                        *args,
                        **kwargs,
                    )

                    # Use indexed key to preserve all outputs
                    if agent_name in response_dict:
                        response_dict[f"{agent_name}_{task_idx}"] = (
                            result
                        )
                    else:
                        response_dict[agent_name] = result

            loop_count += 1

        self._log("info", "Task execution completed")

        return history_output_formatter(
            conversation=self.conversation,
            type=self.output_type,
        )

    def _catch_error(self, e: Exception):
        """Log an error from the swarm run and re-raise it."""
        self._log(
            "error",
            f"AgentRearrange: Id: {self.id}, Name: {self.name}. An error occurred with your agent '{self.name}': Error: {e}. Traceback: {e.__traceback__}",
        )

        raise e

    @trace_run(
        "AgentRearrange.run",
        input_params=("task", "img"),
    )
    def run(
        self,
        task: str = None,
        img: str = None,
        *args,
        **kwargs,
    ):
        """Run the flow on a task, saving the conversation if autosave is on.

        Args:
            task (str, optional): The task for the first step.
            img (str, optional): Image input for every agent.
            *args: Unsupported.
            **kwargs: Passed to each step.

        Returns:
            Any: The conversation, in the format output_type names.

        Raises:
            ValueError: The flow is invalid. Raised before any agent runs.
            TypeError: An extra positional argument was passed.
        """
        try:
            self.validate_flow()

            out = self._run(
                task=task,
                img=img,
                *args,
                **kwargs,
            )

            return out

        except Exception as e:
            self._catch_error(e)
        finally:
            self.workspace.save_conversation(self.conversation)

    def __call__(self, task: str, *args, **kwargs):
        """Run the flow on a task, the same as run.

        Args:
            task (str): The task for the first step.
            *args: Unsupported.
            **kwargs: Passed to run.

        Returns:
            Any: The output of run.

        Raises:
            ValueError: The flow is invalid.
            TypeError: An extra positional argument was passed.
        """
        return self.run(task=task, *args, **kwargs)

    def _clone_for_task(self) -> "AgentRearrange":
        """Copy this swarm for one task, with a fresh conversation.

        Each agent is deep-copied when it can be, and reused otherwise.

        Returns:
            AgentRearrange: The copy.
        """
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone.workspace = WorkspaceManager(clone, enabled=False)

        clone.conversation = Conversation(
            time_enabled=True,
            token_count=False,
            message_id_on=True,
            channel=self.channel,
        )

        cloned_agents: List[Any] = []
        for agent in self.agents:
            try:
                cloned_agents.append(copy.deepcopy(agent))
            except Exception:
                cloned_agents.append(agent)
        clone.agents = cloned_agents

        return clone

    def batch_run(
        self,
        tasks: List[str],
        img: Optional[List[str]] = None,
        batch_size: int = 10,
        *args,
        **kwargs,
    ) -> List[str]:
        """Run tasks with at most batch_size executing concurrently.

        Args:
            tasks: Tasks to run through the workflow.
            img: Optional per-task images, same length as tasks.
            batch_size: Maximum number of concurrent tasks.
            *args: Passed to each run positionally, after the task.
            **kwargs: Extra keyword arguments forwarded to each run.

        Returns:
            Results in the same order as tasks.

        Raises:
            ValueError: batch_size is not positive, or img and tasks differ
                in length.
        """
        if batch_size <= 0:
            raise ValueError(
                f"batch_size must be a positive integer, got {batch_size}"
            )
        if img is not None and len(img) != len(tasks):
            raise ValueError(
                f"img length ({len(img)}) must match tasks length ({len(tasks)})"
            )

        return self.concurrent_run(
            tasks,
            img,
            min(batch_size, len(tasks)) or 1,
            *args,
            **kwargs,
        )

    def concurrent_run(
        self,
        tasks: List[str],
        img: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
        *args,
        **kwargs,
    ) -> List[str]:
        """Run each task on its own copy of this swarm, in parallel.

        Args:
            tasks (List[str]): The tasks to run.
            img (Optional[List[str]]): One image per task.
            max_workers (Optional[int]): Thread limit. None allows one
                thread per task.
            *args: Passed to each run positionally, after the task.
            **kwargs: Passed to each run.

        Returns:
            List[Any]: Each task's output, in the order of tasks.

        Raises:
            ValueError: img and tasks differ in length, or max_workers is
                negative.
        """

        def run_isolated(task, *run_args, **run_kwargs):
            return self._clone_for_task().run(
                task, *run_args, **run_kwargs
            )

        return run_concurrently(
            run_isolated,
            tasks,
            *args,
            img=img,
            max_workers=max_workers,
            **kwargs,
        )

    async def run_async(
        self,
        task: str,
        img: Optional[str] = None,
        *args,
        **kwargs,
    ) -> Any:
        """Run the flow on a task in a worker thread.

        Args:
            task (str): The task for the first step.
            img (Optional[str]): Image input for every agent.
            *args: Unsupported.
            **kwargs: Passed to run.

        Returns:
            Any: The output of run.

        Raises:
            ValueError: The flow is invalid.
            TypeError: An extra positional argument was passed.
        """

        return await asyncio.to_thread(
            self.run, task=task, img=img, *args, **kwargs
        )

    async def _run_sequential_workflow_stream(
        self,
        agent_name: str,
        steps: List[List[str]],
        task_idx: int = None,
        img: str = None,
        with_events: bool = False,
        pending: Optional[Dict[str, asyncio.Future]] = None,
        **kwargs,
    ):
        """Stream a single sequential agent.

        Yields agent name and token pairs by default, or structured event
        dicts when with_events is True. Returns once the agent's model stream
        ends. The rest of its run goes into pending under its name, or is
        awaited here when pending is None.
        """
        agent = find_agent_by_name(self.agents, agent_name)

        # Injected via a temporary system-prompt extension, see _run_sequential_workflow
        awareness_info = self._get_sequential_awareness(
            agent_name, steps, task_idx=task_idx
        )
        original_system_prompt = getattr(agent, "system_prompt", None)
        if awareness_info and original_system_prompt is not None:
            agent.system_prompt = (
                f"{original_system_prompt}\n\n{awareness_info}"
            )

        if with_events:
            yield {"type": "agent_start", "agent": agent_name}

        chunks: List[str] = []
        prior, step_task = self._messages_for(agent_name)
        run_kwargs = {"task": step_task, "messages": prior}
        if img is not None:
            run_kwargs["img"] = img
        run_kwargs.update(kwargs)
        tokens: asyncio.Queue = asyncio.Queue()
        ended = object()
        # Other members, such as nested swarms, hand over when their stream closes.
        if isinstance(agent, Agent):
            run_kwargs["on_stream_end"] = lambda: tokens.put_nowait(
                ended
            )

        async def stream() -> None:
            try:
                async for token in agent.arun_stream(**run_kwargs):
                    tokens.put_nowait(token)
            finally:
                tokens.put_nowait(ended)
                if (
                    awareness_info
                    and original_system_prompt is not None
                ):
                    agent.system_prompt = original_system_prompt

        run = asyncio.ensure_future(stream())
        if pending is not None:
            pending[agent_name] = run
        while (token := await tokens.get()) is not ended:
            chunks.append(token)
            if with_events:
                yield {
                    "type": "token",
                    "agent": agent_name,
                    "token": token,
                }
            else:
                yield (agent_name, token)
        if pending is None or run.done():
            await run

        output = "".join(chunks)
        self.conversation.add(agent.agent_name, output)
        if with_events:
            yield {
                "type": "agent_end",
                "agent": agent_name,
                "output": output,
            }

    async def _run_concurrent_workflow_stream(
        self,
        agent_names: List[str],
        img: str = None,
        with_events: bool = False,
        **kwargs,
    ):
        """Stream one step's agents in parallel, interleaving tokens."""
        q: asyncio.Queue = asyncio.Queue()
        DONE = object()
        ERROR = object()
        base_inputs = {
            name: self._messages_for(name) for name in agent_names
        }
        results: Dict[str, List[str]] = {
            name: [] for name in agent_names
        }

        if with_events:
            for name in agent_names:
                yield {"type": "agent_start", "agent": name}

        async def producer(name: str):
            try:
                agent = find_agent_by_name(self.agents, name)
                prior, step_task = base_inputs[name]
                run_kwargs = {
                    "task": step_task,
                    "messages": prior,
                }
                if img is not None:
                    run_kwargs["img"] = img
                run_kwargs.update(kwargs)
                async for token in agent.arun_stream(**run_kwargs):
                    results[name].append(token)
                    await q.put((name, token))
            except Exception as e:  # noqa: BLE001
                await q.put((ERROR, e))
            finally:
                await q.put((DONE, name))

        producer_tasks = [
            asyncio.create_task(producer(name))
            for name in agent_names
        ]

        try:
            finished = 0
            while finished < len(agent_names):
                kind, payload = await q.get()
                if kind is DONE:
                    finished += 1
                    if with_events:
                        finished_name = payload
                        yield {
                            "type": "agent_end",
                            "agent": finished_name,
                            "output": "".join(results[finished_name]),
                        }
                    continue
                if kind is ERROR:
                    for t in producer_tasks:
                        t.cancel()
                    raise payload
                if with_events:
                    yield {
                        "type": "token",
                        "agent": kind,
                        "token": payload,
                    }
                else:
                    yield (kind, payload)
                # Yield so the consumer does not drain one agent's full burst before the scheduler hops.
                await asyncio.sleep(0)
        finally:
            await asyncio.gather(
                *producer_tasks, return_exceptions=True
            )

        for name in agent_names:
            self.conversation.add(name, "".join(results[name]))

    async def arun_stream(
        self,
        task: str = None,
        img: str = None,
        with_events: bool = False,
        **kwargs,
    ):
        """Stream each agent's tokens in flow order, for one loop.

        Agents in the same step stream at once, their tokens interleaved.
        A sequential agent hands over when its model stream ends and finishes
        post-processing, such as autosave, in the background, or after its
        post when it has a channel. Answers are recorded in flow order, and a
        post-processing error raises at that agent's next step or when the
        stream ends.

        Args:
            task (str, optional): The task for the first step.
            img (str, optional): Image input for every agent.
            with_events (bool): Yield event dicts for agent start, each token
                and agent end instead of (agent name, token) pairs.
            **kwargs: Passed to each agent's arun_stream.

        Yields:
            The (agent name, token) pairs, or the event dicts.

        Raises:
            ValueError: The flow is invalid. Raised before any agent
                streams.
        """
        self.validate_flow()

        # A reused instance would otherwise carry the previous task's transcript
        self._reset_conversation()

        self.conversation.add("User", task)

        # Runs whose stream has ended but whose post-processing has not.
        pending: Dict[str, asyncio.Future] = {}
        try:
            for task_idx, agent_names in enumerate(self.steps):
                # An agent runs again only after its previous run finishes.
                for name in agent_names:
                    if name in pending:
                        await pending.pop(name)

                if len(agent_names) > 1:
                    step = self._run_concurrent_workflow_stream(
                        agent_names=agent_names,
                        img=img,
                        with_events=with_events,
                        **kwargs,
                    )
                else:
                    step = self._run_sequential_workflow_stream(
                        agent_name=agent_names[0],
                        steps=self.steps,
                        task_idx=task_idx,
                        img=img,
                        with_events=with_events,
                        pending=pending,
                        **kwargs,
                    )
                async for evt in step:
                    yield evt

            await asyncio.gather(*pending.values())
        finally:
            for run in pending.values():
                run.cancel()
            await asyncio.gather(
                *pending.values(), return_exceptions=True
            )

    def run_stream(
        self,
        task: str = None,
        img: str = None,
        with_events: bool = False,
        **kwargs,
    ):
        """Stream like arun_stream, from synchronous code.

        Use arun_stream instead inside a running event loop.

        Args:
            task (str, optional): The task for the first step.
            img (str, optional): Image input for every agent.
            with_events (bool): Yield event dicts instead of pairs.
            **kwargs: Passed to arun_stream.

        Yields:
            The same items as arun_stream.

        Raises:
            ValueError: The flow is invalid.
        """
        import queue as _queue
        import threading

        q: _queue.Queue = _queue.Queue()
        DONE = object()
        exc_holder: List[Optional[Exception]] = [None]
        consumer: List[asyncio.Task] = []

        def runner():
            async def consume():
                consumer.append(asyncio.current_task())
                async for evt in self.arun_stream(
                    task=task,
                    img=img,
                    with_events=with_events,
                    **kwargs,
                ):
                    q.put(evt)

            try:
                asyncio.run(consume())
            except asyncio.CancelledError:
                pass
            except Exception as e:  # noqa: BLE001
                exc_holder[0] = e
            finally:
                q.put(DONE)

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        finished = False
        try:
            while True:
                item = q.get()
                if item is DONE:
                    finished = True
                    break
                yield item
        finally:
            if not finished:
                run = consumer[0]
                with contextlib.suppress(RuntimeError):
                    run.get_loop().call_soon_threadsafe(run.cancel)
        t.join()
        if exc_holder[0] is not None:
            raise exc_holder[0]

    @property
    def usage(self) -> dict:
        """
        Provider token usage summed over every agent this structure holds.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
