import copy
import inspect
import json
import traceback
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Union

from loguru import logger

from swarms.prompts.hierarchical_swarm_prompts import (
    AGENT_TASK_TEMPLATE,
    DIRECTOR_FEEDBACK_PROMPT,
    DIRECTOR_PLANNING_PROMPT,
    FIRST_LOOP_PROMPT,
    HIEARCHICAL_SWARM_SYSTEM_PROMPT,
    HIERARCHICAL_SWARM_JUDGE_PROMPT,
    LOOP_CONTINUATION_PROMPT,
    WORKER_RECOVERY_PROMPT,
)
from swarms.prompts.multi_agent_collab_prompt import (
    MULTI_AGENT_COLLAB_PROMPT_TWO,
)
from swarms.schemas.hs_schemas import (
    HierarchicalOrder,
    JudgeReport,
    OrderBatch,
)
from swarms.schemas.hs_schemas import SwarmSpec as SwarmSpec
from swarms.structs.agent import Agent, reset_agents
from swarms.structs.comms_channel import (
    CommsChannel,
    claim_agents,
)
from swarms.structs.context_utils import (
    messages_for,
    new_context_for,
    split_last_turn,
)
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.hierarchical_order_parser import parse_orders
from swarms.structs.ma_blocks import find_agent_by_name
from swarms.structs.ma_utils import list_all_agents
from swarms.structs.omni_agent_types import AgentListType
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.tools.base_tool import BaseTool
from swarms.tools.tool_choice import forced_tool_choice
from swarms.utils.any_to_str import any_to_str
from swarms.utils.formatter import formatter
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager

_to_schema = BaseTool().base_model_to_dict
_ORDER_BATCH_SCHEMA = _to_schema(OrderBatch)
_JUDGE_REPORT_SCHEMA = _to_schema(JudgeReport)

PLANNER_ROLE = "Planner"
DIRECTOR_ROLE = "Director"
JUDGE_ROLE = "JudgeAgent"
SYSTEM_ROLE = "System"


class HierarchicalSwarm:
    """
    Coordinate a director and workers across iterative task loops.

    A director agent breaks the task into orders and assigns them to
    worker agents. Workers execute their orders and return results to
    a shared conversation. The director reviews the results and may
    plan, request feedback, or judge outputs before the next loop.
    Failed orders can be retried or reassigned to healthy workers.

    Args:
        name: Swarm name.
        description: Swarm purpose.
        director: Director agent; created when omitted.
        agents: Worker agents or nested orchestrators.
        max_loops: Maximum orchestration loops.
        output_type: Result format.
        feedback_director_model_name: Feedback model.
        director_name: Director name.
        director_model_name: Director model.
        add_collaboration_prompt: Add worker collaboration context.
        director_feedback_on: Enable feedback loops.
        interactive: Prompt for a missing task.
        director_system_prompt: Director instructions.
        multi_agent_prompt_improvements: Enrich worker prompts.
        director_temperature: Director temperature, when set.
        director_top_p: Director nucleus sampling, sent only when set.
        planning_enabled: Run a planning pass.
        autosave: Save conversation history.
        verbose: Enable verbose output.
        print_on: Print the director's plan and orders each step.
        parallel_execution: Execute orders concurrently.
        max_workers: Cap on orders run at once; None runs them all.
        agent_as_judge: Evaluate worker outputs.
        judge_agent_model_name: Judge model.
        director_settings: Additional director settings.
        max_agent_retries: Retries per failed order.
        max_reassignment_attempts: Recovery attempts.
        channel: Shared channel for agents.
        *args: Reserved positional arguments.
        **kwargs: Reserved keyword arguments.

    Raises:
        ValueError: If configuration is invalid.
    """

    def __init__(
        self,
        name: str = "HierarchicalAgentSwarm",
        description: str = "Distributed task swarm",
        director: Optional[Union[Agent, Callable, Any]] = None,
        agents: AgentListType = None,
        max_loops: int = 1,
        output_type: OutputType = "dict-all-except-first",
        feedback_director_model_name: str = "gpt-5.4",
        director_name: str = "Director",
        director_model_name: str = "gpt-5.4",
        add_collaboration_prompt: bool = True,
        director_feedback_on: bool = False,
        interactive: bool = False,
        director_system_prompt: str = HIEARCHICAL_SWARM_SYSTEM_PROMPT,
        multi_agent_prompt_improvements: bool = False,
        director_temperature: Optional[float] = None,
        director_top_p: Optional[float] = None,
        planning_enabled: bool = False,
        autosave: bool = False,
        verbose: bool = False,
        print_on: bool = True,
        parallel_execution: bool = True,
        max_workers: Optional[int] = None,
        agent_as_judge: bool = False,
        judge_agent_model_name: str = "gpt-5.4",
        director_settings: Optional[Dict[str, Any]] = None,
        max_agent_retries: int = 1,
        max_reassignment_attempts: int = 1,
        channel: Optional[CommsChannel] = None,
        *args,
        **kwargs,
    ):

        self.name = name
        self.description = description
        self.director = director
        self.agents = agents
        self.max_loops = max_loops
        self.output_type = output_type
        self.feedback_director_model_name = (
            feedback_director_model_name
        )
        self.add_collaboration_prompt = add_collaboration_prompt
        self.director_feedback_on = director_feedback_on
        self.interactive = interactive
        self.multi_agent_prompt_improvements = (
            multi_agent_prompt_improvements
        )
        self.director_settings = dict(director_settings or {})
        overrides = self.director_settings
        self.director_name = overrides.get(
            "agent_name", director_name
        )
        self.director_model_name = overrides.get(
            "model_name", director_model_name
        )
        self.director_system_prompt = overrides.get(
            "system_prompt", director_system_prompt
        )
        self.director_temperature = overrides.get(
            "temperature", director_temperature
        )
        self.director_top_p = overrides.get("top_p", director_top_p)
        self.max_agent_retries = max_agent_retries
        self.max_reassignment_attempts = max_reassignment_attempts
        self.planning_enabled = planning_enabled
        self.autosave = autosave
        self.verbose = verbose
        self.print_on = print_on
        self.parallel_execution = parallel_execution
        self.max_workers = max_workers
        self.agent_as_judge = agent_as_judge
        self.judge_agent_model_name = judge_agent_model_name
        # The planning, feedback and judge agents, each built on first use.
        self._helpers: Dict[str, Agent] = {}
        self._run_accepts: Dict[tuple, bool] = {}
        self.workspace = WorkspaceManager(
            self,
            name=self.name or "hierarchical-swarm",
            verbose=self.verbose,
            enabled=self.autosave,
        )
        self.swarm_workspace_dir = self.workspace.dir

        # How much of the shared conversation each agent has already seen.
        self._delivered: Dict[str, int] = {}

        self.channel = channel
        self.conversation = Conversation(
            time_enabled=False, channel=channel
        )

        self.reliability_checks()

        if self.interactive:
            for agent in self.agents:
                agent.print_on = False

        for agent in (self.director, *self.agents):
            if hasattr(agent, "output_type"):
                agent.output_type = "final"

        self.add_context_to_director()

        if self.multi_agent_prompt_improvements:
            prompt = MULTI_AGENT_COLLAB_PROMPT_TWO + list_all_agents(
                agents=self.agents, add_to_conversation=False
            )
            for agent in self.agents:
                agent.system_prompt = (
                    getattr(agent, "system_prompt", "") + prompt
                )

        claim_agents(
            [*self.agents, self.director], channel, self.name
        )

        capture_init(self)

    def display_hierarchy(self) -> None:
        """Print the director-worker hierarchy."""
        formatter.display_hierarchy(
            director_name=self.director_name,
            director_model_name=self.director_model_name,
            agents=self.agents,
            swarm_name=self.name,
        )

    def add_context_to_director(self):
        """Add the worker roster to the shared conversation."""
        list_all_agents(
            agents=self.agents,
            conversation=self.conversation,
            add_to_conversation=True,
            add_collaboration_prompt=self.add_collaboration_prompt,
        )

    def setup_director(self) -> Agent:
        """Create the structured-output director.

        Returns:
            Configured director agent.
        """
        settings = self._director_settings(
            {
                "system_prompt": self.director_system_prompt,
                "base_model": OrderBatch,
                "tools_list_dictionary": [_ORDER_BATCH_SCHEMA],
            },
            skip={"planning_system_prompt"},
        )

        llm_args = settings.get("llm_args") or {}
        sent = {**settings, **llm_args}
        settings["llm_args"] = {
            "tool_choice": forced_tool_choice(
                _ORDER_BATCH_SCHEMA,
                sent.get("reasoning_effort"),
                sent.get("reasoning_enabled"),
            ),
            **llm_args,
        }

        return Agent(**settings)

    def _director_settings(
        self, extra: Dict[str, Any], skip: set
    ) -> Dict[str, Any]:
        """Build director agent settings with user overrides applied.

        Args:
            extra: Settings that only this kind of director needs.
            skip: Override keys that do not apply to this director.

        Returns:
            Settings for an agent that returns only its final output.
        """
        settings = {
            "agent_name": self.director_name,
            "agent_description": "A director agent that can create a plan and distribute orders to agents",
            "model_name": self.director_model_name,
            "temperature": self.director_temperature,
            "top_p": self.director_top_p,
            "max_loops": 1,
            **extra,
        }
        settings.update(
            {
                key: value
                for key, value in self.director_settings.items()
                if key not in skip
            }
        )
        settings["output_type"] = "final"

        return settings

    def _helper(self, kind: str) -> Agent:
        """Return a helper agent, building it on first use.

        Args:
            kind: One of planning, feedback or judge.

        Returns:
            The cached helper agent.
        """
        if kind in self._helpers:
            return self._helpers[kind]

        if kind == "planning":
            settings = self._director_settings(
                {},
                skip={
                    "base_model",
                    "tools_list_dictionary",
                    "planning_system_prompt",
                },
            )
            settings["system_prompt"] = self.director_settings.get(
                "planning_system_prompt", DIRECTOR_PLANNING_PROMPT
            )
        elif kind == "feedback":
            settings = {
                "agent_name": DIRECTOR_ROLE,
                "agent_description": "Director module that provides feedback to the worker agents",
                "model_name": self.feedback_director_model_name,
                "max_loops": 1,
                "system_prompt": HIEARCHICAL_SWARM_SYSTEM_PROMPT,
                "output_type": "final",
            }
        else:
            settings = {
                "agent_name": JUDGE_ROLE,
                "agent_description": "Evaluates and scores the quality of worker agent outputs",
                "system_prompt": HIERARCHICAL_SWARM_JUDGE_PROMPT,
                "model_name": self.judge_agent_model_name,
                "max_loops": 1,
                "base_model": JudgeReport,
                "tools_list_dictionary": [_JUDGE_REPORT_SCHEMA],
                "llm_args": {
                    "tool_choice": forced_tool_choice(
                        _JUDGE_REPORT_SCHEMA
                    )
                },
                "output_type": "final",
            }

        self._helpers[kind] = Agent(**settings)

        return self._helpers[kind]

    def reliability_checks(self):
        if not self.agents:
            raise ValueError(
                "No agents found in the swarm. At least one agent must be provided to create a hierarchical swarm."
            )

        if self.max_loops <= 0:
            raise ValueError(
                "Max loops must be greater than 0. Please set a valid number of loops."
            )

        if self.max_agent_retries < 0:
            raise ValueError(
                "max_agent_retries must be greater than or equal to 0."
            )

        if self.max_reassignment_attempts < 0:
            raise ValueError(
                "max_reassignment_attempts must be greater than or equal to 0."
            )

        if self.max_workers is not None and self.max_workers <= 0:
            raise ValueError(
                "max_workers must be greater than 0 when provided."
            )

        if self.director is None:
            self.director = self.setup_director()

    def _team_brief(self, agent_name: str) -> str:
        """The roster and the other orders in this step, as short lines.

        The roster is a System row, which the typed history drops, and the
        director's orders are Director rows, which the worker filter drops.
        Neither reaches a worker, so it cannot tell who else is on the team
        or what they were asked. This rebuilds both from the conversation:
        the roster from the agents, the orders from the latest Director
        row, which carries them as JSON.

        Args:
            agent_name: The worker the brief is for. Its own order is left
                out, because it arrives as the task.

        Returns:
            The brief text, or an empty string when the swarm has no
            agents and no orders.
        """
        roster = []
        for agent in self.agents or []:
            name = getattr(agent, "agent_name", None) or getattr(
                agent, "name", ""
            )
            description = (
                getattr(agent, "agent_description", None)
                or getattr(agent, "description", None)
                or ""
            )
            roster.append(f"- {name}: {description}".rstrip(": "))
        orders = []
        for message in reversed(
            self.conversation.conversation_history
        ):
            if message.get("role") != DIRECTOR_ROLE:
                continue
            try:
                content = json.loads(str(message.get("content")))
                orders = content.get("orders") or []
            except (ValueError, TypeError):
                orders = []
            break
        others = [
            f"- {order.get('agent_name')}: {order.get('task')}"
            for order in orders
            if order.get("agent_name") != agent_name
        ]
        if not roster and not others:
            return ""
        parts = ["Team brief."]
        if roster:
            parts.append("Roster:\n" + "\n".join(roster))
        if others:
            parts.append(
                "Other orders in this step:\n" + "\n".join(others)
            )
        return "\n".join(parts)

    def _worker_messages(
        self, agent: Any, agent_name: str
    ) -> Dict[str, Any]:
        """Build typed history for a worker, without director orders."""
        if not self._agent_run_accepts(agent, "messages"):
            return {}

        history = SimpleNamespace(
            conversation_history=[
                message
                for message in self.conversation.conversation_history
                if message.get("role") != DIRECTOR_ROLE
            ]
        )

        messages = messages_for(agent_name, history)
        brief = self._team_brief(agent_name)
        if brief:
            messages.append({"role": "user", "content": brief})
        return {"messages": messages}

    def _format_worker_responses(self, outputs: list) -> str:
        """Current-step worker results, not the full conversation log."""
        names = {agent.name for agent in (self.agents or [])}
        named = [
            f"{message.get('role')}: {message.get('content')}"
            for message in (
                self.conversation.conversation_history or []
            )
            if message.get("role") in names
        ]
        succeeded = [
            output
            for output in outputs
            if not (
                isinstance(output, dict)
                and output.get("status") == "failed"
            )
        ]
        if named and succeeded:
            return "\n\n".join(named[-len(succeeded) :])
        if not outputs:
            return "(no worker outputs)"
        return any_to_str(outputs)

    def run_director(
        self,
        task: str,
        img: str = None,
    ) -> OrderBatch:
        """
        Run the director and record its orders.

        Args:
            task: Task to delegate.
            img: Optional image input.

        Returns:
            Director output containing worker orders.
        """
        if self.planning_enabled is True:
            # A copy of the cursors, so the director still gets this context.
            planning_context = new_context_for(
                self.director.agent_name,
                self.conversation,
                dict(self._delivered),
                empty_message="(no new messages)",
            )
            out = self._helper("planning").run(
                task=AGENT_TASK_TEMPLATE.format(
                    history=planning_context,
                    task=task,
                ),
                img=img,
            )
            self.conversation.add(role=PLANNER_ROLE, content=out)

        history = new_context_for(
            self.director.agent_name,
            self.conversation,
            self._delivered,
            empty_message="(no new messages)",
        )
        function_call = self.director.run(
            task=AGENT_TASK_TEMPLATE.format(
                history=history, task=task
            ),
            img=img,
        )
        self.conversation.add(
            role=DIRECTOR_ROLE,
            content=self._orders_text(function_call),
        )

        return function_call

    @staticmethod
    def _orders_text(output: Any) -> str:
        """Render director output as its plan and orders, without provider metadata.

        Args:
            output: Raw director output.

        Returns:
            JSON of the plan and orders, or the raw text when it holds no orders.
        """
        try:
            plan, orders = parse_orders(output)
        except ValueError:
            orders = []

        if not orders:
            return (
                output
                if isinstance(output, str)
                else any_to_str(output)
            )

        content = {"orders": [order.model_dump() for order in orders]}
        if plan is not None:
            content = {"plan": plan, **content}

        return json.dumps(content, indent=2, default=str)

    def step(
        self,
        task: str,
        img: str = None,
        *args,
        is_final_loop: bool = False,
        **kwargs,
    ):
        """Run one director-worker-feedback cycle.

        Args:
            task: Task to process.
            img: Optional image input.
            *args: Worker positional arguments.
            is_final_loop: Skip feedback that cannot inform another loop.
            **kwargs: Worker keyword arguments.

        Returns:
            Worker outputs or director feedback.
        """
        director_output = self.run_director(task=task, img=img)
        plan, orders = parse_orders(director_output)

        if self.print_on:
            formatter.print_director_task_distribution(
                director_name=self.director_name,
                orders=orders,
                plan=plan,
            )

        if not orders:
            return []

        worker_kwargs = dict(kwargs)
        if img is not None:
            worker_kwargs["img"] = img

        outputs = self.execute_orders(orders, *args, **worker_kwargs)

        if self.agent_as_judge:
            return self.run_judge_agent(outputs)

        if (
            self.director_feedback_on
            and self.max_loops > 1
            and not is_final_loop
        ):
            return self.feedback_director(outputs)

        return outputs

    @trace_run(
        "HierarchicalSwarm.run",
        input_params=("task", "img"),
    )
    def run(
        self,
        task: Optional[str] = None,
        img: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """Run the configured orchestration loops.

        Args:
            task: Initial task.
            img: Optional image input.
            *args: Worker positional arguments.
            **kwargs: Worker keyword arguments.

        Returns:
            Formatted conversation output.

        Raises:
            Exception: If swarm execution fails.
        """
        try:
            if task is None and self.interactive:
                print("\nEnter your task for the hierarchical swarm:")
                task = input("> ").strip()

            self.conversation = Conversation(
                time_enabled=False, channel=self.channel
            )
            self._delivered = {}
            reset_agents((self.director, *self._helpers.values()))
            self.add_context_to_director()

            if task is not None:
                self.conversation.add(role="User", content=task)

            last_error = None
            any_loop_succeeded = False

            for current_loop in range(self.max_loops):
                # The task and earlier results are already in the director's history
                loop_task = (
                    FIRST_LOOP_PROMPT
                    if current_loop == 0
                    else LOOP_CONTINUATION_PROMPT
                )

                try:
                    self.step(
                        task=loop_task,
                        img=img,
                        *args,
                        is_final_loop=(
                            current_loop == self.max_loops - 1
                        ),
                        **kwargs,
                    )
                    any_loop_succeeded = True

                except Exception as e:
                    last_error = e
                    logger.error(
                        f"Loop execution failed: {e} | Traceback: {traceback.format_exc()}"
                    )
                    self._system_note(
                        f"[LOOP FAILED] Loop {current_loop + 1} of "
                        f"{self.max_loops} did not finish. Error: {e}."
                    )

            if not any_loop_succeeded and last_error is not None:
                raise last_error

            return history_output_formatter(
                conversation=self.conversation, type=self.output_type
            )

        finally:
            self.workspace.save_conversation()

    def feedback_director(self, outputs: list):
        """
        Generate feedback for current worker outputs.

        Args:
            outputs: Worker outputs.

        Returns:
            Director feedback, or None when the feedback call fails.
        """
        try:
            output = self._helper("feedback").run(
                task=DIRECTOR_FEEDBACK_PROMPT.format(
                    worker_responses=self._format_worker_responses(
                        outputs
                    )
                )
            )
            self.conversation.add(
                role=self.director.agent_name, content=output
            )

            return output

        except Exception as e:
            logger.error(
                f"Hiearchical Swarm: Feedback director failed: {e}"
            )

    def run_judge_agent(self, outputs: list) -> str:
        """Score worker outputs with the cached judge.

        Args:
            outputs: Worker outputs used as an error fallback.

        Returns:
            Structured judge report.
        """
        try:
            logger.info(
                "Running judge agent to score worker outputs..."
            )
            judge = self._helper("judge")

            prior, judge_task = split_last_turn(
                messages_for(judge.agent_name, self.conversation),
                fallback="(no new messages)",
            )
            result = judge.run(task=judge_task, messages=prior)
            self.conversation.add(role=JUDGE_ROLE, content=result)
            logger.info(f"Judge agent completed scoring: {result}")
            return result

        except Exception as e:
            logger.error(
                f"[ERROR] run_judge_agent failed: {e} | Traceback: {traceback.format_exc()}"
            )
            return str(outputs)

    def _run_worker(
        self, agent_name: str, task: str, *args, **kwargs
    ) -> Any:
        """Run one worker by name.

        Args:
            agent_name: Worker name.
            task: Assigned task.
            *args: Worker positional arguments.
            **kwargs: Worker keyword arguments.

        Returns:
            Worker output.
        """
        agent = find_agent_by_name(self.agents, agent_name)
        run_kwargs = {
            **kwargs,
            **self._worker_messages(agent, agent_name),
        }
        if not self._agent_run_accepts(agent, "img"):
            run_kwargs.pop("img", None)

        return agent.run(*args, task=task, **run_kwargs)

    def _system_note(self, content: str) -> None:
        """Record a system message in the shared conversation."""
        self.conversation.add(role=SYSTEM_ROLE, content=content)

    def _record_failure(
        self,
        order: HierarchicalOrder,
        error: Optional[Exception] = None,
        attempts: int = 0,
    ) -> Dict[str, Any]:
        """Note a failed order in the conversation.

        Args:
            order: The order that could not be completed.
            error: What the worker raised, or None for an unknown agent.
            attempts: How many times the order was tried.

        Returns:
            The failure handed to the director for reassignment.
        """
        if error is None:
            valid_names = [agent.name for agent in self.agents]
            error = (
                f"No agent is named {order.agent_name!r}. "
                f"Valid agent names: {valid_names}"
            )
            note = f"[UNKNOWN AGENT] Task {order.task!r} was not run. {error}."
        else:
            note = (
                "[WORKER UNAVAILABLE] "
                f"{order.agent_name} failed task {order.task!r} after "
                f"{attempts} attempt(s). Error: {error}. Do not assign new "
                "work to this agent during the current recovery cycle."
            )

        self._system_note(note)
        logger.warning(note)

        return {
            "status": "failed",
            "agent_name": order.agent_name,
            "task": order.task,
            "error": str(error),
            "attempts": attempts,
        }

    def _agent_run_accepts(
        self, agent: Any, parameter_name: str
    ) -> bool:
        """Report whether agent.run accepts parameter_name, cached per agent.

        A run that only takes **kwargs counts, except for messages: that
        history is built for one agent, and a nested swarm passes **kwargs
        on to its own agents, which already get their own messages.
        """
        key = (id(agent), parameter_name)
        if key in self._run_accepts:
            return self._run_accepts[key]

        accepts = False
        run_method = getattr(agent, "run", None)
        try:
            parameters = (
                inspect.signature(run_method).parameters.values()
                if run_method is not None
                else ()
            )
        except (TypeError, ValueError):
            # Uninspectable callables fail open rather than lose the kwarg.
            parameters, accepts = (), True

        for parameter in parameters:
            if parameter.name == parameter_name or (
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                and parameter_name != "messages"
            ):
                accepts = True
                break

        self._run_accepts[key] = accepts

        return accepts

    @staticmethod
    def _order_waves(
        orders: List[HierarchicalOrder],
    ) -> List[List[int]]:
        """Group parallel orders so an order runs after the agents it names.

        An order whose task names another agent with an order in the same
        batch waits for that agent, so it can read the answer. Orders that
        name no one run together in the first wave.

        Args:
            orders: The orders of one batch.

        Returns:
            Order positions, one list per wave, in run order.
        """
        names = {order.agent_name for order in orders}
        waits_for = {
            index: {
                name
                for name in names
                if name != order.agent_name and name in order.task
            }
            for index, order in enumerate(orders)
        }

        waves = []
        remaining = list(range(len(orders)))
        while remaining:
            busy = {orders[index].agent_name for index in remaining}
            ready = [
                index
                for index in remaining
                if not waits_for[index] & busy
            ]
            # Orders that wait on each other run together, as before.
            ready = ready or remaining
            waves.append(ready)
            remaining = [i for i in remaining if i not in ready]

        return waves

    def _request_reassignment(
        self,
        failures: List[Dict[str, Any]],
        unavailable_agents: set,
    ) -> List[HierarchicalOrder]:
        """Ask the director to move failed work to available workers."""
        available_agents = [
            agent.name
            for agent in self.agents
            if agent.name not in unavailable_agents
        ]
        if not available_agents:
            self._system_note(
                "[RECOVERY STOPPED] No healthy worker agents remain "
                "for reassignment."
            )
            return []

        recovery_task = WORKER_RECOVERY_PROMPT.format(
            failures=json.dumps(failures, default=str),
            unavailable_agents=sorted(unavailable_agents),
            available_agents=available_agents,
        )
        try:
            director_name = getattr(
                self.director, "agent_name", self.director_name
            )

            output = self.director.run(
                task=recovery_task,
                messages=messages_for(
                    director_name, self.conversation
                ),
            )

            self.conversation.add(
                role=DIRECTOR_ROLE, content=self._orders_text(output)
            )
            _, orders = parse_orders(output)
        except Exception as error:
            self._system_note(
                "[RECOVERY FAILED] The director could not produce "
                f"replacement orders: {error}"
            )
            logger.error(f"Director reassignment failed: {error}")
            return []

        valid_agent_names = set(available_agents)
        valid_orders = [
            order
            for order in orders
            if order.agent_name in valid_agent_names
        ]
        if len(valid_orders) != len(orders):
            self._system_note(
                "[RECOVERY NOTICE] Ignored replacement orders assigned "
                "to unavailable or unknown agents."
            )
        return valid_orders

    def execute_orders(
        self,
        orders: list,
        *args,
        **kwargs,
    ):
        """Execute orders with retries and recover failed assignments.

        Each order is retried up to max_agent_retries times, except an
        order for an unknown agent, which fails at once. Orders run in
        parallel with one thread per agent, or one by one. Failed orders
        go back to the director for reassignment, up to
        max_reassignment_attempts times.

        Args:
            orders: Orders to execute.
            *args: Worker positional arguments.
            **kwargs: Worker keyword arguments.

        Returns:
            Order outputs, or an empty list after an unexpected error.
        """
        parallel = self.parallel_execution
        attempts = self.max_agent_retries + 1
        pending = orders
        results = []

        def run_group(indexes: List[int]) -> None:
            """Run the pending orders at these positions in turn."""
            for index in indexes:
                order = pending[index]

                try:
                    find_agent_by_name(self.agents, order.agent_name)
                except ValueError:
                    # Retrying cannot help; the director reassigns instead.
                    failure = self._record_failure(order)
                    results[index] = (failure, failure)
                    continue

                last_error = None
                for attempt in range(1, attempts + 1):
                    try:
                        output = self._run_worker(
                            order.agent_name,
                            order.task,
                            *args,
                            **kwargs,
                        )
                        # Sequential workers see each earlier answer at once.
                        if not parallel:
                            self.conversation.add(
                                role=order.agent_name, content=output
                            )
                        results[index] = (output, None)
                        break
                    except Exception as error:
                        last_error = error
                        if attempt < attempts:
                            logger.warning(
                                f"Retrying worker {order.agent_name} "
                                f"for task {order.task!r} "
                                f"({attempt}/{attempts})"
                            )
                else:
                    failure = self._record_failure(
                        order, last_error, attempts
                    )
                    results[index] = (failure, failure)

        try:
            outputs = []
            unavailable_agents = set()

            for reassignment in range(
                self.max_reassignment_attempts + 1
            ):
                results = [None] * len(pending)

                waves = (
                    self._order_waves(pending)
                    if parallel
                    else [list(range(len(pending)))]
                )
                for wave in waves:
                    if parallel:
                        # One agent cannot run two orders at once on its single memory.
                        by_agent: Dict[str, List[int]] = {}
                        for index in wave:
                            by_agent.setdefault(
                                pending[index].agent_name, []
                            ).append(index)
                        groups = list(by_agent.values())
                    else:
                        groups = [wave]

                    pool_size = min(
                        len(groups), self.max_workers or len(groups)
                    )
                    if pool_size > 1:
                        with ContextThreadPoolExecutor(
                            max_workers=pool_size
                        ) as executor:
                            list(executor.map(run_group, groups))
                    else:
                        for group in groups:
                            run_group(group)

                    if parallel:
                        # Recorded per wave, so the next wave reads these answers.
                        for index in wave:
                            output, failure = results[index]
                            if failure is None and output is not None:
                                self.conversation.add(
                                    role=pending[index].agent_name,
                                    content=output,
                                )

                failures = [
                    failure for _, failure in results if failure
                ]
                outputs.extend(output for output, _ in results)
                unavailable_agents.update(
                    failure["agent_name"] for failure in failures
                )

                if (
                    not failures
                    or reassignment == self.max_reassignment_attempts
                ):
                    break

                self._system_note(
                    "[RECOVERY STARTED] Asking the director to reassign "
                    f"{len(failures)} failed task(s). Recovery attempt "
                    f"{reassignment + 1}/"
                    f"{self.max_reassignment_attempts}."
                )
                pending = self._request_reassignment(
                    failures=failures,
                    unavailable_agents=unavailable_agents,
                )
                if not pending:
                    break

            if failures:
                self._system_note(
                    "[RECOVERY INCOMPLETE] The swarm continued, but "
                    f"{len(failures)} task(s) could not be completed."
                )

            return outputs

        except Exception as e:
            logger.error(
                f"Order execution failed: {e} | Traceback: {traceback.format_exc()}"
            )
            self._system_note(
                "[ORDER EXECUTION ERROR] The swarm continued after an "
                f"unexpected orchestration error: {e}"
            )
            return []

    @staticmethod
    def _copy_member(member: Any) -> Any:
        """Copy one agent for a concurrent task.

        Args:
            member: A director, worker or nested swarm.

        Returns:
            The copy, or the member itself when it cannot be copied.
        """
        clone = getattr(member, "clone", None)
        try:
            return (
                clone() if callable(clone) else copy.deepcopy(member)
            )
        except Exception:
            return member

    def _copy_for_task(self) -> "HierarchicalSwarm":
        """Build a copy of this swarm that runs one task on its own agents.

        Returns:
            The copy, with its own conversation, cursors and agents.
        """
        swarm = copy.copy(self)
        swarm._delivered = {}
        swarm._run_accepts = {}
        swarm.conversation = Conversation(
            time_enabled=False, channel=self.channel
        )
        swarm.director = self._copy_member(self.director)
        swarm.agents = [
            self._copy_member(agent) for agent in self.agents
        ]
        swarm._helpers = {
            kind: self._copy_member(helper)
            for kind, helper in self._helpers.items()
        }

        return swarm

    def _return_usage(self, swarm: "HierarchicalSwarm") -> None:
        """Add the usage of a copy's agents to this swarm's agents.

        Args:
            swarm: A copy built for one task, after it has run.
        """
        pairs = [
            (self.director, swarm.director),
            *zip(self.agents, swarm.agents),
            *(
                (helper, swarm._helpers.get(kind))
                for kind, helper in self._helpers.items()
            ),
        ]

        for original, member in pairs:
            if member is not original and isinstance(original, Agent):
                original._add_usage(getattr(member, "usage", {}))

    def batched_run(
        self,
        tasks: List[str],
        *args,
        img: Optional[Union[str, List[Optional[str]]]] = None,
        imgs: Optional[List[Optional[str]]] = None,
        max_workers: Optional[int] = None,
        return_agent_output_dict: bool = False,
        return_exceptions: bool = False,
        **kwargs,
    ):
        """Run multiple tasks through the shared batch utility.

        Args:
            tasks: Tasks to execute.
            *args: Positional arguments forwarded to run.
            img: One image for all tasks or one image per task.
            imgs: Images paired with tasks.
            max_workers: Concurrent task limit; None is sequential.
            return_agent_output_dict: Return results keyed by task.
            return_exceptions: Return exceptions instead of raising them.
            **kwargs: Keyword arguments forwarded to run.

        Returns:
            Results in task order or keyed by task.

        Raises:
            ValueError: If batch utility arguments are invalid.
            Exception: If a task fails and exceptions are not returned.
        """
        concurrent = max_workers is not None
        copies: List[HierarchicalSwarm] = []

        def run_on_copy(task: str, *run_args, **run_kwargs) -> Any:
            # Concurrent tasks each need their own conversation and agents.
            swarm = self._copy_for_task()
            copies.append(swarm)
            return swarm.run(task, *run_args, **run_kwargs)

        if concurrent:
            # Helpers are built first so every copy's usage has somewhere to return.
            for kind, enabled in (
                ("planning", self.planning_enabled),
                ("judge", self.agent_as_judge),
                ("feedback", self.director_feedback_on),
            ):
                if enabled:
                    self._helper(kind)

        try:
            return batched_run(
                run_on_copy if concurrent else self.run,
                tasks,
                *args,
                img=img,
                imgs=imgs,
                max_workers=max_workers,
                return_agent_output_dict=return_agent_output_dict,
                return_exceptions=return_exceptions,
                **kwargs,
            )
        finally:
            for swarm in copies:
                self._return_usage(swarm)

    @property
    def usage(self) -> dict:
        """
        Provider token usage summed over every agent this structure holds.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
