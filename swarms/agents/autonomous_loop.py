import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

from loguru import logger

from swarms.agents.loop_display import LoopDisplay
from swarms.prompts.handoffs_prompt import get_handoffs_prompt
from swarms.schemas.agent_errors import (
    AgentLLMError,
    AgentToolExecutionError,
)
from swarms.structs.conversation import Conversation
from swarms.tools.autonomous_loop_tools import (
    READ_ONLY_TOOLS,
    assign_task_tool,
    bash_tool,
    cancel_sub_agent_tasks_tool,
    check_sub_agent_status_tool,
    create_sub_agent_tool,
    edit_tool,
    get_autonomous_planning_tools,
    glob_tool,
    grep_tool,
    list_tool,
    lsp_tool,
    patch_tool,
    question_tool,
    read_tool,
    skill_tool,
    webfetch_tool,
    websearch_tool,
    write_tool,
)
from swarms.tools.dynamic_tool_loader import SEARCH_TOOL_NAME
from swarms.tools.handoffs_tool_schema import get_handoff_tool_schema
from swarms.tools.py_func_to_openai_func_str import (
    convert_multiple_functions_to_openai_function_schema,
)
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.index import exists, format_data_structure
from swarms.utils.litellm_wrapper import TASK_TURN_KEY

ALWAYS_LOADED_TOOLS = frozenset({"todowrite", "todoread", "question"})
SUMMARY_HEADER = "[Compressed Memory Summary]"

TURNS_LOW_NOTE = (
    "This run has {left} of {limit} turns left after this one. Start "
    "nothing new, finish what matters most, and then give your answer."
)
LAST_TURN_NOTE = (
    "This is the last turn of this run, and tools are off. Give your best "
    "answer from what you have, and say what is unfinished or unchecked."
)
TURN_LIMIT_NOTICE = (
    "[Turn limit of {limit} reached, so the task may be unfinished.]"
)


@dataclass
class AgentEvent:
    """Structured event emitted during an autonomous agent run.

    Args:
        kind: Event type such as turn_start, tool_start, tool_end,
            todo_update, compaction, or final.
        data: Event payload dictionary. In a final event, limit_reached
            is True when the turn limit ended the run.
    """

    kind: str
    data: Dict[str, Any] = field(default_factory=dict)


def _format_tool_error(function_name: str, error: Exception) -> str:
    """Render a tool failure as actionable text for the model.

    Args:
        function_name: Name of the tool that failed.
        error: Exception raised during argument parsing or execution.

    Returns:
        str: Error message fed back as the tool result.
    """
    return (
        f"ERROR: {function_name} failed with "
        f"{type(error).__name__}: {error}. "
        "Review the arguments and either retry with a correction or "
        "take a different approach. Do not repeat the same call "
        "unchanged."
    )


def _load_project_context(
    working_dir: Optional[str],
) -> Optional[str]:
    """Discover repo instructions and git branch for working_dir.

    Args:
        working_dir: Project root directory, if configured.

    Returns:
        Optional[str]: Context block to inject, or None.
    """
    if not working_dir or not os.path.isdir(working_dir):
        return None

    parts = [f"Working directory: {working_dir}"]
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=working_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if branch.returncode == 0 and branch.stdout.strip():
            parts.append(f"Git branch: {branch.stdout.strip()}")
    except Exception:
        pass

    for filename in ("AGENTS.md", "CLAUDE.md"):
        path = os.path.join(working_dir, filename)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read(8000).strip()
                if text:
                    parts.append(f"[{filename}]\n{text}")
            except Exception:
                pass
    return "\n\n".join(parts)


class AutonomousAgentLoop:
    """Direct tool-use execution loop used when max_loops is auto.

    Runs a flat model -> tools -> results loop until the model replies
    with plain text (no tool calls) or hits max_subtask_iterations.

    Args:
        agent: The owning Agent instance.
    """

    def __init__(self, agent: Any):
        self.agent = agent
        self._transcript = Conversation()
        self._applied_handoff_block: Optional[str] = None
        self._built_llm: Any = None
        self._built_llm_signature: Optional[str] = None
        self._persisted_count: int = 0
        self.todos: List[Dict[str, str]] = []
        self.display: Optional[LoopDisplay] = None

    @contextmanager
    def shown(
        self, streaming_callback: Optional[Callable] = None
    ) -> Iterator[None]:
        """Show the run in the terminal while printing is on.

        Args:
            streaming_callback: The run's token callback. When set, it
                shows the reply and only tool use is displayed.
        """
        if not self.agent.print_on:
            yield
            return

        previous = self.display
        self.display = previous or LoopDisplay(self.agent)
        # The display replaces the panels print_on turns on elsewhere.
        self.agent.print_on = False
        self.display.begin(
            live=not (streaming_callback or self.agent.stream)
        )
        try:
            yield
        finally:
            self.display.finish()
            self.display = previous
            self.agent.print_on = True

    def _emit(self, kind: str, **data: Any) -> None:
        """Send an event to the display and the event_callback."""
        if self.display is not None:
            try:
                self.display.on_event(kind, data)
            except Exception as exc:
                logger.warning(f"Could not show {kind}: {exc}")
        callback = getattr(self.agent, "event_callback", None)
        if callback is None:
            return
        try:
            callback(AgentEvent(kind=kind, data=data))
        except Exception as exc:
            logger.warning(f"event_callback error ({kind}): {exc}")

    def _load_session(self) -> List[Dict[str, Any]]:
        """Load the saved messages the next request should carry.

        The file keeps every message. A compaction summary stands in for
        all messages before it, so loading starts at the last one.

        Returns:
            List[Dict[str, Any]]: The messages, oldest first.
        """
        path = getattr(self.agent, "session_path", None)
        if not path or not os.path.isfile(path):
            return []
        loaded: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    message = json.loads(line)
                    if str(message.get("content")).startswith(
                        SUMMARY_HEADER
                    ):
                        loaded = []
                    loaded.append(message)
        except Exception as exc:
            logger.warning(f"Could not load session {path}: {exc}")
        return loaded

    def _sync_session(self) -> None:
        """Append new transcript messages to JSONL session_path."""
        path = getattr(self.agent, "session_path", None)
        if not path:
            return
        history = self._transcript.conversation_history
        if len(history) <= self._persisted_count:
            return
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for msg in history[self._persisted_count :]:
                f.write(json.dumps(msg, default=str) + "\n")
        self._persisted_count = len(history)

    def _refresh_llm(self) -> None:
        """Rebuild the LLM client when tools, prompt, or model change."""
        if self.agent.llm is None:
            return
        signature = json.dumps(
            [
                self.agent.tools_list_dictionary,
                self.agent.system_prompt,
                self.agent.model_name,
            ],
            default=str,
        )
        if (
            self.agent.llm is self._built_llm
            and signature == self._built_llm_signature
        ):
            return
        self.agent.llm = self.agent.llm_handling()
        self._built_llm = self.agent.llm
        self._built_llm_signature = signature

    def _say_user(self, content: str, mirror: bool = True) -> None:
        """Append a user message to the transcript and short_memory."""
        self._transcript.add("user", str(content))
        if mirror:
            self.agent.short_memory.add(
                role=self.agent.user_name, content=content
            )

    def _maybe_compress_context(self) -> bool:
        """Run two-tier context compaction when nearing context_length.

        Returns:
            bool: True when Tier 2 full compaction rebuilt the transcript.
        """
        compressor = getattr(self.agent, "_context_compressor", None)
        if compressor is None:
            return False
        prune = getattr(compressor, "prune_tool_outputs", None)
        if prune is not None and prune(
            self._transcript.conversation_history
        ):
            self._emit("compaction", tier=1)
        summary = compressor.maybe_compress(self.agent)
        if summary is None:
            return False
        self._sync_session()
        self._transcript.clear()
        self._persisted_count = 0
        self._say_user(
            f"{SUMMARY_HEADER}\n"
            "Earlier turns were compressed to stay within the "
            "context window. Progress so far:\n\n"
            f"{summary}",
            mirror=False,
        )
        self._sync_session()
        self._mark_task_turn()
        self._emit("compaction", tier=2)
        return True

    def _mark_task_turn(self) -> None:
        """Mark the last message as the one an image belongs to.

        Call it after the message is saved, so the session file never
        holds the mark.
        """
        row = self._transcript.conversation_history[-1]
        row[TASK_TURN_KEY] = True

    @contextmanager
    def _tools_off(self, off: bool) -> Iterator[None]:
        """Stop the model from calling tools while off is True."""
        llm = self.agent.llm
        if not off or not hasattr(llm, "tool_choice"):
            yield
            return
        previous = llm.tool_choice
        llm.tool_choice = "none"
        try:
            yield
        finally:
            llm.tool_choice = previous

    def _setup_tools_and_handlers(self) -> Dict[str, Callable]:
        """Register built-in, user, handoff, and dynamic tools."""
        loop_tools = get_autonomous_planning_tools()

        if (
            self.agent.selected_tools != "all"
            and self.agent.selected_tools is not None
        ):
            loop_tools = [
                t
                for t in loop_tools
                if t.get("function", {}).get("name", "")
                in self.agent.selected_tools
            ]

        if self.agent.tools_list_dictionary is None:
            self.agent.tools_list_dictionary = []

        if self.agent.dynamic_tools:
            control = [
                t
                for t in loop_tools
                if t.get("function", {}).get("name")
                in ALWAYS_LOADED_TOOLS
            ]
            deferred = [t for t in loop_tools if t not in control]
            self.agent.tool_manager.setup_dynamic_tools(
                always_loaded=control
            )
            self.agent.tool_manager.defer_tool_schemas(deferred)
            loop_tools = []

        existing = {
            t["function"].get("name", "")
            for t in self.agent.tools_list_dictionary
            if isinstance(t, dict) and "function" in t
        }
        for tool in loop_tools:
            name = tool.get("function", {}).get("name", "")
            if name not in existing:
                self.agent.tools_list_dictionary.append(tool)
                existing.add(name)

        if exists(self.agent.tools) and not self.agent.dynamic_tools:
            unlisted = [
                t
                for t in self.agent.tools
                if getattr(t, "__name__", None) not in existing
            ]
            for schema in (
                convert_multiple_functions_to_openai_function_schema(
                    unlisted
                )
                if unlisted
                else []
            ):
                name = schema.get("function", {}).get("name", "")
                if name not in existing:
                    self.agent.tools_list_dictionary.append(schema)
                    existing.add(name)

        if exists(self.agent.handoffs):
            for tool in get_handoff_tool_schema():
                name = tool.get("function", {}).get("name", "")
                if name not in existing:
                    self.agent.tools_list_dictionary.append(tool)
                    existing.add(name)
            registry = self.agent.tool_manager.get_agent_registry()
            if registry:
                block = "\n\n" + get_handoffs_prompt(
                    list(registry.values())
                )
                prev = self._applied_handoff_block
                if prev and prev in self.agent.system_prompt:
                    self.agent.system_prompt = (
                        self.agent.system_prompt.replace(prev, "", 1)
                    )
                if block not in self.agent.system_prompt:
                    self.agent.system_prompt += block
                self._applied_handoff_block = block

        self._refresh_llm()

        all_handlers: Dict[str, Callable] = {
            SEARCH_TOOL_NAME: self.agent.tool_manager.tool_search_tool,
            "read": lambda **kw: read_tool(self.agent, **kw),
            "write": lambda **kw: write_tool(self.agent, **kw),
            "edit": lambda **kw: edit_tool(self.agent, **kw),
            "patch": lambda **kw: patch_tool(self.agent, **kw),
            "list": lambda **kw: list_tool(self.agent, **kw),
            "glob": lambda **kw: glob_tool(self.agent, **kw),
            "grep": lambda **kw: grep_tool(self.agent, **kw),
            "bash": lambda **kw: bash_tool(self.agent, **kw),
            "lsp": lambda **kw: lsp_tool(self.agent, **kw),
            "webfetch": lambda **kw: webfetch_tool(self.agent, **kw),
            "websearch": lambda **kw: websearch_tool(
                self.agent, **kw
            ),
            "todowrite": self._todowrite_tool,
            "todoread": self._todoread_tool,
            "question": lambda **kw: question_tool(self.agent, **kw),
            "skill": lambda **kw: skill_tool(self.agent, **kw),
            "create_sub_agent": lambda **kw: create_sub_agent_tool(
                self.agent, **kw
            ),
            "assign_task": lambda **kw: assign_task_tool(
                self.agent, **kw
            ),
            "check_sub_agent_status": (
                lambda **kw: check_sub_agent_status_tool(
                    self.agent, **kw
                )
            ),
            "cancel_sub_agent_tasks": (
                lambda **kw: cancel_sub_agent_tasks_tool(
                    self.agent, **kw
                )
            ),
        }

        if (
            self.agent.selected_tools != "all"
            and self.agent.selected_tools is not None
        ):
            handlers = {
                k: v
                for k, v in all_handlers.items()
                if k in self.agent.selected_tools
                or (
                    k == SEARCH_TOOL_NAME and self.agent.dynamic_tools
                )
            }
        else:
            handlers = all_handlers

        if exists(self.agent.handoffs):
            handlers["handoff_task"] = (
                self.agent.tool_manager.handoff_task_tool
            )
        return handlers

    def _invoke_builtin(
        self,
        handlers: Dict[str, Callable],
        name: str,
        arguments: Dict[str, Any],
    ) -> Tuple[str, bool]:
        """Run permission check, hooks, and handler for one tool."""
        perm = getattr(self.agent, "permission_handler", None)
        if perm is not None:
            decision = perm(name, arguments)
            if decision != "allow":
                reason = (
                    decision
                    if isinstance(decision, str)
                    and decision != "deny"
                    else f"Permission denied for tool {name}."
                )
                return f"ERROR: {reason}", True

        hooks = getattr(self.agent, "hooks", None) or {}
        pre = hooks.get("pre_tool_use")
        if pre is not None:
            updated = pre(name, arguments)
            if isinstance(updated, dict):
                arguments = updated

        self._emit("tool_start", name=name, arguments=arguments)

        failed = False
        try:
            result = handlers[name](**arguments)
        except Exception as err:
            failed = True
            result = _format_tool_error(name, err)

        post = hooks.get("post_tool_use")
        if post is not None and not failed:
            extra = post(name, arguments, result)
            if isinstance(extra, str) and extra:
                result = f"{result}\n{extra}"

        self._emit(
            "tool_end",
            name=name,
            arguments=arguments,
            failed=failed,
            result=str(result),
        )
        return result, failed

    def _emit_call(
        self,
        kind: str,
        call: Dict[str, Any],
        **data: Any,
    ) -> None:
        """Emit a tool event for a call made in the model's format."""
        function = call.get("function", {})
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except (json.JSONDecodeError, TypeError):
            arguments = {}
        self._emit(
            kind,
            name=function.get("name", "unknown"),
            arguments=arguments,
            **data,
        )

    def _dispatch_turn_tools(
        self,
        response: List[Dict[str, Any]],
        handlers: Dict[str, Callable],
        turn_results: Dict[str, Any],
        current_loop: int,
    ) -> None:
        """Dispatch all tool calls in a model turn.

        Read-only built-in calls run concurrently when >= 2 are present;
        mutating calls run serially in order.
        """
        parsed_builtins: List[
            Tuple[Dict[str, Any], str, Dict[str, Any]]
        ] = []
        regular_calls: List[Dict[str, Any]] = []

        for call in response:
            if not isinstance(call, dict):
                continue
            fn = call.get("function", {})
            name = fn.get("name")
            if not name:
                continue
            if name not in handlers:
                regular_calls.append(call)
                continue
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError) as err:
                note = _format_tool_error(name, err)
                self.agent.short_memory.add(
                    role="Tool Executor", content=note
                )
                turn_results[call.get("id", "")] = note
                continue
            parsed_builtins.append((call, name, args))

        readonly = [
            item
            for item in parsed_builtins
            if item[1] in READ_ONLY_TOOLS
        ]
        parallel_out: Dict[str, Tuple[str, bool]] = {}
        if len(readonly) >= 2:
            with ThreadPoolExecutor(
                max_workers=min(8, len(readonly))
            ) as pool:
                futs = {
                    call.get("id", f"ro_{idx}"): pool.submit(
                        self._invoke_builtin, handlers, name, args
                    )
                    for idx, (call, name, args) in enumerate(readonly)
                }
                for key, fut in futs.items():
                    parallel_out[key] = fut.result()

        for call, name, args in parsed_builtins:
            cid = call.get("id", "")
            result, _ = (
                parallel_out[cid]
                if cid in parallel_out
                else self._invoke_builtin(handlers, name, args)
            )
            self.agent.short_memory.add(
                role="Tool Executor",
                content=f"{name} result: {result}",
            )
            turn_results[cid] = result

        if regular_calls:
            mcp_calls, regular_calls = self._split_mcp_calls(
                regular_calls
            )
            if mcp_calls:
                self._execute_mcp_calls(
                    mcp_calls, turn_results, current_loop
                )

        if regular_calls and exists(self.agent.tools):
            for call in regular_calls:
                self._emit_call("tool_start", call)
            failed = False
            try:
                out = self.agent.tool_struct.execute_function_calls_from_api_response(
                    regular_calls
                )
                self.agent.short_memory.add(
                    role="Tool Executor",
                    content=format_data_structure(out),
                )
                self._transcript.map_batch_results(
                    regular_calls,
                    out,
                    turn_results,
                    formatter=format_data_structure,
                )
            except Exception:
                try:
                    out = (
                        self.agent.tool_manager.tool_execution_retry(
                            regular_calls, current_loop
                        )
                    )
                except AgentToolExecutionError as retry_err:
                    failed = True
                    out = f"tool execution failed: {retry_err}"
                self._transcript.map_batch_results(
                    regular_calls,
                    out,
                    turn_results,
                    formatter=format_data_structure,
                )
            for call in regular_calls:
                result = turn_results.get(call.get("id", ""), "")
                self._emit_call(
                    "tool_end",
                    call,
                    failed=failed,
                    result=str(result),
                )

    def _run_autonomous_loop(
        self,
        task: Optional[Union[str, Any]] = None,
        img: Optional[str] = None,
        streaming_callback: Optional[Callable[[str], None]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ) -> Any:
        """Run the autonomous direct tool-use loop.

        Args:
            task: User task prompt.
            img: Optional image input.
            streaming_callback: Optional token streaming callback.
            messages: Optional prior chat messages to seed transcript.
            *args: Extra positional arguments forwarded to call_llm.
            **kwargs: Extra keyword arguments forwarded to call_llm.

        Returns:
            Any: Final formatted agent response.
        """
        try:
            self._transcript.clear()
            prior = (
                list(messages) if messages else self._load_session()
            )
            self._transcript.conversation_history.extend(prior)
            self._persisted_count = len(prior)
            # A failed run saved this task, so a retry must not repeat it.
            if not messages and prior[-1:] == [
                {"role": "user", "content": str(task)}
            ]:
                self._transcript.conversation_history.pop()

            handlers = self._setup_tools_and_handlers()
            if not self._transcript.conversation_history:
                project_ctx = _load_project_context(
                    getattr(self.agent, "working_dir", None)
                )
                if project_ctx:
                    self._say_user(project_ctx, mirror=False)
            self._say_user(task)
            # Saved before the first call, so a failed run keeps the message.
            self._sync_session()
            self._mark_task_turn()

            last_text = ""
            for iteration in range(
                1, self.agent.max_subtask_iterations + 1
            ):
                self._emit("turn_start", iteration=iteration)
                self._maybe_compress_context()
                limit = self.agent.max_subtask_iterations
                left = limit - iteration
                if left and left == limit // 5:
                    self._sync_session()
                    self._say_user(
                        TURNS_LOW_NOTE.format(left=left, limit=limit),
                        mirror=False,
                    )
                    self._persisted_count += 1
                request = self._transcript.to_messages(
                    task_turn=img is not None
                )
                if not left:
                    request.append(
                        {"role": "user", "content": LAST_TURN_NOTE}
                    )

                try:
                    with self._tools_off(not left):
                        raw = self.agent.call_llm(
                            task=None,
                            img=img,
                            current_loop=iteration,
                            streaming_callback=streaming_callback,
                            messages=request,
                            *args,
                            **kwargs,
                        )
                    parsed = self.agent.tool_manager.parse_llm_output(
                        raw
                    )
                    if not left:
                        answer = (
                            parsed if isinstance(parsed, str) else ""
                        )
                        notice = TURN_LIMIT_NOTICE.format(limit=limit)
                        parsed = f"{answer}\n\n{notice}".strip()
                    self.agent.short_memory.add(
                        role=self.agent.agent_name, content=parsed
                    )
                    turn_calls = self._transcript.record_assistant(
                        parsed
                    )

                    if not turn_calls:
                        last_text = (
                            parsed
                            if isinstance(parsed, str)
                            else format_data_structure(parsed)
                        )
                        self._sync_session()
                        # A callback or stream=True already showed it.
                        if self.display is not None and not (
                            self.agent.stream or streaming_callback
                        ):
                            self.display.reply(last_text)
                        self._emit(
                            "final",
                            output=last_text,
                            limit_reached=not left,
                        )
                        return history_output_formatter(
                            self.agent.short_memory,
                            self.agent.output_type,
                        )

                    turn_results: Dict[str, Any] = {}
                    self._dispatch_turn_tools(
                        parsed if isinstance(parsed, list) else [],
                        handlers,
                        turn_results,
                        iteration,
                    )
                    self._transcript.flush_tool_results(
                        turn_calls, turn_results
                    )
                    self._sync_session()
                except AgentLLMError:
                    raise
                except Exception as exc:
                    err = (
                        f"ERROR: the previous step failed with "
                        f"{type(exc).__name__}: {exc}. Adjust your "
                        "approach before retrying."
                    )
                    self.agent.short_memory.add(
                        role="Tool Executor", content=err
                    )
                    self._transcript.add("user", err)

            self._sync_session()
            self._emit("final", output=last_text, limit_reached=True)
            return history_output_formatter(
                self.agent.short_memory, self.agent.output_type
            )
        except Exception as error:
            self.agent._handle_run_error(error)

    def _todowrite_tool(
        self, todos: List[Dict[str, str]], **kwargs
    ) -> str:
        """Replace the active todo checklist and emit todo_update."""
        self.todos = list(todos)
        self._emit("todo_update", todos=self.todos)
        done = sum(
            1 for t in self.todos if t.get("status") == "completed"
        )
        return (
            f"Updated todo list ({done}/{len(self.todos)} completed)."
        )

    def _todoread_tool(self, **kwargs) -> str:
        """Return the active todo checklist as formatted lines."""
        if not self.todos:
            return "(todo list is empty)"
        return "\n".join(
            f"- [{t.get('status', 'pending')}] {t.get('id', '')}: "
            f"{t.get('content', '')}"
            for t in self.todos
        )

    def _mcp_tool_names(self) -> set:
        """Return the set of tool names exposed by MCP servers."""
        agent = self.agent
        if not getattr(agent, "mcp_enabled", False):
            return set()
        schemas = getattr(agent, "_mcp_schemas_cache", None)
        if schemas is None:
            try:
                schemas = agent.tool_manager.add_mcp_tools_to_memory()
            except Exception as exc:
                logger.error(f"Could not list MCP tools: {exc}")
                return set()
        return {
            s.get("function", {}).get("name")
            for s in (schemas or [])
            if isinstance(s, dict)
        }

    def _split_mcp_calls(
        self, tool_calls: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Partition tool calls into (mcp_calls, regular_calls)."""
        mcp_names = self._mcp_tool_names()
        if not mcp_names:
            return [], tool_calls
        mcp_calls, others = [], []
        for call in tool_calls:
            name = (
                call.get("function", {}).get("name")
                if isinstance(call, dict)
                else None
            )
            (mcp_calls if name in mcp_names else others).append(call)
        return mcp_calls, others

    def _execute_mcp_calls(
        self,
        mcp_calls: List[Dict[str, Any]],
        results: Dict[str, Any],
        current_loop: int,
    ) -> None:
        """Execute MCP tool calls and record one result per call id."""
        for call in mcp_calls:
            name = call.get("function", {}).get("name", "unknown")
            self._emit_call("tool_start", call)
            failed = False
            try:
                self.agent.tool_manager.mcp_tool_handling(
                    response=[call], current_loop=current_loop
                )
                outcome = (
                    f"{name} executed via MCP. See the tool output "
                    "above."
                )
            except Exception as err:
                failed = True
                outcome = _format_tool_error(name, err)
            self._emit_call(
                "tool_end",
                call,
                failed=failed,
                result=outcome if failed else "",
            )
            self.agent.short_memory.add(
                role="Tool Executor", content=f"{name}: {outcome}"
            )
            results[call.get("id", "")] = outcome
