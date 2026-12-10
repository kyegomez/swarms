"""
Shared context handling for multi-agent structures.

Every structure that runs several agents against one shared conversation hits
the same two problems, and each used to solve them separately - or not at all.

**Re-sending what an agent already has.** Handing an agent the whole shared
conversation on each invocation puts that history into the agent's own memory,
so the next invocation sends it again on top of what the agent already holds.
Context then grows exponentially across loops, and the agent sees its own
output twice - the second time mislabelled as something the user said.
:func:`new_context_for` sends only what is new.

**Recording a transcript instead of an answer.** ``Agent.run`` honours the
agent's ``output_type``, which defaults to ``"str-all-except-first"`` - the
agent's *entire* conversation, not its answer. Writing that into the shared
conversation re-injects everything the agent was given, which every later agent
then reads. :func:`agent_answer` takes the final message instead.

Both functions are deliberately stateless: the caller owns the cursor dict, so
a structure can reset it per task without this module tracking anything.
"""

import asyncio
import inspect
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from swarms.structs.ma_utils import check_duplicate_agent_names
from swarms.telemetry.otel import ContextThreadPoolExecutor
from swarms.utils.litellm_wrapper import TASK_TURN_KEY

NO_NEW_MESSAGES = (
    "No new messages since your last turn. Continue from your own "
    "previous response."
)

# Structure bookkeeping rows, not turns any agent took, so never rendered
_STRUCTURE_ROLES = frozenset({"system"})

_USER_ROLES = frozenset({"user", "human"})


def messages_for(
    agent_name: str,
    conversation: Any,
) -> List[Dict[str, str]]:
    """
    A shared conversation as typed chat turns, from one agent's point of view.

    The string form built by :func:`new_context_for` collapses every speaker
    into one ``user`` message, so the model cannot tell its own prior output
    from a peer's, and the request has no stable prefix to cache. This returns
    the same history as real turns instead: the recipient's own messages
    become ``assistant`` turns and everyone else's become ``user`` turns
    labelled with the speaker's name.

    Unlike :func:`new_context_for` there is no delivery cursor. A chat request
    carries the whole conversation every time; sending only the delta is what
    the flattened form had to do because it was writing into the agent's own
    memory.

    Args:
        agent_name: The agent about to run. Its own messages in the shared
            conversation carry this as their role.
        conversation: A :class:`~swarms.structs.conversation.Conversation`.

    Returns:
        Chat-completions messages, oldest first. The first user turn is
        marked as the task turn, where an agent puts images. Structure
        bookkeeping (system rows such as team rosters) is omitted - it
        belongs in a system prompt, not in the conversation body.

    Example:
        >>> messages_for("Writer", conversation)
        [{'role': 'user', 'content': 'draft it', 'swarms_task_turn': True},
         {'role': 'assistant', 'content': 'here is a draft'},
         {'role': 'user', 'content': 'Editor: needs a stronger opening'}]
    """
    history = (
        getattr(conversation, "conversation_history", None) or []
    )

    messages: List[Dict[str, Any]] = []
    task_marked = False
    for message in history:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")
        if content is None:
            continue
        content = str(content)

        if role == agent_name:
            messages.append({"role": "assistant", "content": content})
            continue

        role_key = str(role).lower()
        if role_key in _STRUCTURE_ROLES:
            continue

        if role_key in _USER_ROLES:
            turn: Dict[str, Any] = {
                "role": "user",
                "content": content,
            }
            if not task_marked:
                turn[TASK_TURN_KEY] = task_marked = True
            messages.append(turn)
        else:
            messages.append(
                {"role": "user", "content": f"{role}: {content}"}
            )

    return messages


def split_last_turn(
    messages: List[Dict[str, str]],
    fallback: str = NO_NEW_MESSAGES,
) -> tuple:
    """
    Split typed turns into a prefix and the instruction for this run.

    ``Agent.run`` still takes a ``task``, so the newest turn is handed over
    separately rather than being duplicated at the end of ``messages``.

    Args:
        messages: Turns from :func:`messages_for`, oldest first.
        fallback: Task text used when there are no turns to split.

    Returns:
        ``(prior_messages, task)``.
    """
    if not messages:
        return [], fallback
    # A blank newest turn would reach Agent.run as an empty task, which it rejects
    task = messages[-1]["content"]
    if not str(task).strip():
        return messages[:-1], fallback
    return messages[:-1], task


def new_context_for(
    agent_name: str,
    conversation: Any,
    delivered: Dict[str, int],
    empty_message: str = NO_NEW_MESSAGES,
) -> str:
    """
    The part of a shared conversation an agent has not been given yet.

    Two things are excluded:

    * anything delivered to this agent before - it is already in the agent's
      own memory, and re-sending it is what makes context grow exponentially;
    * the agent's own messages - it holds those as its own assistant turns, so
      echoing them back arrives mislabelled as the user's words.

    Args:
        agent_name: The agent about to run. Also the role its own messages
            carry in the shared conversation.
        conversation: A :class:`~swarms.structs.conversation.Conversation`.
        delivered: Maps agent name to how many messages it has received.
            Mutated in place. Reset it per task, or a reused structure will
            tell the next task's agents there is nothing new.
        empty_message: Returned when everything new came from this agent
            itself. An empty string would read as "no instruction".

    Returns:
        The new messages, rendered as ``"role: content"`` lines.

    Example:
        >>> delivered = {}
        >>> new_context_for("Writer", conversation, delivered)
        'User: draft it\\n\\nEditor: needs a stronger opening'
    """
    history = (
        getattr(conversation, "conversation_history", None) or []
    )
    start = delivered.get(agent_name, 0)
    fresh = history[start:]
    delivered[agent_name] = len(history)

    lines: List[str] = []
    for message in fresh:
        if not isinstance(message, dict):
            continue
        if message.get("role") == agent_name:
            continue
        timestamp = message.get("timestamp")
        prefix = f"[{timestamp}] " if timestamp else ""
        lines.append(
            f"{prefix}{message.get('role')}: {message.get('content')}"
        )

    return "\n\n".join(lines) if lines else empty_message


def agent_answer(agent: Any, fallback: Any = None) -> Optional[str]:
    """
    An agent's final answer, rather than whatever ``run`` chose to return.

    ``Agent.run`` returns according to ``output_type``, which by default is the
    agent's whole conversation. That is the right thing for a caller reading
    the result and the wrong thing to record as the agent's contribution to a
    shared conversation.

    Args:
        agent: Anything agent-like. Structures also nest other structures and
            test doubles here, so a missing or non-string result falls back
            rather than raising.
        fallback: Returned when no final message is available. An
            exception means the run failed, and it is returned as
            ``"Error: <message>"`` even when earlier loops left partial
            output in memory, because an error is more honest than a
            truncated answer.

    Returns:
        The agent's last message, or ``fallback``.
    """
    if isinstance(fallback, BaseException):
        return f"Error: {fallback}"

    try:
        answer = agent.short_memory.get_final_message_content()
    except Exception:
        return fallback

    if isinstance(answer, str):
        return answer
    return fallback


def _call_with_turns(
    method: Callable[..., Any],
    task: Any,
    args: Tuple[Any, ...],
    messages: Optional[List[Dict[str, Any]]],
    run_kwargs: Dict[str, Any],
) -> Any:
    """Call an agent's run or arun with the task and any prior turns it names.

    The turns go only to a run with a messages parameter it can take by
    name. A run that only takes **kwargs, such as a nested structure's,
    would forward them to its own agents on top of theirs.

    Args:
        method: The agent's run or arun.
        task: The task for this turn.
        args: Extra positional arguments for the run.
        messages: The prior turns, or None to send none.
        run_kwargs: The other keyword arguments for the run.

    Returns:
        What the method returned, a coroutine for arun.
    """
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}

    kwargs = dict(run_kwargs)
    messages_parameter = parameters.get("messages")
    if messages is not None and messages_parameter is not None:
        if messages_parameter.kind in (
            messages_parameter.POSITIONAL_OR_KEYWORD,
            messages_parameter.KEYWORD_ONLY,
        ):
            kwargs["messages"] = list(messages)

    task_parameter = parameters.get("task")
    if task_parameter is not None:
        by_name = (
            task_parameter.kind is not task_parameter.POSITIONAL_ONLY
        )
    else:
        # A run(self, prompt) takes the task by position; run(**kwargs) by name.
        by_name = not any(
            p.kind
            in (
                p.POSITIONAL_ONLY,
                p.POSITIONAL_OR_KEYWORD,
                p.VAR_POSITIONAL,
            )
            for p in parameters.values()
        )

    if args or not by_name:
        return method(task, *args, **kwargs)
    return method(task=task, **kwargs)


def run_turn(
    agent: Any,
    task: Any,
    *args: Any,
    messages: Optional[List[Dict[str, Any]]] = None,
    **run_kwargs: Any,
) -> Any:
    """Run one agent on a task and return its answer.

    Prior turns, when given, are passed to the run as messages. What the
    agent reads from its own memory is up to the agent, so a structure
    that needs a fresh start resets the agent first. A run that takes no
    messages argument, such as a nested structure, gets the task alone.

    Args:
        agent: The agent to run.
        task: The task for this turn.
        *args: Passed to the agent's run.
        messages: Prior turns in chat format. Defaults to None, which
            sends none.
        **run_kwargs: Passed to the agent's run, such as img.

    Returns:
        The agent's last message, or what run returned when the agent
        keeps no memory.

    Raises:
        Exception: Whatever the agent's run raised.
    """
    response = _call_with_turns(
        agent.run, task, args, messages, run_kwargs
    )

    # run() honours output_type, which by default is the whole conversation, not the answer.
    return agent_answer(agent, fallback=response)


async def arun_turn(
    agent: Any,
    task: Any,
    messages: Optional[List[Dict[str, Any]]] = None,
    **run_kwargs: Any,
) -> Any:
    """Await one agent's arun on a task and return its answer, as run_turn does.

    Args:
        agent: The agent to run.
        task: The task for this turn.
        messages: Prior turns in chat format. Defaults to none.
        **run_kwargs: Passed to the agent's arun.

    Returns:
        The agent's answer.

    Raises:
        Exception: Whatever the agent's arun raised.
    """
    response = await _call_with_turns(
        agent.arun, task, (), messages, run_kwargs
    )
    return agent_answer(agent, fallback=response)


def run_turns(
    agents: Sequence[Any],
    tasks: Sequence[Any],
    messages: Optional[Sequence[List[Dict[str, Any]]]] = None,
    max_workers: Optional[int] = None,
    **run_kwargs: Any,
) -> List[Any]:
    """Run several agents at once, each on its own task, with run_turn.

    Args:
        agents: The agents to run.
        tasks: One task per agent.
        messages: One list of prior turns per agent. Defaults to none.
        max_workers: Most agents running at once. Defaults to all of them.
        **run_kwargs: Passed to every agent's run.

    Returns:
        Each agent's answer, or the exception it raised, in agent order.

    Raises:
        ValueError: The tasks or message lists do not match the agents.
    """
    histories = [None] * len(agents) if messages is None else messages
    if not len(agents) == len(tasks) == len(histories):
        raise ValueError(
            "run_turns needs one task and one message list per agent."
        )

    if not agents:
        return []

    with ContextThreadPoolExecutor(
        max_workers=max_workers or len(agents)
    ) as executor:
        futures = [
            executor.submit(
                run_turn, agent, task, messages=history, **run_kwargs
            )
            for agent, task, history in zip(agents, tasks, histories)
        ]

    results: List[Any] = []
    for future in futures:
        try:
            results.append(future.result())
        except Exception as error:
            results.append(error)

    return results


def turns_for(
    agent_name: str,
    conversation: Any,
    task: Optional[Any] = None,
    preamble: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Any]:
    """Split a shared conversation into one agent's prior turns and task.

    Args:
        agent_name: The agent about to run.
        conversation: The shared Conversation.
        task: The task for this turn. Defaults to the conversation's
            newest turn, which then leaves the prior turns.
        preamble: System text put before the prior turns for this agent
            only. It is not recorded.

    Returns:
        The prior turns and the task.
    """
    prior = messages_for(agent_name, conversation)
    if task is None:
        prior, task = split_last_turn(prior)

    if preamble:
        prior = [{"role": "system", "content": preamble}, *prior]

    return prior, task


def _record_answers(
    agents: Sequence[Any], conversation: Any, answers: List[Any]
) -> None:
    """Record a layer's answers in agent order, or raise its first error.

    Args:
        agents: The agents that ran.
        conversation: The shared Conversation.
        answers: Each agent's answer or exception, in agent order.

    Raises:
        BaseException: The first agent's error, before anything is recorded.
    """
    for answer in answers:
        if isinstance(answer, BaseException):
            raise answer

    for agent, answer in zip(agents, answers):
        conversation.add(agent.agent_name, answer)


def run_on_conversation(
    agent: Any,
    conversation: Any,
    *args: Any,
    task: Optional[Any] = None,
    preamble: Optional[str] = None,
    **run_kwargs: Any,
) -> Any:
    """Run an agent on the shared conversation and record its answer.

    The conversation goes to the agent as typed chat turns: its own
    messages as assistant turns, everyone else's as user turns labelled
    with the speaker's name.

    Args:
        agent: The agent to run.
        conversation: The shared Conversation. The answer is added to it
            under the agent's name.
        *args: Passed to the agent's run.
        task: The task for this turn. Defaults to the newest turn.
        preamble: System text for this agent only, not recorded.
        **run_kwargs: Passed to the agent's run, such as img.

    Returns:
        The agent's answer.

    Raises:
        Exception: Whatever the agent raised. Nothing is recorded.
    """
    prior, task = turns_for(
        agent.agent_name, conversation, task, preamble
    )

    answer = run_turn(
        agent, task, *args, messages=prior, **run_kwargs
    )

    conversation.add(agent.agent_name, answer)
    return answer


async def arun_on_conversation(
    agent: Any,
    conversation: Any,
    task: Optional[Any] = None,
    preamble: Optional[str] = None,
    **run_kwargs: Any,
) -> Any:
    """Await an agent's arun on the shared conversation and record its answer.

    Args:
        agent: The agent to run.
        conversation: The shared Conversation.
        task: The task for this turn. Defaults to the newest turn.
        preamble: System text for this agent only, not recorded.
        **run_kwargs: Passed to the agent's arun.

    Returns:
        The agent's answer.

    Raises:
        Exception: Whatever the agent raised. Nothing is recorded.
    """
    prior, task = turns_for(
        agent.agent_name, conversation, task, preamble
    )

    answer = await arun_turn(
        agent, task, messages=prior, **run_kwargs
    )

    conversation.add(agent.agent_name, answer)
    return answer


def run_layer_on_conversation(
    agents: Sequence[Any],
    conversation: Any,
    preamble: Optional[str] = None,
    **run_kwargs: Any,
) -> List[Any]:
    """Run a layer of agents at once on the shared conversation.

    Every agent's turns are built from the same history before any of
    them runs, so an agent that finishes first cannot change what the
    others see. The answers are recorded in agent order once all of
    them finish.

    Args:
        agents: The agents in the layer. Two different agents may not
            share a name.
        conversation: The shared Conversation.
        preamble: System text for every agent in the layer, not recorded.
        **run_kwargs: Passed to every agent's run.

    Returns:
        The answers, in agent order.

    Raises:
        ValueError: Two different agents share a name.
        Exception: The first failed agent's error, in agent order. Nothing
            from the layer is recorded.
    """
    check_duplicate_agent_names(agents, allow_repeats=True)

    turns = [
        turns_for(agent.agent_name, conversation, preamble=preamble)
        for agent in agents
    ]
    answers = run_turns(
        agents,
        [task for _, task in turns],
        [prior for prior, _ in turns],
        **run_kwargs,
    )

    _record_answers(agents, conversation, answers)
    return answers


async def arun_layer_on_conversation(
    agents: Sequence[Any],
    conversation: Any,
    max_concurrency: Optional[int] = None,
    **run_kwargs: Any,
) -> List[Any]:
    """Await a layer of agents on the shared conversation, as the sync form runs them.

    Args:
        agents: The agents in the layer. Two different agents may not
            share a name.
        conversation: The shared Conversation.
        max_concurrency: Most agents running at once. Defaults to all.
        **run_kwargs: Passed to every agent's arun.

    Returns:
        The answers, in agent order.

    Raises:
        ValueError: Two different agents share a name.
        Exception: The first failed agent's error, in agent order. Nothing
            from the layer is recorded.
    """
    check_duplicate_agent_names(agents, allow_repeats=True)

    semaphore = asyncio.Semaphore(max_concurrency or len(agents) or 1)
    turns = [
        turns_for(agent.agent_name, conversation) for agent in agents
    ]

    async def run_one(
        agent: Any, prior: List[Dict[str, Any]], task: Any
    ) -> Any:
        async with semaphore:
            return await arun_turn(
                agent, task, messages=prior, **run_kwargs
            )

    answers = list(
        await asyncio.gather(
            *(
                run_one(agent, prior, task)
                for agent, (prior, task) in zip(agents, turns)
            ),
            return_exceptions=True,
        )
    )

    _record_answers(agents, conversation, answers)
    return answers
