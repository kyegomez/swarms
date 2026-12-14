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

from typing import Any, Dict, List, Optional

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

    The newest turn becomes the task only when someone else spoke it. When
    the agent about to run produced it (an assistant turn), the turn stays
    in the prefix and fallback becomes the task, so an agent is never
    handed its own answer as an instruction.

    Args:
        messages: Turns from :func:`messages_for`, oldest first.
        fallback: Task text used when there are no turns, the newest turn
            is blank, or the newest turn is the agent's own answer.

    Returns:
        ``(prior_messages, task)``.
    """
    if not messages:
        return [], fallback
    # A blank newest turn would reach Agent.run as an empty task, which it rejects
    last = messages[-1]
    if not str(last["content"]).strip():
        return messages[:-1], fallback
    if last["role"] == "assistant":
        return messages, fallback
    return messages[:-1], last["content"]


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


def get_final_agent_answer(
    agents: List[Any], agent_outputs: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Replace each agent's raw ``run`` output with its final answer.

    The batch form of :func:`agent_answer`, for structures that collect a
    whole layer of workers at once. Anything without a usable final message
    keeps whatever ``run`` returned.

    Args:
        agents: The agents that produced ``agent_outputs``.
        agent_outputs: Maps agent name to the value ``run`` returned.
            Not mutated; a new mapping is returned.

    Returns:
        The same mapping with transcripts replaced by answers.
    """
    answers = dict(agent_outputs)
    for agent in agents:
        name = getattr(agent, "agent_name", None)
        if name in answers:
            answers[name] = agent_answer(
                agent, fallback=answers[name]
            )
    return answers


def run_on_conversation(agent: Any, conversation: Any) -> str:
    """Run ``agent`` on the shared conversation and record its answer.

    The conversation is delivered as typed chat turns - the agent's own
    messages as ``assistant``, everyone else's as labelled ``user`` turns -
    so the model can tell its own prior output from a peer's and the request
    keeps a stable prefix for caching.

    Args:
        agent: The agent to run.
        conversation: The shared ``Conversation``, appended to in place with
            the agent's answer.

    Returns:
        str: The agent's answer.
    """
    prior, task = split_last_turn(
        messages_for(agent.agent_name, conversation)
    )
    response = agent.run(task=task, messages=prior)

    # run() honours output_type, which by default is the whole conversation, not the answer.
    answer = agent_answer(agent, fallback=response)
    conversation.add(agent.agent_name, answer)
    return answer
