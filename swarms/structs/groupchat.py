"""
GroupChat
================

Flow (turn-based, one speaker per turn):

    task -> posted to the shared conversation; every agent sees it
    -> each turn, all agents privately "bid" via respond(score, message):
       a self-rated desire to speak plus the reply they would give
    -> the single highest bidder above `threshold` takes the floor; only its
       message is posted to the conversation
    -> a recency penalty discourages the same agent from speaking twice in a
       row, so the floor passes around the room
    -> stop when no agent bids above `threshold` for a turn (a conversational
       lull), or `max_loops` total messages have been posted

Only one agent speaks per turn, mirroring human turn-taking: everyone listens,
the most motivated/relevant participant jumps in, and the rest stay silent
unless they have something better to add.

Key concepts:

    RESPOND_TOOL
        A forced function-calling schema used to make every agent return a
        structured `(score, message)` bid instead of free-form text.

    threshold
        The minimum (recency-adjusted) score required to take the floor.
        Raising it makes the room more selective; lowering it livelier.

    recency_penalty / recency_window
        How much to subtract from the bid of an agent that spoke within the
        last `recency_window` turns. Prevents one agent from monologuing.

    max_loops
        A hard cap on total posted messages, including the initial user task.

Example:

    from swarms import Agent

    agents = [
        Agent(agent_name="Researcher", model_name="gpt-5.4"),
        Agent(agent_name="Critic", model_name="gpt-5.4"),
    ]

    chat = GroupChat(agents=agents, max_loops=10, threshold=0.6)
    result = chat.run("Discuss the tradeoffs of autonomous multi-agent systems.")
"""

import ast
import asyncio
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List, Optional, Tuple

from swarms.structs.execution_utils import batched_run
from swarms.prompts.groupchat_prompt import GROUPCHAT_DECIDE_PROMPT
from swarms.structs.context_utils import messages_for
from swarms.structs.agent import Agent
from swarms.structs.comms_channel import (
    CommsChannel,
    claim_agents,
)
from swarms.structs.conversation import Conversation
from swarms.structs.serialization import SerializableMixin
from swarms.utils.finite_float import finite_float
from swarms.utils.formatter import formatter
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.tools.tool_choice import forced_tool_choice
from swarms.utils.litellm_wrapper import LiteLLM
from swarms.utils.loguru_logger import initialize_logger
from swarms.telemetry.otel import capture_init, trace_run
from swarms.structs.usage_utils import total_usage

logger = initialize_logger(log_folder="groupchat")

RESPOND_TOOL = {
    # Forced tool call, so every speaking decision is machine-readable
    "type": "function",
    "function": {
        "name": "respond",
        "description": (
            "Decide whether to reply in the groupchat. Set score 0..1 for how much "
            "you want to speak. If you don't want to speak, set message to empty string."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "score": {
                    "type": "number",
                    "description": "How much you want to respond (0 = silent, 1 = strongly want to).",
                    "minimum": 0,
                    "maximum": 1,
                },
                "message": {
                    "type": "string",
                    "description": "Your reply to the group, or empty string if you don't want to speak.",
                },
            },
            "required": ["score", "message"],
        },
    },
}

RESPOND_CHOICE = forced_tool_choice(RESPOND_TOOL)

SCORE_ONLY_TOOL = {
    "type": "function",
    "function": {
        "name": "respond",
        "description": "Bid for the floor in the groupchat with a score 0..1.",
        "parameters": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
            },
            "required": ["score"],
        },
    },
}

BID_ONLY_NOTE = (
    "\nThis turn is a bid only: call respond with your score alone."
    " If you win the floor you will be asked for your reply next."
)

FLOOR_NOTE = (
    "\nYou bid highest and have the floor: call respond with your"
    " score and your full reply to the group in message."
)


def _extract_args(tool_output: Any) -> Tuple[float, str]:
    """Parse and normalize a forced ``respond()`` tool call.

    Args:
        tool_output: Raw provider output from the forced tool invocation. Some
            providers return a single tool-call dictionary, while others return
            a list of tool-call dictionaries.

    Returns:
        A ``(score, message)`` pair. Invalid or missing output is treated as a
        silent decision: ``(0.0, "")``. Scores are clamped into the ``0..1``
        range and messages are stripped of surrounding whitespace.
    """
    # An agent whose output_type renders to text hands back the repr of the tool-call list, not the list.
    if isinstance(tool_output, str):
        try:
            tool_output = ast.literal_eval(tool_output)
        except (ValueError, SyntaxError):
            return 0.0, ""

    if isinstance(tool_output, list):
        tool_output = tool_output[0] if tool_output else None
    if not tool_output:
        return 0.0, ""

    # Providers return either a plain dict or a pydantic object whose function/arguments are attributes.
    if not isinstance(tool_output, dict) and hasattr(
        tool_output, "model_dump"
    ):
        try:
            tool_output = tool_output.model_dump()
        except Exception:
            pass

    if isinstance(tool_output, dict):
        fn = tool_output.get("function")
    else:
        fn = getattr(tool_output, "function", None)
    if not fn:
        return 0.0, ""

    if isinstance(fn, dict):
        args = fn.get("arguments")
    else:
        args = getattr(fn, "arguments", None)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return 0.0, ""
    if not isinstance(args, dict):
        return 0.0, ""

    score = finite_float(args.get("score", 0.0)) or 0.0
    message = str(args.get("message", "")).strip()
    return max(0.0, min(1.0, score)), message


class GroupChat(SerializableMixin):
    """Coordinate a turn-based, self-selecting agent groupchat.

    Each turn every agent privately bids on whether to speak; the single
    highest (recency-adjusted) bidder above ``threshold`` takes the floor and
    its reply is the only message posted. This mirrors human turn-taking:
    everyone listens to the same conversation, the most motivated participant
    jumps in, and the rest stay silent unless they can do better next turn.

    There is no fixed speaking order — who speaks emerges from the bids — but a
    ``recency_penalty`` discourages one agent from monologuing so the floor
    moves around the room.

    The conversation stops when either:

    - ``max_loops`` total messages have been posted, or
    - no agent bids above ``threshold`` for a turn (a conversational lull).
    """

    _to_dict_exclude = ("agents", "conversation")

    def __init__(
        self,
        name: str = "dynamic-groupchat",
        description: str = "Agents take turns; one speaker per turn.",
        agents: Optional[List[Agent]] = None,
        max_loops: int = 20,
        threshold: float = 0.5,
        recency_penalty: float = 0.3,
        recency_window: int = 1,
        output_type: str = "str-all-except-first",
        verbose: bool = False,
        auto_equip: bool = True,
        channel: Optional[CommsChannel] = None,
        score_only_bids: bool = False,
        before_post: Optional[
            Callable[[str, str], Optional[str]]
        ] = None,
        after_post: Optional[Callable[[str, str], Any]] = None,
    ):
        """Initialize the turn-based groupchat runtime.

        Args:
            name: Human-readable name used in logs and serialized state.
            description: Short description of the chat structure.
            agents: Agents participating in the conversation. At least two are
                required for a meaningful discussion.
            max_loops: Maximum number of messages posted before stopping. The
                initial user task counts as the first message.
            threshold: Minimum (recency-adjusted) bid required to take the
                floor. A turn where no agent clears it ends the chat.
            recency_penalty: Amount subtracted from the bid of any agent that
                spoke within the last ``recency_window`` turns. Discourages a
                single agent from monologuing. Set to ``0.0`` to disable.
            recency_window: How many of the most recent speakers are subject to
                the recency penalty. Set to 0 to disable.
            output_type: Format passed to ``history_output_formatter``.
            verbose: Whether to emit internal log messages and print each
                posted message as a panel to stdout.
            auto_equip: When ``True`` (default), automatically inject
                ``RESPOND_TOOL`` into any agent that doesn't already carry it,
                so every agent can produce a machine-readable speaking bid.
                Set to ``False`` if your agents already declare the tool
                themselves.
            score_only_bids: When True, agents bid a score alone and only
                the winner writes a reply, at one extra call per turn.
            before_post: Called as ``(sender_name, reply)`` after a speaker
                wins the floor and before the reply is posted. Return the
                reply, edited or not, to post it; return ``None`` to drop it
                and let the next-best bid take the floor instead.
            after_post: Called as ``(sender_name, reply)`` after a reply is
                posted, for logging and moderation.

        Raises:
            ValueError: If fewer than two agents are provided, or if
                recency_window is negative.
        """
        self.name = name
        self.description = description
        self.agents = agents
        self.max_loops = max_loops
        self.threshold = threshold
        self.recency_penalty = recency_penalty
        self.recency_window = recency_window
        self.output_type = output_type
        self.verbose = verbose
        self.auto_equip = auto_equip
        self.score_only_bids = score_only_bids
        self.before_post = before_post
        self.after_post = after_post

        if self.recency_window < 0:
            raise ValueError("recency_window must be 0 or more.")

        self.channel = channel
        claim_agents(self.agents, channel, self.name)
        self.conversation = Conversation(
            time_enabled=False, channel=channel
        )

        # agents may be None, the documented error is ValueError not TypeError
        if self.agents is None or len(self.agents) < 2:
            raise ValueError("GroupChat requires at least 2 agents.")

        if self.auto_equip:
            self._ensure_respond_tool()

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def _ensure_respond_tool(self) -> None:
        """Inject ``RESPOND_TOOL`` into agents that do not already carry it.

        Without the ``respond`` tool an agent's speaking decision can never be
        parsed, so it would sit silent for the whole chat. The agent's LLM
        client bakes ``tools_list_dictionary`` in at construction time, so
        after appending the schema the client is rebuilt via
        ``llm_handling()``.
        """
        for agent in self.agents:
            tools = agent.tools_list_dictionary or []
            if any(
                tool.get("function", {}).get("name") == "respond"
                for tool in tools
                if isinstance(tool, dict)
            ):
                continue
            agent.tools_list_dictionary = [*tools, RESPOND_TOOL]
            agent.llm = agent.llm_handling()
            self._log(
                "info",
                f"Injected respond tool into {agent.agent_name}",
            )

    def _other_agents(self, exclude: str) -> str:
        """Return a comma-separated list of peers visible to one agent."""
        return ", ".join(
            a.agent_name
            for a in self.agents
            if a.agent_name != exclude
        )

    def _decide_sync(
        self,
        agent: Agent,
        sender: str,
        message: str,
        floor: bool = False,
    ) -> Tuple[float, str]:
        """Ask one agent whether it wants to respond to a message.

        Runs the agent (which carries the ``respond`` tool in its
        ``tools_list_dictionary``) and extracts the structured ``(score,
        message)`` from the resulting tool call. Synchronous because
        ``Agent.run`` is blocking; the async agent loop invokes this method
        via ``asyncio.to_thread`` so one slow model call cannot block the
        whole groupchat.
        """
        prompt = GROUPCHAT_DECIDE_PROMPT.format(
            agent_name=agent.agent_name,
            other_agents=self._other_agents(agent.agent_name),
            sender=sender,
            message=message,
        )
        if self.score_only_bids:
            prompt += FLOOR_NOTE if floor else BID_ONLY_NOTE
        previous_output_type = getattr(agent, "output_type", None)
        agent.output_type = "final"
        llm = getattr(agent, "llm", None)
        forced = isinstance(llm, LiteLLM)
        if forced:
            previous_tool_choice = llm.tool_choice
            previous_tools = llm.tools_list_dictionary
            llm.tool_choice = forced_tool_choice(
                RESPOND_TOOL,
                llm.reasoning_effort,
                llm.reasoning_enabled,
            )
            if self.score_only_bids and not floor:
                llm.tools_list_dictionary = [SCORE_ONLY_TOOL]
        try:
            # Typed turns let the agent tell its own prior speech from a peer's.
            tool_output = agent.run(
                task=prompt,
                messages=messages_for(
                    agent.agent_name, self.conversation
                ),
            )
            # print(f"Agent {agent.agent_name} response: {tool_output}")
        except Exception as e:
            # Surface failures: a swallowed error looks exactly like "the agent chose to stay silent".
            logger.warning(
                f"[{self.name}] {agent.agent_name} failed to bid: "
                f"{type(e).__name__}: {e}"
            )
            return 0.0, ""
        finally:
            agent.output_type = previous_output_type
            if forced:
                llm.tool_choice = previous_tool_choice
                llm.tools_list_dictionary = previous_tools

        score, reply = _extract_args(tool_output)
        self._log(
            "info",
            f"{agent.agent_name} bid {score:.2f}, returned: "
            f"{str(tool_output)[:200]!r}",
        )
        return score, reply

    def _post(
        self,
        sender: str,
        content: str,
        score: Optional[float],
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ) -> None:
        """Record a message in the shared conversation and optionally print it.

        There are no per-agent inboxes: every agent reads the same
        ``Conversation`` when it builds its next bid, so a single append makes
        the message visible to everyone the following turn.

        When ``streaming_callback`` is provided, the posted message is replayed
        token-by-token to the callback before being recorded, so consumers can
        render the speaker's reply as it "arrives" — mirroring the live
        streaming of ``SequentialWorkflow`` / ``AgentRearrange`` where one agent
        speaks at a time.
        """
        if streaming_callback is not None:
            self._stream_reply(sender, content, streaming_callback)

        metadata = {"score": score} if score is not None else None
        self.conversation.add(
            role=sender, content=content, metadata=metadata
        )
        self._log(
            "info",
            f"{sender} -> {content[:80]} "
            f"(score={'-' if score is None else f'{score:.2f}'})",
        )
        if self.verbose:
            title = (
                f"{sender}"
                if score is None
                else f"{sender}  (score={score:.2f})"
            )
            style = "bold green" if score is None else "bold blue"
            formatter.print_panel(content, title=title, style=style)

    def _stream_reply(
        self,
        sender: str,
        content: str,
        streaming_callback: Callable[[str, str, bool], None],
    ) -> None:
        """Replay a posted message to ``streaming_callback`` as token chunks.

        The groupchat is turn-based — exactly one agent holds the floor per
        turn — so its reply is generated atomically (inside the bid) rather than
        streamed live. To still offer the token-over-time experience of the
        other swarm structures, the finished reply is chunked on whitespace and
        emitted one piece at a time, followed by a final empty-chunk sentinel.

        The callback signature matches the rest of the framework:
        ``streaming_callback(agent_name: str, chunk: str, is_final: bool)``.
        ``is_final=True`` marks the end of this speaker's turn.
        """
        words = content.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else f"{word} "
            if chunk:
                streaming_callback(sender, chunk, False)
        streaming_callback(sender, "", True)

    async def _collect_bids(
        self, sender: str, message: str
    ) -> List[Tuple[Agent, float, str]]:
        """Ask every agent, concurrently, for a speaking bid this turn.

        Each agent returns a ``(score, message)`` pair: how much it wants the
        floor and the reply it would give. Bidding is the cheap "do I have
        something to add right now?" instinct — it runs in parallel for speed,
        but at most one bid is ever posted (see ``_select_speaker``). Agent
        calls are blocking, so each runs in its own thread via
        ``asyncio.to_thread`` and one slow model cannot stall the turn.
        """
        results = await asyncio.gather(
            *(
                asyncio.to_thread(
                    self._decide_sync, agent, sender, message
                )
                for agent in self.agents
            )
        )
        return [
            (agent, score, reply)
            for agent, (score, reply) in zip(self.agents, results)
        ]

    def _select_speaker(
        self,
        bids: List[Tuple[Agent, float, str]],
        recent: set,
    ) -> Optional[Tuple[Agent, float, str]]:
        """Pick the single agent that takes the floor this turn.

        The winner is the highest *recency-adjusted* bid that (a) carries a
        non-empty reply, unless score_only_bids is set, and (b) clears
        ``threshold``. Agents that spoke within
        the last ``recency_window`` turns have ``recency_penalty`` subtracted
        from their score, so the floor passes around instead of one agent
        monologuing. Returns ``None`` when nobody clears the bar — a lull that
        ends the conversation.

        Returns:
            ``(agent, raw_score, reply)`` for the chosen speaker, or ``None``.
        """
        best: Optional[Tuple[Agent, float, str]] = None
        best_adjusted = self.threshold

        for agent, score, reply in bids:
            if not reply and not self.score_only_bids:
                continue
            adjusted = score
            if agent.agent_name in recent:
                adjusted -= self.recency_penalty
            if adjusted <= best_adjusted:
                continue
            best_adjusted = adjusted
            best = (agent, score, reply)

        return best

    async def _run_async(
        self,
        task: str,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ) -> Any:
        """Run the turn-based groupchat and return formatted history.

        Each turn: collect a bid from every agent,
        let the single highest (recency-adjusted) bidder speak, and post only
        that reply. The loop stops at the first lull — a turn where no agent
        clears ``threshold`` — or once ``max_loops`` messages have been posted.

        Args:
            task: Initial user message that seeds the conversation.
            streaming_callback: Optional ``(agent_name, chunk, is_final)``
                callback. Each posted message — the initial user task and every
                speaker's reply — is streamed to it token-by-token, with an
                ``is_final=True`` sentinel marking the end of each turn.

        Returns:
            Conversation history formatted according to ``self.output_type``.
        """
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(
                max_workers=max(1, len(self.agents or ()))
            )
        )
        self._log("info", f"[{self.name}] initial task: {task}")

        self.conversation = Conversation(
            time_enabled=False, channel=self.channel
        )

        self._post(
            sender="User",
            content=task,
            score=None,
            streaming_callback=streaming_callback,
        )
        last_sender, last_message = "User", task

        recent: "deque[str]" = deque(maxlen=self.recency_window)
        message_count = 1  # the user task counts as the first message

        while message_count < self.max_loops:
            bids = await self._collect_bids(last_sender, last_message)

            selection = self._select_speaker(bids, set(recent))
            reply: Optional[str] = None
            while selection is not None:
                agent, score, candidate = selection
                if self.score_only_bids:
                    _, candidate = await asyncio.to_thread(
                        self._decide_sync,
                        agent,
                        last_sender,
                        last_message,
                        True,
                    )
                    if not candidate:
                        logger.warning(
                            f"[{self.name}] {agent.agent_name} gave no reply"
                        )
                        break
                if self.before_post is not None:
                    candidate = self.before_post(
                        agent.agent_name, candidate
                    )
                if candidate is None:
                    bids = [
                        bid for bid in bids if bid[0] is not agent
                    ]
                    selection = self._select_speaker(
                        bids, set(recent)
                    )
                    continue
                reply = candidate
                break

            if reply is None:
                if selection is not None:
                    break
                # No reply at all on the first turn is almost never a lull; it is a bad model name or missing key.
                if message_count == 1 and not any(
                    (score if self.score_only_bids else reply)
                    for _, score, reply in bids
                ):
                    logger.warning(
                        f"[{self.name}] No agent produced a reply on the first "
                        "turn. The chat will end immediately. Likely causes: an "
                        "invalid model_name, a missing/invalid API key, a "
                        "model without function-calling support, or replies "
                        "that are not a parseable respond() tool call. Run "
                        "with verbose=True to see each agent's bid."
                    )
                else:
                    self._log(
                        "info",
                        "no agent cleared the threshold — lull, stopping",
                    )
                break

            self._post(
                sender=agent.agent_name,
                content=reply,
                score=score,
                streaming_callback=streaming_callback,
            )
            if self.after_post is not None:
                self.after_post(agent.agent_name, reply)
            recent.append(agent.agent_name)
            last_sender, last_message = agent.agent_name, reply
            message_count += 1

        return history_output_formatter(
            conversation=self.conversation, type=self.output_type
        )

    @trace_run("GroupChat.run", input_params=("task",))
    def run(
        self,
        task: str,
        streaming_callback: Optional[
            Callable[[str, str, bool], None]
        ] = None,
    ) -> Any:
        """Synchronously run the groupchat until a lull or ``max_loops``.

        Args:
            task: Initial user task or message for the group.
            streaming_callback: Optional ``(agent_name, chunk, is_final)``
                callback that receives each posted message as a stream of token
                chunks, with ``is_final=True`` marking the end of a speaker's
                turn. Matches the streaming signature used across the framework
                (``ConcurrentWorkflow``, ``HierarchicalSwarm``, etc.).

        Returns:
            Formatted conversation output from ``_run_async``.
        """
        return asyncio.run(
            self._run_async(
                task, streaming_callback=streaming_callback
            )
        )

    def run_batch(self, tasks: List[str]) -> List[Any]:
        """Run the groupchat in batch mode.

        Args:
            tasks: List of user tasks or messages for the group.

        Returns:
            List of formatted conversation outputs from ``_run_async``.
        """
        return batched_run(self.run, tasks)

    @property
    def usage(self) -> dict:
        """
        Provider token usage summed over every agent this structure holds.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
