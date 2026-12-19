"""
Turn-based groupchat: agents bid each turn and one speaker takes the floor.

Each agent calls respond with a score and a reply. The highest recency-adjusted
bid above threshold is posted. The chat stops at a lull or max_loops messages.
"""

import ast
import asyncio
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List, Optional, Tuple

from swarms.prompts.groupchat_prompt import GROUPCHAT_DECIDE_PROMPT
from swarms.structs.agent import Agent
from swarms.structs.comms_channel import (
    CommsChannel,
    claim_agents,
)
from swarms.structs.context_utils import messages_for
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.ma_utils import check_duplicate_agent_names
from swarms.structs.serialization import SerializableMixin
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import capture_init, trace_run
from swarms.utils.finite_float import finite_float
from swarms.utils.formatter import formatter
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import LiteLLM
from swarms.utils.loguru_logger import initialize_logger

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
    """Parse a respond tool call into a score and message.

    Args:
        tool_output: Raw provider output from the tool invocation.

    Returns:
        A score and message pair. Invalid output becomes 0.0 and an
        empty string.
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
    """
    Coordinate a turn-based groupchat with one speaker per turn.

    Agents bid each turn. The highest recency-adjusted bid above
    threshold takes the floor. The chat stops at a lull or max_loops
    messages.

    Args:
        name: Name used in logs and serialized state.
        description: Short description of the chat.
        agents: Participating agents. At least two are required.
        max_loops: Maximum messages posted, including the user task.
        threshold: Minimum recency-adjusted bid required to speak.
        recency_penalty: Amount subtracted from recent speakers.
        recency_window: How many recent speakers get the penalty.
        output_type: Format passed to history_output_formatter.
        verbose: Whether to log and print each posted message.
        auto_equip: Inject RESPOND_TOOL into agents that lack it.
        channel: Optional shared communications channel.
        score_only_bids: Bid a score only; the winner writes the reply.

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
    ):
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

        if self.recency_window < 0:
            raise ValueError("recency_window must be 0 or more.")

        # agents may be None, the documented error is ValueError not TypeError
        if self.agents is None or len(self.agents) < 2:
            raise ValueError("GroupChat requires at least 2 agents.")

        check_duplicate_agent_names(self.agents)

        self.channel = channel
        claim_agents(self.agents, channel, self.name)
        self.conversation = Conversation(
            time_enabled=False, channel=channel
        )

        if self.auto_equip:
            self._ensure_respond_tool()

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def _ensure_respond_tool(self) -> None:
        """Inject RESPOND_TOOL into agents that do not already carry it."""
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
        """Ask one agent for a speaking bid and reply."""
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
        score_only = (
            isinstance(llm, LiteLLM)
            and self.score_only_bids
            and not floor
        )
        if score_only:
            previous_tools = llm.tools_list_dictionary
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
            if score_only:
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
        """Record a message in the shared conversation."""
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
        """Replay a posted message to streaming_callback as token chunks."""
        words = content.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else f"{word} "
            if chunk:
                streaming_callback(sender, chunk, False)
        streaming_callback(sender, "", True)

    async def _collect_bids(
        self, sender: str, message: str
    ) -> List[Tuple[Agent, float, str]]:
        """Ask every agent, concurrently, for a speaking bid this turn."""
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

        Returns:
            The chosen agent, raw score, and reply, or None on a lull.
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

        Args:
            task: Initial user message that seeds the conversation.
            streaming_callback: Optional agent_name, chunk, is_final callback.

        Returns:
            Conversation history formatted according to output_type.
        """
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(
                max_workers=max(1, len(self.agents or ()))
            )
        )
        self._log("info", f"[{self.name}] initial task: {task}")

        self.conversation.reset()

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
            if selection is None:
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

            agent, score, reply = selection
            if self.score_only_bids:
                _, reply = await asyncio.to_thread(
                    self._decide_sync,
                    agent,
                    last_sender,
                    last_message,
                    True,
                )
                if not reply:
                    logger.warning(
                        f"[{self.name}] {agent.agent_name} gave no reply"
                    )
                    break
            self._post(
                sender=agent.agent_name,
                content=reply,
                score=score,
                streaming_callback=streaming_callback,
            )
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
        """Synchronously run the groupchat until a lull or max_loops.

        Args:
            task: Initial user task or message for the group.
            streaming_callback: Optional agent_name, chunk, is_final callback.

        Returns:
            Formatted conversation output.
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
            List of formatted conversation outputs.
        """
        return batched_run(self.run, tasks)

    @property
    def usage(self) -> dict:
        """Return provider token usage summed over every agent.

        Returns:
            A dict of input, output, cached, reasoning, and total tokens.
        """
        return total_usage(self)
