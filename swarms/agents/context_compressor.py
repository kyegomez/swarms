"""
Context window compression for autonomous (``max_loops="auto"``) agent runs.

When an agent's conversation history approaches its context window limit,
this module summarizes the accumulated history and replaces it with a dense
summary, preserving the system prompt and keeping the agent within its token
budget for an unbounded run.
"""

import json
from typing import Any, Optional

from loguru import logger

from swarms.utils.litellm_tokenizer import count_tokens
from swarms.utils.litellm_wrapper import (
    LiteLLM,
    add_usage,
    usage_from_response,
)
from swarms.utils.llm_backend import completion

COMPRESSION_SYSTEM_PROMPT = """
You are a conversation compression expert. Your job is to produce a faithful, dense summary of an ongoing agent conversation so that the agent can continue its work without losing critical context.

Requirements:
- Preserve every concrete fact, decision, constraint, tool result, and open question.
- Preserve the original task and any user-provided instructions.
- Preserve the latest intermediate conclusions the agent has reached.
- Preserve any error messages, failed attempts, and retry context.
- Drop conversational filler, redundant restatements, and verbose chain-of-thought.
- Output ONLY the summary body. No preamble. No meta commentary.
"""


COMPRESSION_USER_TEMPLATE = """Compress the following agent conversation into a dense summary that the agent can use as its new working memory:

<conversation>
{history}
</conversation>

Produce the compressed memory now."""


class ContextCompressor:
    """
    Monitors an agent's short-term memory token usage during
    ``max_loops="auto"`` runs and compresses the history into a summary when
    usage crosses a configurable fraction of the context window, or sooner
    when the history leaves no room for the tool schemas and the reply.

    The agent's ``system_prompt`` is preserved because it is stored on the
    ``Conversation`` object outside of ``conversation_history``; only the
    turn-by-turn transcript is collapsed into a summary message.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        summarizer_model: Optional[str] = None,
        summarizer_temperature: Optional[float] = None,
        summarizer_max_tokens: int = 4000,
    ):
        """
        Args:
            threshold (float): Fraction of ``context_length`` at which to
                trigger compression (e.g. ``0.9`` fires at 90% full).
            summarizer_model (Optional[str]): Model used to produce the
                summary. If ``None``, the agent's own ``model_name``,
                ``llm_base_url`` and ``llm_api_key`` are used.
            summarizer_temperature (float): Temperature for the summary call.
            summarizer_max_tokens (int): Max tokens for the summary output.
        """
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                f"threshold must be in (0, 1], got {threshold}"
            )
        self.threshold = threshold
        self.summarizer_model = summarizer_model
        self.summarizer_temperature = summarizer_temperature
        self.summarizer_max_tokens = summarizer_max_tokens

    def usage_ratio(self, agent: Any) -> float:
        """Return current token usage as a fraction of the context window."""
        context_length = getattr(agent, "context_length", None)
        if not context_length:
            return 0.0
        # Counts are cached per message, so only messages added since the last check are tokenized.
        tokens = agent.short_memory.count_history_tokens()
        return tokens / float(context_length)

    def should_compress(self, agent: Any) -> bool:
        """True once usage has crossed the threshold, or the history leaves
        no room for the tool schemas and the reply.

        Loop-mode gating (auto vs integer) is now handled by the agent's
        ``context_compression`` flag at construction; this method just
        measures the token budget. Tokens are only counted once the
        history's size in bytes could reach either limit.
        """
        context_length = getattr(agent, "context_length", None)
        if not context_length:
            return False

        # A token is never shorter than one byte, so a history under the budget in bytes cannot exceed it in tokens.
        history = getattr(
            agent.short_memory, "conversation_history", None
        )
        history_bytes = (
            self._history_bytes(history)
            if isinstance(history, list)
            else float("inf")
        )
        if (
            history_bytes >= self.threshold * context_length
            and self.usage_ratio(agent) >= self.threshold
        ):
            return True

        return self._crowds_out_reply(agent, history_bytes)

    def _crowds_out_reply(
        self, agent: Any, history_bytes: float
    ) -> bool:
        """Check whether the history leaves too little room for the reply.

        The reply size and the tools are read from the agent's client when
        it is the built-in one, because llm_args can override max_tokens
        and MCP tools are listed only there. A new summary keeps the system
        prompt and the rules, and is taken to be as long as the last one.
        Another summarizer_max_tokens is kept free for the turns that follow,
        so the next turn does not compress again.

        Args:
            agent: The agent about to send its history.
            history_bytes: Upper bound on the history's size in tokens.

        Returns:
            bool: True when the history, the tool schemas and max_tokens
            exceed context_length and compressing would make them fit.
            False when it would not, so an agent whose max_tokens fills its
            window does not compress on every turn.
        """
        llm = getattr(agent, "llm", None)
        source = llm if isinstance(llm, LiteLLM) else agent
        room = agent.context_length - (
            getattr(source, "max_tokens", None) or 0
        )
        if room < self.summarizer_max_tokens:
            return False

        tools = getattr(source, "tools_list_dictionary", None)
        schemas = (
            json.dumps(tools, default=str, ensure_ascii=False)
            if tools
            else ""
        )
        if history_bytes + len(schemas.encode()) <= room:
            return False

        if schemas:
            room -= count_tokens(schemas, agent.model_name)

        memory = agent.short_memory
        if memory.count_history_tokens() <= room:
            return False

        last_summary = next(
            (
                row["content"]
                for row in reversed(memory.conversation_history)
                if str(row.get("content")).startswith(
                    "[Compressed Memory Summary]"
                )
            ),
            None,
        )
        kept = "\n\n".join(
            filter(
                None,
                (memory.system_prompt, memory.rules, last_summary),
            )
        )
        kept_tokens = (
            count_tokens(kept, agent.model_name) if kept else 0
        )
        return room >= kept_tokens + self.summarizer_max_tokens

    @staticmethod
    def _history_bytes(history: list) -> int:
        """
        Upper bound on the UTF-8 size of the formatted history.

        Args:
            history: The conversation's message dicts.

        Returns:
            int: Bytes in the history as the agent formats it, or slightly more.
        """
        return sum(
            len(
                f"[{message.get('timestamp')}] {message.get('role')}: "
                f"{message.get('content')}\n\n".encode()
            )
            for message in history
        )

    def _summarize(self, agent: Any, history: str) -> str:
        model = self.summarizer_model or getattr(
            agent, "model_name", None
        )
        if not model:
            raise ValueError(
                "No summarizer_model configured and agent has no model_name"
            )
        endpoint = {}
        if self.summarizer_model is None:
            for key, attr in (
                ("base_url", "llm_base_url"),
                ("api_key", "llm_api_key"),
            ):
                if getattr(agent, attr, None):
                    endpoint[key] = getattr(agent, attr)
        response = completion(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": COMPRESSION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": COMPRESSION_USER_TEMPLATE.format(
                        history=history
                    ),
                },
            ],
            temperature=self.summarizer_temperature,
            max_tokens=self.summarizer_max_tokens,
            # RouteHub reads this per call; litellm otherwise inherits it from the last agent built.
            drop_params=True,
            **endpoint,
        )
        call_usage = usage_from_response(response)
        agent_usage = getattr(agent, "_usage", None)
        if agent_usage is not None and call_usage is not None:
            add_usage(agent_usage, call_usage)
        choice = response.choices[0]
        summary = choice.message.content
        if not summary or not summary.strip():
            raise ValueError(
                f"Summarizer {model} returned no text "
                f"(finish_reason="
                f"{getattr(choice, 'finish_reason', None)}), "
                f"keeping the uncompressed history"
            )
        return summary

    def compress(self, agent: Any) -> Optional[str]:
        """
        Summarize the full conversation history and replace it in the
        agent's ``short_memory``. Returns the summary string, or ``None`` if
        there is nothing to compress.
        """
        history = agent.short_memory.return_history_as_string()
        if not history.strip():
            return None

        prior_tokens = agent.short_memory.count_history_tokens()
        agent_name = getattr(agent, "agent_name", "agent")
        logger.info(
            f"[ContextCompressor] Triggering compression for "
            f"'{agent_name}' at {prior_tokens} / "
            f"{agent.context_length} tokens"
        )

        summary = self._summarize(agent, history)

        # Conversation.compact() also wipes and re-seeds MEMORY.md, which would otherwise grow unbounded.
        summary_content = (
            "[Compressed Memory Summary]\n"
            "The following is a compressed summary of earlier "
            "conversation turns, replacing the raw transcript to "
            "stay within the context window.\n\n"
            f"{summary}"
        )
        agent.short_memory.compact(
            summary=summary_content, summary_role="user"
        )

        new_tokens = agent.short_memory.count_history_tokens()
        logger.info(
            f"[ContextCompressor] Compressed {prior_tokens} -> "
            f"{new_tokens} tokens for '{agent_name}'"
        )
        return summary

    def maybe_compress(self, agent: Any) -> Optional[str]:
        """Compress only if conditions are met. Returns the summary or None."""
        if not self.should_compress(agent):
            return None
        try:
            return self.compress(agent)
        except Exception as e:
            logger.error(
                f"[ContextCompressor] Compression failed: {e}. "
                f"Continuing without compression."
            )
            return None
