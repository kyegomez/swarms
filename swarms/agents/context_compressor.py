from typing import Any, Dict, List, Optional

from loguru import logger

from swarms.utils.litellm_wrapper import (
    add_usage,
    usage_from_response,
)
from swarms.utils.llm_backend import completion

COMPRESSION_SYSTEM_PROMPT = """
You are a conversation compression expert. Produce a faithful, dense summary of an ongoing agent conversation so the agent can continue without losing critical context.

Requirements:
- Preserve every concrete fact, decision, constraint, tool result, file path, and open question.
- Preserve the original task, user instructions, errors, and failed attempts.
- Drop conversational filler and redundant restatements.
- Output ONLY the summary body. No preamble.
"""

COMPRESSION_USER_TEMPLATE = """Compress the following agent conversation into a dense summary that the agent can use as its new working memory:

<conversation>
{history}
</conversation>

Produce the compressed memory now."""


class ContextCompressor:
    """Two-tier context compressor for autonomous agent runs.

    Tier 1 prunes oversized older tool outputs in place without an LLM
    call. Tier 2 summarizes full history when token usage crosses the
    configured fraction of context_length.

    Args:
        threshold: Fraction of context_length triggering compression.
        prune_threshold: Fraction of context_length at which old tool
            results are shortened.
        summarizer_model: Optional override model for summarization.
        summarizer_temperature: Optional temperature for summarization.
        summarizer_max_tokens: Maximum summary output tokens.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        summarizer_model: Optional[str] = None,
        summarizer_temperature: Optional[float] = None,
        summarizer_max_tokens: int = 4000,
        prune_threshold: float = 0.45,
    ):
        if not 0.0 < threshold <= 1.0:
            raise ValueError(
                f"threshold must be in (0, 1], got {threshold}"
            )
        if not 0.0 < prune_threshold <= 1.0:
            raise ValueError(
                "prune_threshold must be in (0, 1], got "
                f"{prune_threshold}"
            )
        self.threshold = threshold
        self.prune_threshold = prune_threshold
        self.summarizer_model = summarizer_model
        self.summarizer_temperature = summarizer_temperature
        self.summarizer_max_tokens = summarizer_max_tokens

    def prune_tool_outputs(
        self,
        messages: List[Dict[str, Any]],
        keep_recent: int = 4,
        max_chars: int = 500,
    ) -> bool:
        """Replace oversized older tool results with compact stubs.

        Args:
            messages: Mutable list of chat message dictionaries.
            keep_recent: Number of trailing messages left untouched.
            max_chars: Character threshold above which old tool outputs
                are pruned.

        Returns:
            bool: True if at least one tool output was pruned.
        """
        cutoff = max(0, len(messages) - keep_recent)
        pruned = False
        for msg in messages[:cutoff]:
            outputs = (
                msg
                if msg.get("role") == "tool"
                else msg.get("tool_results", {})
            )
            for key, text in outputs.items():
                if isinstance(text, str) and len(text) > max_chars:
                    outputs[key] = (
                        text[:200]
                        + f"\n... (pruned {len(text)} chars of older "
                        "tool output)"
                    )
                    pruned = True
        return pruned

    def usage_ratio(self, agent: Any) -> float:
        """Return current token usage as a fraction of context_length."""
        context_length = getattr(agent, "context_length", None)
        if not context_length:
            return 0.0
        tokens = agent.short_memory.count_history_tokens()
        return tokens / float(context_length)

    def should_compress(self, agent: Any) -> bool:
        """Return True once history usage crosses threshold."""
        context_length = getattr(agent, "context_length", None)
        if not context_length:
            return False
        history = getattr(
            agent.short_memory, "conversation_history", None
        )
        if (
            isinstance(history, list)
            and self._history_bytes(history)
            < self.threshold * context_length
        ):
            return False
        return self.usage_ratio(agent) >= self.threshold

    @staticmethod
    def _history_bytes(history: list) -> int:
        """Return an upper bound on the UTF-8 byte size of history."""
        return sum(
            len(
                f"[{m.get('timestamp')}] {m.get('role')}: "
                f"{m.get('content')}\n\n".encode()
            )
            for m in history
        )

    def _summarize(self, agent: Any, history: str) -> str:
        """Call the summarizer model and return the summary text."""
        model = self.summarizer_model or getattr(
            agent, "model_name", None
        )
        if not model:
            raise ValueError(
                "No summarizer_model configured and agent has no "
                "model_name"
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
            drop_params=True,
            **endpoint,
        )
        call_usage = usage_from_response(response)
        agent_usage = getattr(agent, "_usage", None)
        if agent_usage is not None and call_usage is not None:
            add_usage(
                agent_usage,
                call_usage,
                per_call=getattr(agent, "_usage_per_call", None),
            )
        choice = response.choices[0]
        summary = choice.message.content
        if not summary or not summary.strip():
            raise ValueError(
                f"Summarizer {model} returned no text "
                f"(finish_reason="
                f"{getattr(choice, 'finish_reason', None)}), "
                "keeping the uncompressed history"
            )
        return summary

    def compress(self, agent: Any) -> Optional[str]:
        """Summarize history and compact agent.short_memory."""
        history = agent.short_memory.return_history_as_string()
        if not history.strip():
            return None

        prior = agent.short_memory.count_history_tokens()
        name = getattr(agent, "agent_name", "agent")
        logger.info(
            f"[ContextCompressor] Compressing '{name}' at "
            f"{prior} / {agent.context_length} tokens"
        )
        summary = self._summarize(agent, history)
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
        return summary

    def maybe_compress(self, agent: Any) -> Optional[str]:
        """Compress when over threshold; swallow errors and return None."""
        if not self.should_compress(agent):
            return None
        try:
            return self.compress(agent)
        except Exception as exc:
            logger.error(
                f"[ContextCompressor] Compression failed: {exc}."
            )
            return None
