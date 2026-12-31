from typing import Optional

from swarms.utils.litellm_tokenizer import DEFAULT_MODEL, count_tokens

MAX_SUBTASK_ITERATIONS = 100
TOOL_OUTPUT_CONTEXT_SHARE = 0.25
DEFAULT_TOOL_OUTPUT_TOKENS = 4096


def truncate_tool_output(
    text: str,
    context_window: Optional[int] = None,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Cap a tool result at a share of the context window.

    Args:
        text: Tool output text.
        context_window: Optional model context length in tokens.
        model_name: Tokenizer model name.

    Returns:
        str: Original text or truncated text with a notice.
    """
    if not text:
        return text

    budget = (
        int(context_window * TOOL_OUTPUT_CONTEXT_SHARE)
        if context_window
        else DEFAULT_TOOL_OUTPUT_TOKENS
    )

    total_tokens = count_tokens(text, model=model_name)
    if total_tokens <= budget:
        return text

    kept = text[: max(1, int(len(text) * budget / total_tokens))]
    kept_tokens = count_tokens(kept, model=model_name)
    while kept_tokens > budget and len(kept) > 1:
        kept = kept[: int(len(kept) * 0.9)]
        kept_tokens = count_tokens(kept, model=model_name)

    return (
        kept
        + "\n... (output truncated: showing the first "
        + f"{kept_tokens} of {total_tokens} tokens)"
    )
