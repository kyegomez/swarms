from typing import Optional

from swarms.utils.litellm_tokenizer import DEFAULT_MODEL, count_tokens

MAX_SUBTASK_ITERATIONS = 100
TOOL_OUTPUT_CONTEXT_SHARE = 0.25
DEFAULT_TOOL_OUTPUT_TOKENS = 4096


def truncate_tool_output(
    text: str,
    context_window: Optional[int] = None,
    model_name: str = DEFAULT_MODEL,
    keep_end: bool = False,
) -> str:
    """Cap a tool result at a share of the context window.

    Args:
        text: Tool output text.
        context_window: Optional model context length in tokens.
        model_name: Tokenizer model name.
        keep_end: Keep the start and the end, with the notice between
            them, instead of only the start.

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

    size = max(1, int(len(text) * budget / total_tokens))
    while True:
        end_size = size // 2 if keep_end else 0
        start = text[: size - end_size]
        end = text[len(text) - end_size :]
        kept_tokens = count_tokens(start + end, model=model_name)
        if kept_tokens <= budget or size <= 1:
            break
        size = int(size * 0.9)

    if keep_end:
        return (
            f"{start}\n... (output truncated: left out "
            f"{total_tokens - kept_tokens} of {total_tokens} tokens "
            f"here) ...\n{end}"
        )

    return (
        start
        + "\n... (output truncated: showing the first "
        + f"{kept_tokens} of {total_tokens} tokens)"
    )
