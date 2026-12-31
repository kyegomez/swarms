from datetime import datetime
from typing import List, Optional


def get_time() -> str:
    """Return the current local date as one cache-friendly prompt line.

    Returns:
        str: Formatted date string.
    """
    now = datetime.now().astimezone()
    return f"Current date and time: {now.strftime('%A, %B %d, %Y')}\n"


def autonomous_agent_system_prompt() -> str:
    """Build the autonomous agent system prompt.

    Returns:
        str: System prompt text.
    """
    return f"""You are an elite autonomous agent operating in a direct tool-use loop by The Swarms Corporation.

Time: {get_time()}
## WORKFLOW
1. Inspect the environment and files first using read, grep, glob, or list.
2. Prefer edit or patch over write when modifying existing files, and pass offset/limit to read for large files.
3. Use todowrite and todoread to track multi-step work when helpful, and lsp for diagnostics or symbol lookup.
4. Use bash for tests/builds, webfetch/websearch for web lookup, skill for SKILL.md instructions, question for user input, and sub-agent tools for parallel delegation.
5. Handle tool errors by adjusting arguments or approach; never repeat an identical failing call.
6. Respond with plain text (no tool calls) once the task is complete.
"""


def get_autonomous_agent_prompt(
    include_think_tool: bool = False,
) -> str:
    """Return the autonomous agent system prompt.

    Args:
        include_think_tool: Retained for backwards compatibility.

    Returns:
        str: System prompt string.
    """
    return autonomous_agent_system_prompt()


def get_autonomous_agent_prompt_with_context(
    agent_name: Optional[str] = None,
    agent_description: Optional[str] = None,
    available_tools: Optional[List[str]] = None,
) -> str:
    """Return the autonomous agent prompt with role and tool context.

    Args:
        agent_name: Optional agent name.
        agent_description: Optional role description.
        available_tools: Optional list of available tool names.

    Returns:
        str: Contextualized system prompt string.
    """
    prompt = autonomous_agent_system_prompt()
    if agent_name:
        prompt = prompt.replace(
            "You are an elite autonomous agent",
            f"You are {agent_name}, an elite autonomous agent",
        )
    if agent_description:
        prompt += f"\n## AGENT ROLE\n{agent_description}\n"
    if available_tools:
        listed = "\n".join(f"- {t}" for t in available_tools[:20])
        prompt += f"\n## AVAILABLE TOOLS\n{listed}\n"
        if len(available_tools) > 20:
            prompt += (
                f"(and {len(available_tools) - 20} more tools)\n"
            )
    return prompt
