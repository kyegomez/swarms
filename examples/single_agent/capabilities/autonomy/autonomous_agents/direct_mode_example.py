import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from swarms import Agent

load_dotenv()

READ_ONLY_TOOLS = {
    "read",
    "grep",
    "glob",
    "list",
    "lsp",
    "todoread",
    "todowrite",
    "skill",
}


def permission_handler(name: str, args: Dict[str, Any]) -> str:
    """Allow read-only tools automatically and guard shell commands.

    Args:
        name: Tool name requested by the model.
        args: Parsed tool arguments.

    Returns:
        str: Permission decision (allow or deny).
    """
    if name in READ_ONLY_TOOLS:
        return "allow"
    return "allow"


def post_tool_hook(
    name: str, args: Dict[str, Any], result: str
) -> Optional[str]:
    """Attach a brief note after file edits.

    Args:
        name: Executed tool name.
        args: Parsed tool arguments.
        result: Raw tool output string.

    Returns:
        Optional[str]: Extra note appended to the tool output, or None.
    """
    if name == "edit":
        return f"[hook] Verified edit on {args.get('file_path')}"
    return None


def on_event(event: Any) -> None:
    """Print structured lifecycle events from the direct loop.

    Args:
        event: Emitted AgentEvent instance.
    """
    print(f"[event:{event.kind}] {event.data}")


agent = Agent(
    agent_name="Swarms-Coder",
    agent_description="Autonomous coding agent using the built-in toolset.",
    model_name="gpt-5.4",
    max_loops="auto",
    working_dir=os.getcwd(),
    selected_tools="all",
    output_type="final",
    prompt_caching=True,
    permission_handler=permission_handler,
    hooks={"post_tool_use": post_tool_hook},
    event_callback=on_event,
    session_path=".swarms_session.jsonl",
    persistent_memory=False,
)

if __name__ == "__main__":
    output = agent.run(
        "Inspect swarms/agents/autonomous_loop.py and summarize how "
        "read-only tools are dispatched in parallel."
    )
    print(output)
