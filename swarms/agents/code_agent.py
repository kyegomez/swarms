import os
from typing import Optional

from swarms.agents.auto_chat_agent import EXIT_COMMANDS
from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.structs.agent import Agent
from swarms.utils.formatter import formatter
from swarms.utils.get_reasoning_efforts import ReasoningEffort

SESSION_FILENAME = "session.jsonl"


def _read_task() -> Optional[str]:
    """Ask for the next message, skipping empty lines.

    Returns:
        Optional[str]: The message, or None when the user ends the
            session with an exit command, Ctrl+C or Ctrl+D.
    """
    while True:
        try:
            typed = formatter.console.input(
                "\n[bold cyan]You[/bold cyan] "
                "[bold green]❯[/bold green] "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if typed.lower() in EXIT_COMMANDS:
            return None
        if typed:
            return typed


def create_code_agent(
    model_name: str = DEFAULT_MODEL_NAME,
    effort: Optional[ReasoningEffort] = None,
) -> Agent:
    """Build the agent behind swarms code.

    It works in the current directory, streams its replies, answers
    with up to the model's own output limit and saves its history in
    WORKSPACE_DIR.

    Args:
        model_name: The model to use.
        effort: The reasoning effort. None uses the model's default.

    Returns:
        Agent: An interactive agent with max_loops set to auto.
    """
    agent = Agent(
        agent_name="Swarms Code",
        agent_description="A coding agent that works in the user's project.",
        model_name=model_name,
        reasoning_effort=effort,
        max_loops="auto",
        max_tokens=None,
        interactive=True,
        streaming_on=True,
        working_dir=os.getcwd(),
    )
    agent.session_path = os.path.abspath(
        os.path.join(agent.workspace.dir, SESSION_FILENAME)
    )

    return agent


def run_code_session(
    agent: Agent, task: Optional[str] = None
) -> None:
    """Chat with the agent until the user ends the session.

    A failed or interrupted turn returns to the prompt, so the session
    and its history carry on.

    Args:
        agent: The agent to talk to.
        task: The first message. None asks for it.
    """
    task = (task or "").strip() or _read_task()

    while task is not None:
        try:
            agent.run(task)
        except KeyboardInterrupt:
            formatter.console.print("\n[yellow]Stopped.[/yellow]")
        except Exception as error:
            formatter.console.print(
                f"\nError: {error}", style="red", markup=False
            )

        task = _read_task()
