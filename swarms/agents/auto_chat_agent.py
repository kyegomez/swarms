from typing import Any, Optional

from swarms.structs.agent import Agent
from swarms.structs.context_utils import agent_answer
from swarms.utils.formatter import formatter
from swarms.utils.litellm_tokenizer import count_tokens

EXIT_COMMANDS = {"exit", "quit", "bye", "q"}


def _reply(agent: Agent, output: Any) -> str:
    """Join everything the last run told the user.

    Args:
        agent: The agent that ran.
        output: What the run returned, used when no answer was recorded.

    Returns:
        str: The messages sent during the run, then its final answer.
    """
    told = [
        message["content"]
        for message in agent.short_memory.conversation_history
        if message["role"] == "User Communication"
    ]
    return "\n\n".join(
        [*told, agent_answer(agent, fallback=str(output))]
    )


def auto_chat_agent(
    name: str = "Swarms Agent",
    description: str = "A Swarms agent that can chat with the user.",
    system_prompt: Optional[str] = None,
    model_name: str = "claude-opus-5-6",
    task: Optional[str] = None,
) -> Agent:
    """
    Create an auto chat agent.

    Runs the autonomous loop on each task, then prompts for the next task
    when done. Continues until the user types an exit command. Each task is
    sent with the earlier questions and answers of the session, because the
    loop starts every run without them. The oldest are left out once they
    take more than half of the model's context window, or 64,000 tokens if
    that is less, but the last question and answer are always sent.
    """
    agent = Agent(
        agent_name=name,
        agent_description=description,
        system_prompt=system_prompt,
        model_name=model_name,
        dynamic_context_window=True,
        max_loops="auto",
    )

    current_task = task
    history = []
    window = min(
        agent.context_length, agent._default_context_length()
    )

    while True:
        if not current_task:
            formatter.console.print()
            current_task = formatter.console.input(
                "[bold cyan]You[/bold cyan] [bold green]❯[/bold green] "
            ).strip()

        if not current_task or current_task.lower() in EXIT_COMMANDS:
            formatter.console.print(
                "[yellow]Exiting chat session.[/yellow]"
            )
            break

        agent.reset()
        output = agent.run(task=current_task, messages=history)
        history += [
            {"role": "user", "content": current_task},
            {
                "role": "assistant",
                "content": _reply(agent, output),
            },
        ]
        while (
            len(history) > 2
            and count_tokens(str(history), model_name) > window // 2
        ):
            del history[:2]
        current_task = None  # reset so next iteration prompts again

    return agent
