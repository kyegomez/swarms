"""Budget-gated multi-agent pipeline: extract, draft, then edit.

Companion example for the Controlling Token Costs guide in this folder.
Each stage checks the running token total before the next, more
expensive stage starts. If the budget is crossed after drafting, the
cheap draft is returned instead of paying for the editor model.

Requires a provider API key, for example OPENAI_API_KEY.
"""

from swarms import Agent

BUDGET_TOKENS = 20_000


class BudgetExceeded(Exception):
    """Raised when a pipeline crosses its token budget."""


def spent(agents) -> int:
    """Total tokens billed across the given agents so far.

    Args:
        agents: The agents whose lifetime usage totals are summed.

    Returns:
        The sum of total_tokens across the agents.
    """
    return sum(a.usage["total_tokens"] for a in agents)


def run_with_budget(task: str) -> str:
    """Run extract, draft and edit stages under a token budget.

    Args:
        task: The briefing task for the pipeline.

    Returns:
        The edited brief, or the unedited draft if the budget was
        crossed before the editor stage.
    """
    extractor = Agent(
        agent_name="Extractor",
        system_prompt="Extract the key facts as a short bullet list.",
        model_name="gpt-5.4-mini",
        max_loops=1,
        max_tokens=600,
    )
    drafter = Agent(
        agent_name="Drafter",
        system_prompt="Draft the brief from the facts you are given.",
        model_name="gpt-5.4-mini",
        max_loops=1,
        max_tokens=800,
    )
    editor = Agent(
        agent_name="Editor",
        system_prompt="Rewrite the draft for accuracy and clarity.",
        model_name="gpt-5.4",
        max_loops=1,
        max_tokens=800,
    )
    stages = [extractor, drafter, editor]

    facts = extractor.run(task)
    if spent(stages) > BUDGET_TOKENS:
        raise BudgetExceeded(
            f"Budget crossed after extraction: {spent(stages)}"
        )

    draft = drafter.run(f"Facts:\n{facts}")
    if spent(stages) > BUDGET_TOKENS:
        return draft

    result = editor.run(f"Draft:\n{draft}")
    print(f"Total tokens billed: {spent(stages)}")
    return result


if __name__ == "__main__":
    print(
        run_with_budget(
            "Brief our team on the attached market report."
        )
    )
