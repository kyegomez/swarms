"""Simple example demonstrating AutoContextManagement on Agent."""

from pathlib import Path

from swarms import Agent, AutoContextManagement


def fetch_quarterly_log(quarter: str) -> str:
    """Return a verbose quarterly log containing one key metric.

    Args:
        quarter: Fiscal quarter label such as Q1 or Q2.

    Returns:
        Simulated log text with filler lines and a metric line.
    """
    filler = "\n".join(
        f"[INFO] {quarter} telemetry heartbeat #{i}: status=ok"
        for i in range(40)
    )
    return (
        f"{filler}\n"
        f"[METRIC] {quarter} net_revenue_usd=4_820_000\n"
        f"{filler}"
    )


agent = Agent(
    agent_name="Context-Manager-Analyst",
    model_name="gpt-5.4",
    tools=[fetch_quarterly_log],
    max_loops=4,
    context_length=32000,
    reasoning_prompt_on=False,
    stopping_condition=lambda r: isinstance(r, str)
    and bool(r.strip()),
    auto_context_management=AutoContextManagement(
        context_dir=str(Path(__file__).resolve().parent),
        context_filename="context.md",
    ),
)

result = agent.run(
    "Fetch Q1 and Q2 logs, compact the filler lines out of your "
    "live context file while preserving the net_revenue_usd "
    "metrics verbatim, and report the combined total."
)
print(result)
print("\nContext file:", agent.auto_context_manager.context_file_path)
print("Context stats:", agent.auto_context_manager.get_stats())
