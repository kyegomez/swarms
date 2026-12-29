from pathlib import Path

from swarms import load_agents_from_markdown

folder = Path(__file__).parent

agents = load_agents_from_markdown(
    [
        str(folder / "market_researcher.md"),
        str(folder / "financial_analyst.md"),
        str(folder / "risk_analyst.md"),
    ]
)

# Example 3: Use agents in a workflow
from swarms.structs.sequential_workflow import SequentialWorkflow

workflow = SequentialWorkflow(agents=agents, max_loops=1)

task = """
Analyze the AI healthcare market for a $50M investment opportunity.
Focus on market size, competition, financials, and risks.
"""

result = workflow.run(task)
