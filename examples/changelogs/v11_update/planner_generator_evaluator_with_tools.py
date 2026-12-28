from swarms import Agent, PlannerGeneratorEvaluator


def run_python(code: str) -> str:
    """Execute Python code and return stdout."""
    ...


harness = PlannerGeneratorEvaluator(
    generator_agent=Agent(
        agent_name="Generator",
        model_name="gpt-5.4",
        tools=[run_python],
    ),
)
result = harness.run("Implement and test a red-black tree in Python")
print(result)
