from swarms import Agent, PlannerWorkerSwarm

workers = [
    Agent(agent_name=f"Worker-{i}", model_name="claude-sonnet-4-6")
    for i in range(4)
]

swarm = PlannerWorkerSwarm(
    name="ResearchSwarm",
    description="Multi-agent research and synthesis pipeline",
    agents=workers,
    planner_model_name="gpt-5.4",
    judge_model_name="gpt-5.4",
    max_loops=3,
)

result = swarm.run(
    "Produce a comprehensive market analysis report for EV battery technology"
)
print(result)
