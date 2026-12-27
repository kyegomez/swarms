from swarms import HeavySwarm

swarm = HeavySwarm(
    question_agent_model_name="xai/grok-4.7",
    worker_model_name="xai/grok-4.7",
)
result = swarm.run(
    "Analyze the thermodynamic feasibility of fusion at room temperature"
)
print(result)
