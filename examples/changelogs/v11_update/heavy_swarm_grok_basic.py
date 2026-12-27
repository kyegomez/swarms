from swarms import HeavySwarm

swarm = HeavySwarm(
    question_agent_model_name="xai/grok-4-0709",
    worker_model_name="xai/grok-4-0709",
    variant="medium",
    verbose=True,
)
result = swarm.run(
    "What are the key mechanisms by which GLP-1 agonists reduce cardiovascular risk?"
)
print(result)
