from swarms import HeavySwarm

# 16-agent mode for maximum research depth
swarm = HeavySwarm(
    question_agent_model_name="xai/grok-4-0709",
    worker_model_name="xai/grok-4-0709",
    variant="heavy",
)
result = swarm.run(
    "Synthesize the current state of quantum error correction and near-term scalability prospects"
)
print(result)
