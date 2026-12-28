from swarms.agents.gkp_agent import GKPAgent

# Initialize the GKP Agent
agent = GKPAgent(
    agent_name="gkp-agent",
    model_name="gpt-5.4",  # Using OpenAI's model
    num_knowledge_items=6,  # Generate 6 knowledge items per query
)

# Example queries
queries = [
    "What are the implications of quantum entanglement on information theory?",
]

# run() takes one query and returns one answer
for i, query in enumerate(queries, start=1):
    answer = agent.run(query)
    print(f"\nQuery {i}: {query}")
    print(f"Answer: {answer}")
