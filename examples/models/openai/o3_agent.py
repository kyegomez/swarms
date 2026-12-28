from swarms import Agent

# Initialize the LiteLLM wrapper with reasoning support
agent = Agent(
    model_name="gpt-6.3-astra",  # OpenAI reasoning model
    reasoning_effort="low",  # Keep reasoning effort low
    max_tokens=2000,
    streaming_on=True,
)


out = agent.run(
    task="Solve this step-by-step: A farmer has 17 sheep and all but 9 die. How many sheep does he have left?",
)
