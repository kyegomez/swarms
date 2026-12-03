from dotenv import load_dotenv

from swarms import Agent, PredictionMarket

load_dotenv()

# Different models make less correlated mistakes than one model sampled often.
models = ["gpt-5.4", "claude-sonnet-4-6", "gemini/gemini-2.5-pro"]

agents = [
    Agent(
        agent_name=f"Trader-{i}",
        agent_description="Solves hard reasoning problems and trades on answers",
        model_name=model,
        max_loops=1,
        persistent_memory=False,
    )
    for i, model in enumerate(models, start=1)
]

market = PredictionMarket(
    agents=agents,
    attempts_per_agent=3,
    use_structured_outputs=True,
    output_type="final",
    seed=0,
)

print(
    market.run(
        "In how many ways can the six corners of a regular hexagon "
        "be coloured with three colours so that neighbouring corners "
        "differ, counting rotations of each other once?"
    )
)

result = market.result
print(f"Opened a market: {result.market_opened}")
print(f"Attempts per answer: {result.attempt_counts}")
print(f"Opening prices: {result.opening_prices}")
print(f"Closing prices: {result.closing_prices}")
