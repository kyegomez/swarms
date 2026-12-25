from dotenv import load_dotenv
from swarms_tools import exa_search

from swarms import Agent, PredictionMarket

load_dotenv()

# Exa search on every agent; three loops allow search then answer.
personas = [
    (
        "Fundamentalist",
        "You are a fundamental value investor. Use exa_search to check "
        "recent earnings, free cash flow and market cap news before "
        "answering, and re-check a solution before you trade.",
    ),
    (
        "Macro-Strategist",
        "You are a macro strategist. Use exa_search to check recent "
        "rates, capex cycles and index news before answering, and "
        "re-check a solution before you trade.",
    ),
    (
        "AI-Supply-Chain",
        "You are an AI supply-chain analyst. Use exa_search to check "
        "recent chip orders, cloud spending and supplier news before "
        "answering, and re-check a solution before you trade.",
    ),
    (
        "Earnings-Watcher",
        "You are an earnings watcher. Use exa_search to check the "
        "latest reported quarters and guidance before answering, and "
        "re-check a solution before you trade.",
    ),
    (
        "Momentum-Trader",
        "You are a momentum trader. Use exa_search to check recent "
        "price action and analyst upgrades before answering, and "
        "re-check a solution before you trade.",
    ),
    (
        "Skeptic",
        "You are a skeptical short seller. Use exa_search to check "
        "recent criticism, valuation stretch and risks before "
        "answering, and re-check a solution before you trade.",
    ),
]

agents = [
    Agent(
        agent_name=f"Trader-{i}",
        agent_description=persona,
        system_prompt=prompt,
        model_name="gpt-5.4",
        max_loops=3,
        persistent_memory=False,
        tools=[exa_search],
    )
    for i, (persona, prompt) in enumerate(personas, start=1)
]

market = PredictionMarket(
    agents=agents,
    attempts_per_agent=2,
    min_attempts=2,
    chips_per_agent=10,
    liquidity=10,
    trading_rounds=2,
    use_structured_outputs=True,
    output_type="final",
    seed=0,
)

print(
    market.run(
        "Which of Apple, Microsoft or Nvidia will have the highest "
        "market capitalization on 31 December 2026? Answer with "
        "exactly one company name: Apple, Microsoft or Nvidia.",
        possible_answers=["Apple", "Microsoft", "Nvidia"],
    )
)

result = market.result
print(f"Opened a market: {result.market_opened}")
print(f"Attempts per answer: {result.attempt_counts}")
print(f"Opening prices: {result.opening_prices}")
print(f"Closing prices: {result.closing_prices}")
print(f"Trades taken: {len(result.trades)}")
print(f"Last beliefs per trader: {result.beliefs}")
