"""Measured DeFi pool risk review with a sequential multi-agent workflow.

A deterministic function measures a constant-product pool first. Three
agents then interpret those measurements in a fixed order, and a reviewer
checks that every claim in the verdict traces back to a measured value.

Run:
    python defi_pool_risk_review.py

The measurement step runs without any API key. The agent workflow runs
only when OPENAI_API_KEY is set in the environment.
"""

import json
import os


def measure_pool(reserve_x: float, reserve_y: float, trade_x: float) -> dict:
    """Measure a constant-product pool. All values are exact, not estimated."""
    if reserve_x <= 0 or reserve_y <= 0:
        raise ValueError("reserves must be positive")
    if trade_x <= 0:
        raise ValueError("trade size must be positive")

    spot_price = reserve_y / reserve_x
    amount_out = reserve_y * trade_x / (reserve_x + trade_x)
    execution_price = amount_out / trade_x
    price_impact_pct = (1 - execution_price / spot_price) * 100

    return {
        "reserve_x": reserve_x,
        "reserve_y": reserve_y,
        "trade_x": trade_x,
        "spot_price_y_per_x": round(spot_price, 6),
        "amount_out_y": round(amount_out, 6),
        "execution_price_y_per_x": round(execution_price, 6),
        "price_impact_pct": round(price_impact_pct, 4),
        "trade_share_of_reserve_pct": round(trade_x / reserve_x * 100, 4),
    }


def build_workflow():
    from swarms import Agent, SequentialWorkflow

    measurer = Agent(
        agent_name="Pool-Measurer",
        system_prompt=(
            "You report measured pool facts. Restate the reserves, spot "
            "price, execution price, and price impact exactly as given. "
            "Do not estimate, round differently, or add figures that "
            "were not provided."
        ),
        model_name="gpt-5.4",
        max_loops=1,
    )

    risk_analyst = Agent(
        agent_name="Pool-Risk-Analyst",
        system_prompt=(
            "You classify pool risk from measured facts only. Apply "
            "these thresholds: price impact under 0.5% is low, 0.5% "
            "to 2% is moderate, above 2% is high for this trade size. "
            "State which threshold fired and quote the measured value "
            "that fired it."
        ),
        model_name="gpt-5.4",
        max_loops=1,
    )

    reviewer = Agent(
        agent_name="Verdict-Reviewer",
        system_prompt=(
            "You audit the risk verdict against the measured facts. "
            "List every claim, mark it supported or unsupported, and "
            "rewrite the final verdict using supported claims only. "
            "Never promise profit, never recommend a trade, and state "
            "what was not measured."
        ),
        model_name="gpt-5.4",
        max_loops=1,
    )

    return SequentialWorkflow(
        agents=[measurer, risk_analyst, reviewer],
        output_type="final",
    )


def main() -> None:
    facts = measure_pool(
        reserve_x=1_000_000, reserve_y=2_000_000, trade_x=10_000
    )
    print("Measured facts:")
    print(json.dumps(facts, indent=2))

    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "\nSet OPENAI_API_KEY to run the three-agent review workflow."
        )
        return

    workflow = build_workflow()
    verdict = workflow.run(
        "Review this constant-product pool using only these "
        "measured facts:\n" + json.dumps(facts, indent=2)
    )
    print("\nVerdict:")
    print(verdict)


if __name__ == "__main__":
    main()
