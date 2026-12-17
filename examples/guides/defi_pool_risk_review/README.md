Most agent demos about DeFi fail in the same quiet way: the model invents the numbers. It estimates liquidity, guesses price impact, and produces a confident verdict that no one can reproduce. This guide builds the opposite pattern. A deterministic Python function measures the pool first. Agents then interpret those measurements in a fixed order, and a final reviewer checks that every claim in the verdict traces back to a measured value.

You will build a three-agent `SequentialWorkflow`:

1. A **measurement agent** that reports pool depth, spot price, and price impact for a given trade size.
2. A **risk agent** that classifies the pool using explicit thresholds.
3. A **reviewer agent** that rejects any conclusion the measurements do not support.

## Why measure before you prompt

A constant-product pool (`x * y = k`) has exact arithmetic. For reserves `x` and `y`, the spot price of token X in units of Y is `y / x`. Selling `dx` of X returns:

```text
amount_out = y * dx / (x + dx)
```

Price impact is the gap between that execution price and the spot price. These values are cheap to compute and impossible for a language model to guess reliably, so compute them in code and pass the results to the agents as facts. The agents add judgement; they never add numbers.

## Step 1: Write the measurement function

```python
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
```

Two details matter here. First, the function raises on non-positive reserves instead of returning a plausible-looking zero, because a silent zero becomes a false verdict downstream. Second, it returns the trade size as a share of the reserve. That single ratio explains most price impact: a trade worth 10% of the reserve moves the price far more than the same trade in a deep pool.

## Step 2: Define the three agents

Each agent gets a narrow job and an explicit rule: use only the measurements provided.

```python
from swarms import Agent, SequentialWorkflow

measurer = Agent(
    agent_name="Pool-Measurer",
    system_prompt=(
        "You report measured pool facts. Restate the reserves, spot price, "
        "execution price, and price impact exactly as given. Do not estimate, "
        "round differently, or add figures that were not provided."
    ),
    model_name="gpt-5.4",
    max_loops=1,
)

risk_analyst = Agent(
    agent_name="Pool-Risk-Analyst",
    system_prompt=(
        "You classify pool risk from measured facts only. Apply these "
        "thresholds: price impact under 0.5% is low, 0.5% to 2% is "
        "moderate, above 2% is high for this trade size. State which "
        "threshold fired and quote the measured value that fired it."
    ),
    model_name="gpt-5.4",
    max_loops=1,
)

reviewer = Agent(
    agent_name="Verdict-Reviewer",
    system_prompt=(
        "You audit the risk verdict against the measured facts. List every "
        "claim, mark it supported or unsupported, and rewrite the final "
        "verdict using supported claims only. Never promise profit, never "
        "recommend a trade, and state what was not measured."
    ),
    model_name="gpt-5.4",
    max_loops=1,
)
```

Setting `max_loops=1` keeps each stage to a single pass. This workflow is a pipeline, not a debate, so extra loops only add cost and drift.

## Step 3: Run the workflow on measured facts

```python
import json

facts = measure_pool(reserve_x=1_000_000, reserve_y=2_000_000, trade_x=10_000)

workflow = SequentialWorkflow(
    agents=[measurer, risk_analyst, reviewer],
    output_type="final",
)

verdict = workflow.run(
    "Review this constant-product pool using only these measured facts:\n"
    + json.dumps(facts, indent=2)
)
print(verdict)
```

For these reserves the spot price is 2.0 Y per X. Selling 10,000 X — 1% of the X reserve — returns about 19,801.98 Y, an execution price near 1.9802 and price impact of about 0.99%. Under the thresholds above, the risk analyst should classify this trade size as moderate impact, and the reviewer should confirm that classification quotes the 0.99% figure.

Run the same workflow with `trade_x=100_000` and the picture changes: the trade is 10% of the reserve, price impact rises to about 9.09%, and the verdict should flip to high. Nothing about the pool changed. Only the size changed. That is the lesson the workflow is designed to surface: pool risk is a function of trade size relative to depth, not a label you attach to a pool once.

## Step 4: Read the verdict critically

A good final verdict from this pipeline has four properties:

- **Every number appears in the facts.** If the verdict mentions a fee, a volume figure, or a dollar value that you did not measure, the reviewer stage failed and you should tighten its prompt.
- **The threshold is named.** "Moderate" alone is an opinion. "Moderate because measured impact is 0.99%, inside the 0.5% to 2% band" is an auditable claim.
- **The unmeasured is stated.** This guide measures depth and impact only. It says nothing about token contract risk, admin keys, oracle dependence, or whether the reserves you passed in are current.
- **No trade recommendation.** A risk review describes conditions. Deciding to trade is a separate step with separate evidence.

## Where to take this next

- **Feed live reserves.** Replace the hard-coded reserves with a read from the pool contract, and record the block number alongside the facts so the verdict can be reproduced later.
- **Add a fee term.** Real pools charge a swap fee, which reduces `amount_out`. Add the fee to `measure_pool` rather than asking an agent to remember it.
- **Compare two pools.** Measure the same trade in two pools and let the risk analyst compare impact per pool. The deeper pool wins on impact; whether it wins overall depends on fees and trust assumptions you state explicitly.
- **Slice large trades.** For a trade that is large relative to depth, measure it in tranches. Impact per tranche falls as you slice, while fixed costs per transaction rise. The measured optimum is where the marginal tranche stops helping.

The pattern generalises beyond DeFi: measure deterministically, interpret with agents, and audit the interpretation against the measurements. Swarms gives you the pipeline; the discipline of separating facts from judgement is what makes the output worth trusting.
