# Controlling Token Costs in Multi-Agent Workflows

A single agent call is easy to price. A swarm is not: every agent you add multiplies the calls, every loop re-sends the conversation so far, and structures like `MixtureOfAgents` or `HeavySwarm` add director, judge, or synthesis calls you never wrote. The result is that token cost in a multi-agent workflow is a design decision, not a surprise you read off the invoice afterwards.

This guide shows a budget-first way to build with Swarms. You will measure what a run actually spent, put hard caps on the parameters that multiply cost, send bulk work to cheaper models, shrink the input each call carries, and gate a pipeline so it stops instead of overspending. It builds on [Token Usage](https://docs.swarms.world/agents/token-usage), which documents the counters themselves; here the focus is what to do with them.

## Where the tokens go

Before tuning anything, count the calls your structure makes. As a rule of thumb:

| Shape | Provider calls per run | Cost driver |
| --- | --- | --- |
| One `Agent`, `max_loops=1` | 1 | Prompt size |
| One `Agent`, `max_loops=N` with tools | Up to 2 per loop (the tool call, then the summary of its result) | History re-sent every loop |
| `SequentialWorkflow` with K agents | K, each seeing the previous output | Output length of early stages |
| `ConcurrentWorkflow` / `MixtureOfAgents` with K agents | K in parallel, plus an aggregator | Fan-out width |
| `RoundRobinSwarm`, K agents, `max_loops=N` | K × N | Rounds you did not need |
| `HierarchicalSwarm` | 1 director call plus one per worker it assigns | Director prompt grows with the roster |
| `max_loops="auto"` | Plan, execute, and summary calls until the agent decides it is done | No fixed ceiling |

Two multipliers hide inside those numbers. First, input is re-billed on every call: a 10,000-token system prompt on a five-agent workflow is 50,000 input tokens before any agent says a word. Second, output becomes input: whatever stage one writes, stage two pays to read. Long, hedged intermediate output is therefore taxed twice.

## Measure one run, not a lifetime

`agent.usage` and the `usage` property on every multi-agent structure are lifetime totals. They never reset, so they answer "what has this instance spent since it was created", not "what did that run cost". Snapshot before and after, and subtract:

```python
from swarms import Agent, SequentialWorkflow

workflow = SequentialWorkflow(
    agents=[
        Agent(agent_name="Researcher", model_name="gpt-5.4-mini", max_loops=1),
        Agent(agent_name="Writer", model_name="gpt-5.4-mini", max_loops=1),
    ],
)

before = workflow.usage
workflow.run("Write a short brief on solid-state batteries.")
after = workflow.usage

this_run = {key: after[key] - before[key] for key in after}
print(this_run)
```

Do the same per agent when you need to know *which* stage is expensive. In most pipelines one stage dominates — usually the one with the largest input or the strongest model — and that is the only stage worth optimizing first. Guessing wastes effort; the delta tells you.

To turn tokens into money, price the parts separately, because cached input is billed at a lower rate and is already included in `input_tokens`:

```python
# Dollars per 1M tokens. Replace with your provider's price list.
PRICES = {"input": 2.50, "cached_input": 1.25, "output": 10.00}


def cost_usd(usage: dict) -> float:
    """Dollar cost of a usage dict at the rates above."""
    uncached = usage["input_tokens"] - usage["cached_tokens"]
    return (
        uncached * PRICES["input"]
        + usage["cached_tokens"] * PRICES["cached_input"]
        + usage["output_tokens"] * PRICES["output"]
    ) / 1_000_000
```

## Cap the multipliers

Three `Agent` parameters bound what a single agent can spend. Set all three deliberately instead of accepting the defaults:

```python
from swarms import Agent

agent = Agent(
    agent_name="Budgeted-Analyst",
    system_prompt="You answer in one short paragraph.",
    model_name="gpt-5.4-mini",
    max_loops=2,          # hard ceiling on loops; avoid "auto" for priced work
    max_tokens=800,       # max output tokens per call (default is 16384)
    reasoning_effort="low",  # for reasoning models: none/minimal/low/medium/high
)
```

- **`max_loops`** is the biggest lever. Each loop re-sends the growing conversation, so loop three costs more than loop one. Prefer an explicit integer for anything you pay for repeatedly; reserve `max_loops="auto"` for open-ended tasks where you accept an unbounded bill, and pair it with a `stopping_condition` where you can.
- **`max_tokens`** caps output per call. The default, 16384, is a ceiling most answers never need. If the deliverable is a paragraph, 800 is generous, and it also caps what the next stage must read.
- **`reasoning_effort`** (and `thinking_tokens` for Claude extended thinking, default 1024) controls hidden reasoning, which is billed as output. Drop it for extraction, formatting, and classification stages; keep it for the one stage that actually reasons.

A fourth switch matters when tools are involved: `tool_call_summary` defaults to `False`, and turning it on adds a summary call after every tool result. Leave it off unless you need the summary.

## Route bulk work to cheap models

In a typical pipeline, most tokens are spent on work a small model does well: gathering, extracting, reformatting, first drafts. Reserve the expensive model for the stage where quality is decided — usually synthesis or final review.

```python
from swarms import Agent, SequentialWorkflow

workflow = SequentialWorkflow(
    agents=[
        # Bulk stages: cheap model, tight output cap.
        Agent(
            agent_name="Extractor",
            system_prompt="Extract the key facts as a short bullet list.",
            model_name="gpt-5.4-mini",
            max_loops=1,
            max_tokens=600,
        ),
        Agent(
            agent_name="Drafter",
            system_prompt="Draft the brief from the facts you are given.",
            model_name="gpt-5.4-mini",
            max_loops=1,
            max_tokens=800,
        ),
        # Decision stage: stronger model, but it reads a short draft,
        # not the raw source material.
        Agent(
            agent_name="Editor",
            system_prompt="Rewrite the draft for accuracy and clarity.",
            model_name="gpt-5.4",
            max_loops=1,
            max_tokens=800,
        ),
    ],
)

workflow.run("Brief our team on the attached market report.")
print(workflow.usage)
```

The ordering matters as much as the model choice. Because the cheap stages compress first, the expensive model reads hundreds of tokens instead of tens of thousands. The same pattern applies to fan-out structures: many cheap workers, one strong aggregator.

## Shrink the input

Input is usually the larger half of the bill, and it is the half you control most directly.

**Keep the stable prefix stable, and cache it.** Tool definitions and system prompts are re-sent on every call. With `prompt_caching=True`, Swarms marks that stable prefix for the provider's prompt cache so repeat calls re-bill it at a discount; see [Prompt Caching](https://docs.swarms.world/agents/prompt-caching). Caching is a prefix match, so keep timestamps, request IDs, and other volatile text out of the system prompt, or every call misses the cache. Verify hits through `cached_tokens` in `agent.usage` rather than assuming.

**Bound the conversation.** `context_length` (default 128000) is the token budget for the agent's history. With `context_compression=True`, Swarms summarises the history once it reaches 90% of that budget instead of re-sending all of it. Compression defaults on only for `max_loops="auto"`, so a long integer-loop run needs it turned on explicitly, ideally with a smaller `context_length` than the model's maximum:

```python
from swarms import Agent

agent = Agent(
    agent_name="Long-Running-Researcher",
    model_name="gpt-5.4-mini",
    max_loops=10,
    context_length=32000,      # compress well before the model limit
    context_compression=True,  # required for integer max_loops
)
```

Compression itself costs one summary call, so it pays off on long runs, not short ones. For short runs, the cheaper fix is a shorter system prompt and fewer tools: every tool schema is input tokens on every call, so pass only the tools the agent will actually use.

**Estimate before you run.** `agent.input_tokens` estimates the size of the next request without making a provider call. Check it before an expensive run, especially after loading a long document into the conversation:

```python
used = agent.input_tokens
print(f"Next request ≈ {used} of {agent.context_length} tokens")
```

## Gate the pipeline on a budget

Caps bound each agent; a budget bounds the run. When stages run one after another, check the running total between stages and stop — or downgrade — before the expensive stage starts. This example runs three stages manually so the gate sits exactly where the money is:

```python
from swarms import Agent

BUDGET_TOKENS = 20_000


class BudgetExceeded(Exception):
    """Raised when a pipeline crosses its token budget."""


def spent(agents) -> int:
    """Total tokens billed across the given agents so far."""
    return sum(a.usage["total_tokens"] for a in agents)


def run_with_budget(task: str) -> str:
    """Run extract → draft → edit, stopping if the budget is crossed."""
    extractor = Agent(
        agent_name="Extractor",
        system_prompt="Extract the key facts as a short bullet list.",
        model_name="gpt-5.4-mini",
        max_loops=1,
        max_tokens=600,
    )
    drafter = Agent(
        agent_name="Drafter",
        system_prompt="Draft the brief from the facts you are given.",
        model_name="gpt-5.4-mini",
        max_loops=1,
        max_tokens=800,
    )
    editor = Agent(
        agent_name="Editor",
        system_prompt="Rewrite the draft for accuracy and clarity.",
        model_name="gpt-5.4",
        max_loops=1,
        max_tokens=800,
    )
    stages = [extractor, drafter, editor]

    facts = extractor.run(task)
    if spent(stages) > BUDGET_TOKENS:
        raise BudgetExceeded(f"Budget crossed after extraction: {spent(stages)}")

    draft = drafter.run(f"Facts:\n{facts}")
    if spent(stages) > BUDGET_TOKENS:
        # Return the cheap draft instead of paying for the editor.
        return draft

    return editor.run(f"Draft:\n{draft}")


print(run_with_budget("Brief our team on the attached market report."))
```

The gate works because `usage` updates as soon as a call returns, and because fresh agent instances start at zero. If you reuse long-lived agents across runs, snapshot `usage` at the start and gate on the delta instead. For a dollar budget rather than a token budget, gate on `cost_usd(...)` summed per agent — worth doing when stages use models with very different prices, since a token budget treats a cheap token and an expensive one as equal.

## Checklist

- Count the calls your structure makes, including directors, judges, and aggregators, before you run it.
- Measure per-run and per-agent deltas; optimize the stage that dominates, not the one you suspect.
- Set `max_loops`, `max_tokens`, and `reasoning_effort` on every agent; treat `max_loops="auto"` as an unbounded bill.
- Put cheap models on bulk stages and let them compress before the strong model reads anything.
- Cache the stable prefix with `prompt_caching=True`, and confirm `cached_tokens` actually rises.
- Turn on `context_compression` with a deliberate `context_length` for long runs; trim system prompts and tool lists for short ones.
- Gate multi-stage pipelines between stages, with a cheaper fallback result when the budget is crossed.

## Related

- [Token Usage](https://docs.swarms.world/agents/token-usage) — the `usage` and `input_tokens` counters in detail
- [Prompt Caching](https://docs.swarms.world/agents/prompt-caching) — cache the stable prefix of every request
- [Agent Configuration](https://docs.swarms.world/agents/agent-configuration) — the full `Agent` parameter list

A runnable version of the budget-gate example is in [token_cost_control_example.py](token_cost_control_example.py).
