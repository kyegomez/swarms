# Multi-Agent Utils

Use [run_agents_with_different_tasks](../../../swarms/structs/multi_agent_exec.py) to give each agent its own task and preserve input order. For an example of calling several specialists with a list of cases, see [batch_agent_example.py](batch_agent_example.py).

## Retry only the lookups that timed out

Five warehouse agents report stock counts. One returns zero, two time out, and another rejects an invalid item code. Three warehouses use the same SKU for this item. The other two use local codes. The batch finishes without raising an error. How do you tell which counts are safe to use and retry just the missing lookups?

`run_agents_with_different_tasks` returns one result per input pair, in input order. When an agent raises an ordinary exception, its result is the exception object. A `try` block around the batch call alone will miss these failures. Inspect the individual results before using them.

This walkthrough uses the real executor and replaces only the agents with test doubles. No model or provider key is needed. With Swarms installed, run the Python blocks in order in the same session. Each mock returns or raises the next value in its script when the executor calls `run(task)`.

### 1. Keep a stable key for each request

```python
from unittest.mock import Mock

from swarms import run_agents_with_different_tasks

scripts = {
    "north": [0],
    "east": [TimeoutError(), 4],
    "west": [ValueError("unknown item")],
    "south": [7],
    "central": [TimeoutError(), TimeoutError()],
}
sites = list(scripts)
codes = {"west": "W-42", "central": "C-042"}
pairs = []
for site in sites:
    agent = Mock(spec=["run"])
    agent.run.side_effect = scripts[site]
    sku = codes.get(site, "SKU-42")
    pairs.append((agent, f"Count {sku}"))

results = run_agents_with_different_tasks(pairs, batch_size=2)
assert results[0] == 0
assert isinstance(results[2], ValueError)
```

North, East and South receive exactly the same task. A dictionary keyed by the task would collapse those three requests into one. Instead, keep the site names next to the ordered list of pairs. The first two sites run in one batch, the next two in a second batch, and Central runs alone. If East finishes before North, East still occupies position 1 in the combined results.

Use a separate mock per site so completion order cannot change which site fails. A shared sequence of responses would assign the first response to whichever worker called it first.

### 2. Retry once and restore the original positions

```python
pending = [
    index
    for index, result in enumerate(results)
    if isinstance(result, TimeoutError)
]
assert pending == [1, 4]

if pending:
    retries = run_agents_with_different_tasks(
        [pairs[index] for index in pending], batch_size=2
    )
    for index, result in zip(pending, retries, strict=True):
        results[index] = result
```

The retry list has its own positions. Its first value belongs to East at index 1, and the second goes back to Central at index 4. Writing these two values into the start of the original list would overwrite North's valid zero and put Central's failure in East's slot.

The retry policy here applies to read-only lookups. West needs a corrected item code, so sending the same request again would waste a call. Central gets one more chance. A second timeout stays visible for review.

### 3. Verify coverage as well as the total

```python
counts = {}
errors = {}
for site, result in zip(sites, results, strict=True):
    if isinstance(result, Exception):
        errors[site] = type(result).__name__
    else:
        counts[site] = result

assert counts == {"north": 0, "east": 4, "south": 7}
assert errors == {"west": "ValueError", "central": "TimeoutError"}
assert [agent.run.call_count for agent, _ in pairs] == [1, 2, 1, 1, 2]
coverage = f"{len(counts)}/{len(sites)} sites"
print(f"{sum(counts.values())} units across {coverage}")
print(errors)
```

The last two lines show the subtotal and the sites that still need attention.

```text
11 units across 3/5 sites
{'west': 'ValueError', 'central': 'TimeoutError'}
```

A missing response cannot tell you whether a warehouse is empty. Checking `if result` would discard the zero and accept an exception as a count. The call counts also catch an unnecessary second run of a successful lookup even when the reported stock stays the same.

### Applying this to real agents

Check the failure contract of the agent you plug in. An agent that catches a provider error and returns a string will produce a string here. Validate successful outputs against your expected schema before adding them. Check whether the agent already retries internally, since a single extra batch attempt can mean several more provider calls.

Before retrying a task that writes data, verify whether the first attempt completed. A timeout can occur after a remote service has recorded a change. For example, if the task creates a shipment, check the shipment reference or use the service's idempotency mechanism before sending it again.
