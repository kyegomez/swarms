# Sequential Workflow Examples

This directory contains examples demonstrating sequential workflow patterns for multi-agent systems.

## Examples

- [sequential_workflow_autosave_example.py](sequential_workflow_autosave_example.py) - **Autosave feature example** - Shows how to automatically save conversation history
- [concurrent_workflow.py](concurrent_workflow.py) - Concurrent workflow patterns
- [sequential_wofkflow.py](sequential_wofkflow.py) - Sequential workflow (typo in filename)
- [sequential_workflow_example.py](sequential_workflow_example.py) - Complete sequential workflow example
- [sequential_workflow.py](sequential_workflow.py) - Core sequential workflow implementation
- [sonnet_4_5_sequential.py](sonnet_4_5_sequential.py) - Sequential workflow with Sonnet 4.5

## Overview

Sequential workflows execute agents in a specific order, where each agent's output becomes the next agent's input. This pattern is useful for pipelines, multi-stage processing, and workflows with clear dependencies between steps.

## Test the handoffs without a model key

You can check what each step receives before you run
[the research, analysis and writing example](research_analyse_write.py)
with a provider. Suppose the analyst reports 30% for sample A and then
repeats that number for sample B. The writer could still return a perfectly
plausible completion message. If your test only checks that message, both
runs pass.

Use a small recording agent at each step. You keep the real
`SequentialWorkflow` in charge of ordering the steps, preparing their inputs
and returning the final answer. Each recording agent saves the input to its
`run` method and supplies a fixed reply. You can then check the entire
sequence of calls against a short list you write by hand.

### Predict the inputs

For this single pass, read `task` and `messages` together. The newest turn
arrives as `task`. The earlier turns travel in `messages`. A step receiving
another agent's answer sees the sender's name in the text. For sample A,
expect the following inputs.

| Step | Current task | Earlier user turns, in order |
| --- | --- | --- |
| Researcher | Summarize sample A | None |
| Analyst | Researcher: 12 of 40 | Summarize sample A |
| Writer | Analyst: 30% | Summarize sample A, Researcher: 12 of 40 |

The writer can check a percentage against the original counts. A custom
writer that looks only at `task` would miss those counts. Passing `task`
again as a new message would give the writer the analyst's answer
twice.

### Run two samples through the same workflow

Use a fresh virtual environment with Python 3.12. Install the version used
here with `python -m pip install swarms==18.0.1`. Save this example as
`check_handoffs.py` in a clean directory. The probes use synthetic data and
make no model calls. Keep drift detection off so the workflow does not
create a separate model-backed judge.

```python
from dataclasses import dataclass
from typing import Any

from swarms import SequentialWorkflow

Turn = tuple[str, str, tuple[str, ...]]
calls: list[Turn] = []


@dataclass
class Probe:
    """Record one handoff and return a scripted reply.

    Args:
        agent_name: Unique workflow step name.
        reply: Text for the next step.
    """

    agent_name: str
    reply: str

    def run(
        self,
        task: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> str:
        """Capture the input at call time.

        Args:
            task: Latest turn.
            messages: Earlier turns and workflow instructions.
            **kwargs: Other workflow inputs, such as img.

        Returns:
            The configured reply.
        """
        prior = tuple(
            m["content"] for m in messages if m["role"] == "user"
        )
        calls.append((self.agent_name, task, prior))

        return self.reply


researcher = Probe("Researcher", "12 of 40")
analyst = Probe("Analyst", "30%")
writer = Probe("Writer", "Draft ready")
workflow = SequentialWorkflow(
    agents=[researcher, analyst, writer],
    max_loops=1,
    output_type="final",
    team_awareness=False,
    drift_detection=False,
    autosave=False,
)

for case, count, rate in [("A", 12, 30), ("B", 8, 20)]:
    calls.clear()
    prompt = f"Summarize sample {case}"
    researcher.reply = f"{count} of 40"
    analyst.reply = f"{rate}%"

    result = workflow.run(prompt)
    assert result == "Draft ready", result

    facts = f"Researcher: {count} of 40"
    expected: list[Turn] = [
        ("Researcher", prompt, ()),
        ("Analyst", facts, (prompt,)),
        ("Writer", f"Analyst: {rate}%", (prompt, facts)),
    ]
    assert calls == expected, (case, calls)
    print(f"{case}: all three handoffs passed")
```

Run `python check_handoffs.py` with assertions enabled. Alongside any
framework logs you should see both lines.

```text
A: all three handoffs passed
B: all three handoffs passed
```

Each call records a snapshot of the earlier user turns. Keeping only their
text makes the check independent of system instructions and extra message
fields. For example, Swarms 18.0.1 marks the original request with
`swarms_task_turn`. The same check also works with 16.0.4, which can include
a system message about neighboring agents. If your application depends on
those instructions, capture the system turns separately and assert their
contents too.

The loop clears the list of observations between samples. It deliberately
reuses the workflow. The expected history for B contains only B's prompt
and counts. Rebuilding the workflow each time would hide any carryover
between calls. The probes have no private conversation memory, so this
check covers the workflow's shared history only.

### Make the test fail once

Change the assignment inside the loop to `analyst.reply = "30%"` and run
the script again. Sample A passes. For sample B, the assertion on
`result` still passes because the writer always says `Draft ready`.
The assertion on `calls` fails. Read the writer's recorded input.

```text
('Writer', 'Analyst: 30%', ('Summarize sample B', 'Researcher: 8 of 40'))
```

The writer saw the correct counts and the wrong percentage. Restore the
assignment that uses `rate` and rerun both samples. When you adapt the
check, choose distinct values for each stage and sample so a stale value
points back to its source. Compare the first differing call before
debugging later output.

### Decide what to test next

If a step gets the wrong text, check the order of `agents` and their
unique names. If a step lacks earlier turns, check that your adapter
accepts and forwards `messages`. Once the handoffs pass, test the analyst's
arithmetic separately with known answers. This example supplies the
percentages itself, so a passing run tells you nothing about a model's
ability to calculate them.

