# Test your agents without calling a model

Your agent logic deserves tests that run in milliseconds, not tests that wait on a provider and change their answer every run. You get that by passing your own object as `llm` when you build an `Agent`. Swarms calls `run` on that object instead of building a LiteLLM client, so a small fake with scripted replies exercises the real agent loop, the real conversation history, and the real workflow plumbing. Nothing leaves your machine, and no API key is read.

This page shows the pattern the framework's own test suite uses, then extends it to multi-agent workflows, failure cases, and async code.

## The fake LLM contract

A caller-supplied `llm` needs one method for synchronous runs and one for asynchronous runs:

```python
class FakeLLM:
    """Scripted stand-in for a model client.

    Each call pops the next reply. A reply that is an exception
    instance is raised instead of returned.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def run(self, task=None, *args, **kwargs):
        self.calls.append({"task": task, "messages": kwargs.get("messages")})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def arun(self, task=None, *args, **kwargs):
        return self.run(task, *args, **kwargs)
```

Three details matter here:

- **Accept `*args` and `**kwargs`.** Swarms passes more than the task. In the default configuration the conversation arrives as a `messages` keyword argument, a list of `{"role": ..., "content": ...}` dictionaries, and `task` itself is `None`. A fake with a rigid signature breaks the moment the framework passes something new.
- **Return a string.** That string is the model's reply. The agent records it in its conversation and returns it from `agent.run(...)` when `max_loops=1`.
- **Record what you received.** Most assertions worth writing are about what your code sent, not about what a model would have said. `self.calls` gives you that.

> **Note:** Keep the fake dumb. It scripts replies; it does not simulate reasoning, tool selection, or streaming. If a test needs those behaviours, it needs a different fake, or a real model behind a marker you run on demand.

## Your first offline test

Build the agent exactly as you would in production, then swap the model:

```python
from swarms import Agent


def make_agent(replies, name="Geography"):
    return Agent(
        agent_name=name,
        llm=FakeLLM(replies),
        max_loops=1,
        print_on=False,
        verbose=False,
        persistent_memory=False,
        autosave=False,
        output_type="final",
    )


def test_agent_returns_the_scripted_reply():
    agent = make_agent(["Paris is the capital of France."])
    assert agent.run("What is the capital of France?") == (
        "Paris is the capital of France."
    )
```

`output_type="final"` makes each run return only the latest reply. The default, `"str-all-except-first"`, returns the earlier turns too, which is rarely what an assertion wants. The four flags keep the test quiet and side-effect free: no panels on stdout, no memory files, no saved state in your workspace. `max_loops=1` makes one model call per run, so one scripted reply covers one `run` call. Raise `max_loops` only when the loop itself is what you are testing, and script one reply per loop.

## Assert on the conversation, not just the reply

Because the fake records its calls, you can verify that history accumulates the way your application expects across runs:

```python
def test_history_is_sent_on_the_second_run():
    fake = FakeLLM(["first", "second"])
    agent = Agent(
        agent_name="Chat",
        llm=fake,
        max_loops=1,
        print_on=False,
        verbose=False,
        persistent_memory=False,
        autosave=False,
        output_type="final",
    )

    assert agent.run("task one") == "first"
    assert agent.run("task two") == "second"

    second_call_messages = fake.calls[1]["messages"]
    assert second_call_messages == [
        {"role": "user", "content": "task one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "task two"},
    ]
```

This is the kind of regression a live model hides: a dropped turn, a duplicated system message, or history leaking between two agents all show up as a diff in `messages`.

## Test a workflow end to end

Every architecture that takes `Agent` objects accepts agents backed by fakes, so you can test orchestration without paying for a single token. Here a writer hands off to an editor in a `SequentialWorkflow`:

```python
from swarms import SequentialWorkflow


def test_writer_hands_off_to_editor():
    writer = make_agent(["draft text"], name="Writer")
    editor = make_agent(["edited text"], name="Editor")

    workflow = SequentialWorkflow(
        agents=[writer, editor],
        output_type="final",
    )

    assert workflow.run("Write about swarms") == "edited text"
```

`output_type="final"` returns the last agent's reply, which is the easiest shape to assert on. Use `output_type="list"` when you want every turn, including the original task, as `{"role": ..., "content": ...}` entries. To check the hand-off itself, assert on the editor's fake: its first recorded `messages` show exactly what the workflow passed along.

The same approach scales to concurrent and routed architectures. Give each agent its own fake with its own script, run the structure once, and assert on the combined result and on each fake's recorded calls. Concurrency bugs, such as one agent's history bleeding into another's, become deterministic failures instead of flaky ones.

## Rehearse failures

Script an exception and the agent wraps it in `AgentLLMError`, chained from your original error, exactly as it does for a provider failure:

```python
import pytest

from swarms import AgentLLMError


def test_provider_failure_surfaces_as_agent_llm_error():
    agent = make_agent([RuntimeError("provider down")])

    with pytest.raises(AgentLLMError) as excinfo:
        agent.run("anything")

    assert isinstance(excinfo.value.__cause__, RuntimeError)
```

Use this to test your own error handling: the message you show users, the retry you schedule, the fallback path you take. Script `[RuntimeError(...), "recovered"]` across two runs to prove the agent still works after a failure, and remember that a fake raises immediately, so it does not reproduce provider-side retries or backoff. Those belong to the LiteLLM client and its `retry_attempts` setting.

## Async agents

`agent.arun(...)` calls `arun` on your fake, which is why the class above defines both methods. The script, the recorded calls, and the assertions stay identical:

```python
import asyncio


def test_async_run_uses_the_same_script():
    agent = make_agent(["async ok"])
    assert asyncio.run(agent.arun("hi")) == "async ok"
```

If you use `pytest-asyncio`, mark the test instead of calling `asyncio.run`. Either way, one fake serves both paths, so sync and async behaviour cannot drift apart in your test data.

## What a fake cannot tell you

A scripted fake proves your plumbing: history, hand-offs, output shapes, error paths. It says nothing about reply quality, prompt wording, or whether a real model picks the right tool. Keep a small set of live tests for those questions, mark them so they run on demand rather than on every commit, and let the offline suite carry the rest. When a live test fails, reproduce the shape of the failure in a fake first. You then own a fast regression test instead of a slow, flaky one.

For the full `Agent` constructor, including the `llm` parameter, see the documentation at https://docs.swarms.world.

## Run it

```bash
pip install swarms pytest
pytest examples/guides/testing_agents/test_testing_agents.py
```

The companion file `test_testing_agents.py` in this directory contains every test from this guide as a runnable pytest module. No API key is read and nothing leaves your machine.
