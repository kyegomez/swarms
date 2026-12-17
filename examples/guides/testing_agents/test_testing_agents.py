"""Offline agent tests with a scripted fake LLM.

Companion to the README in this directory. Every test runs without a
provider, an API key, or network access:

    pytest examples/guides/testing_agents/test_testing_agents.py
"""

import asyncio

import pytest

from swarms import Agent, AgentLLMError, SequentialWorkflow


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


def test_writer_hands_off_to_editor():
    writer = make_agent(["draft text"], name="Writer")
    editor = make_agent(["edited text"], name="Editor")

    workflow = SequentialWorkflow(
        agents=[writer, editor],
        output_type="final",
    )

    assert workflow.run("Write about swarms") == "edited text"


def test_provider_failure_surfaces_as_agent_llm_error():
    agent = make_agent([RuntimeError("provider down")])

    with pytest.raises(AgentLLMError) as excinfo:
        agent.run("anything")

    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_async_run_uses_the_same_script():
    agent = make_agent(["async ok"])
    assert asyncio.run(agent.arun("hi")) == "async ok"
