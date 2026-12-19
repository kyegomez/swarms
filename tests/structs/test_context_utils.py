import asyncio
import threading
from types import SimpleNamespace

import pytest

from swarms.structs.context_utils import (
    arun_layer_on_conversation,
    arun_on_conversation,
    run_layer_on_conversation,
    run_on_conversation,
    run_turn,
    run_turns,
)
from swarms.structs.conversation import Conversation
from swarms.utils.litellm_wrapper import TASK_TURN_KEY


class FakeAgent:
    """Records each turn, answers in memory and returns a transcript."""

    def __init__(
        self, name, error=None, memory=True, wait=None, done=None
    ):
        self.agent_name = name
        self.error = error
        self.wait = wait
        self.done = done
        self.calls = []
        if memory:
            self.short_memory = SimpleNamespace(
                get_final_message_content=lambda: f"{name} answer"
            )

    def run(self, task, messages=None, **kwargs):
        if self.wait is not None:
            self.wait.wait(timeout=5)
        self.calls.append(
            {"task": task, "messages": messages, **kwargs}
        )
        if self.done is not None:
            self.done.set()
        if self.error is not None:
            raise self.error
        return f"{self.agent_name} transcript"

    async def arun(self, task, messages=None, **kwargs):
        return self.run(task, messages=messages, **kwargs)


class NestedSwarm(FakeAgent):
    """A structure whose run forwards **kwargs to its own agents."""

    def run(self, task, **kwargs):
        return super().run(task, **kwargs)


class PromptAgent(FakeAgent):
    """An agent whose run names its task prompt."""

    def run(self, prompt):
        return super().run(prompt)


class PositionalAgent(FakeAgent):
    """An agent whose run takes its task and messages by position only."""

    def run(self, task, messages=None, /):
        return super().run(task, messages)


class StarMessagesAgent(FakeAgent):
    """An agent whose run names its catch-all positional messages."""

    def run(self, task, *messages):
        return super().run(task)


class KwargsMessagesAgent(FakeAgent):
    """An agent whose run names its keyword catch-all messages."""

    def run(self, task, **messages):
        return super().run(task)


def _conversation(*turns):
    conv = Conversation()
    for role, content in turns:
        conv.add(role, content)
    return conv


def _rows(conv):
    return [
        (m["role"], m["content"]) for m in conv.conversation_history
    ]


TASK_TURN = {"role": "user", "content": "draft", TASK_TURN_KEY: True}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "memory, kwargs, task, messages, answer",
    [
        (True, {}, "E: tighten", [TASK_TURN], "W answer"),
        (
            True,
            {"task": "go"},
            "go",
            [TASK_TURN, {"role": "user", "content": "E: tighten"}],
            "W answer",
        ),
        (
            True,
            {"preamble": "rules"},
            "E: tighten",
            [{"role": "system", "content": "rules"}, TASK_TURN],
            "W answer",
        ),
        (
            False,
            {"img": "a.png"},
            "E: tighten",
            [TASK_TURN],
            "W transcript",
        ),
    ],
)
def test_turn_records_the_answer(
    is_async, memory, kwargs, task, messages, answer
):
    agent = FakeAgent("W", memory=memory)
    conv = _conversation(("User", "draft"), ("E", "tighten"))
    turn = arun_on_conversation if is_async else run_on_conversation
    result = turn(agent, conv, **kwargs)
    if is_async:
        result = asyncio.run(result)

    [call] = agent.calls
    assert (call["task"], call["messages"], result) == (
        task,
        messages,
        answer,
    )
    assert call.get("img") == kwargs.get("img")
    assert _rows(conv)[-1] == ("W", answer)


@pytest.mark.parametrize(
    "kind, history, sent",
    [
        (FakeAgent, [], []),
        (FakeAgent, None, None),
        (NestedSwarm, [], None),
        (PromptAgent, None, None),
        (PositionalAgent, [], None),
        (StarMessagesAgent, [], None),
        (KwargsMessagesAgent, [], None),
    ],
)
def test_turns_and_task_reach_a_run_as_its_signature_takes_them(
    kind, history, sent
):
    agent = kind("S")
    run_turn(agent, "draft", messages=history)
    assert agent.calls == [{"task": "draft", "messages": sent}]


@pytest.mark.parametrize("is_async", [False, True])
def test_layer_sees_one_history_and_records_in_agent_order(is_async):
    # B finishes first on the thread path; the async fakes do not block.
    b_done = threading.Event()
    first = FakeAgent("A", wait=None if is_async else b_done)
    second = FakeAgent("B", done=b_done)
    conv = _conversation(("User", "vote"))

    if is_async:
        layer = arun_layer_on_conversation([first, second], conv)
        answers = asyncio.run(layer)
    else:
        answers = run_layer_on_conversation([first, second], conv)

    assert answers == ["A answer", "B answer"]
    assert _rows(conv)[1:] == [("A", "A answer"), ("B", "B answer")]
    assert (
        first.calls[0]["messages"]
        == second.calls[0]["messages"]
        == []
    )


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("layer", [False, True])
def test_failed_turn_raises_and_records_nothing(is_async, layer):
    error = RuntimeError("boom")
    agents = [FakeAgent("A"), FakeAgent("B", error=error)]
    conv = _conversation(("User", "vote"))

    turns = {
        (False, False): run_on_conversation,
        (False, True): run_layer_on_conversation,
        (True, False): arun_on_conversation,
        (True, True): arun_layer_on_conversation,
    }
    target = agents if layer else agents[1]

    with pytest.raises(RuntimeError) as raised:
        result = turns[(is_async, layer)](target, conv)
        if is_async:
            asyncio.run(result)

    assert raised.value is error
    assert _rows(conv) == [("User", "vote")]


def test_layer_rejects_two_different_agents_that_share_a_name():
    agent = FakeAgent("A")
    with pytest.raises(ValueError, match="'A'"):
        run_layer_on_conversation(
            [agent, FakeAgent("A")], _conversation(("User", "x"))
        )

    run_layer_on_conversation(
        [agent, agent], _conversation(("User", "x"))
    )
    assert len(agent.calls) == 2


def test_run_turns_returns_answers_and_errors_in_agent_order():
    error = ValueError("no")
    agents = [FakeAgent("A", error=error), FakeAgent("B")]
    assert run_turns(agents, ["t1", "t2"]) == [error, "B answer"]
    assert [a.calls[0]["task"] for a in agents] == ["t1", "t2"]
