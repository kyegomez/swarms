import json

import pytest
from litellm import ModelResponse

from swarms.agents import auto_chat_agent as chat
from swarms.utils import litellm_wrapper

PLAN = {
    "task_description": "answer",
    "steps": [{"step_id": "s1", "description": "answer"}],
}


@pytest.fixture
def requests(monkeypatch, tmp_path):
    """Script a model that plans, does one step and sums up, for every question."""
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    sent = []

    def completion(**params):
        name, arguments = [
            ("create_plan", PLAN),
            (
                "subtask_done",
                {"task_id": "s1", "summary": "ok", "success": True},
            ),
            (
                "complete_task",
                {
                    "task_id": "m",
                    "summary": f"answer {len(sent) // 3 + 1}",
                    "success": True,
                },
            ),
        ][len(sent) % 3]
        sent.append(json.loads(json.dumps(params["messages"])))
        return ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{len(sent)}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(
                                        arguments
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        )

    monkeypatch.setattr(litellm_wrapper, "completion", completion)
    return sent


def test_chat_sends_the_earlier_questions_and_answers(
    requests, monkeypatch
):
    typed = iter(["What is my project code?", "Thanks", "exit"])
    monkeypatch.setattr(
        chat.formatter.console, "input", lambda *args: next(typed)
    )

    chat.auto_chat_agent(
        model_name="gpt-5.4", task="My project code is ORCHID-7."
    )

    assert len(requests) == 9
    for request in requests[3:]:
        assert str(request).count("ORCHID-7") == 1
    turns = [
        (message["role"], message["content"])
        for message in requests[6]
        if message["role"] != "system"
    ]
    assert [role for role, _ in turns[:5]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert turns[0][1] == "My project code is ORCHID-7."
    assert "answer 1" in turns[1][1]
    assert turns[2][1] == "What is my project code?"
    assert "answer 2" in turns[3][1]
    assert turns[4][1] == "Thanks"


def test_a_long_chat_leaves_out_its_oldest_turns(
    requests, monkeypatch
):
    typed = iter(["second " + "word " * 40_000, "third", "exit"])
    monkeypatch.setattr(
        chat.formatter.console, "input", lambda *args: next(typed)
    )

    chat.auto_chat_agent(
        model_name="gpt-5.4", task="first " + "word " * 40_000
    )

    assert "first word" in str(requests[3])
    assert "first word" not in str(requests[6])
    assert "second word" in str(requests[6])
