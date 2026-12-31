import re

import swarms.prompts.autonomous_agent_prompt as prompt_module
from swarms.tools.autonomous_loop_tools import (
    get_autonomous_loop_tool_names,
)


def _freeze(monkeypatch, value):
    monkeypatch.setattr(
        prompt_module,
        "get_time",
        lambda: f"Current date and time: {value}\n",
    )


def test_prompt_reflects_the_clock_at_call_time(monkeypatch):
    _freeze(monkeypatch, "FIRST")
    first = prompt_module.get_autonomous_agent_prompt()
    _freeze(monkeypatch, "SECOND")
    second = prompt_module.get_autonomous_agent_prompt()

    assert "Time: Current date and time: FIRST" in first
    assert "Time: Current date and time: SECOND" in second


def test_contextual_prompt_uses_the_same_clock(monkeypatch):
    _freeze(monkeypatch, "NOW")
    built = prompt_module.get_autonomous_agent_prompt_with_context(
        agent_name="Scout"
    )

    assert "Time: Current date and time: NOW" in built
    assert built.startswith("You are Scout, a coding agent")


def test_prompt_describes_exactly_the_tools_an_agent_has():
    names = get_autonomous_loop_tool_names()
    without_bash = [name for name in names if name != "bash"]

    for selected, expected in (
        (None, names),
        ("all", names),
        (without_bash, without_bash),
        (["read", "grep", "tool_search"], ["read", "grep"]),
        ([], []),
    ):
        prompt = prompt_module.get_autonomous_agent_prompt(
            selected_tools=selected
        )
        described = re.findall(r"^- \*\*`(\w+)`\*\*:", prompt, re.M)
        assert sorted(described) == sorted(expected)
        assert ("bash" in prompt) == ("bash" in expected)
        assert prompt.startswith(
            "You are Swarms Code, a coding agent"
        )
