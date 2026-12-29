from typing import Any, Set

import pytest

from swarms import ReasoningDuo, TreeOfThoughts


def _models(owner: Any) -> Set[str]:
    """Model names set on an object and on the agents it holds."""
    return {
        part.model_name
        for part in [owner, *vars(owner).values()]
        if isinstance(getattr(part, "model_name", None), str)
    }


@pytest.mark.parametrize(
    "build, expected",
    [
        (ReasoningDuo, "claude-opus-5-6"),
        (TreeOfThoughts, "claude-fable-5-2"),
    ],
    ids=["ReasoningDuo", "TreeOfThoughts"],
)
def test_reasoning_agents_run_on_the_current_models(build, expected):
    assert _models(build()) == {expected}
