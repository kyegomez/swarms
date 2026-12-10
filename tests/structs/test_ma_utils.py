from types import SimpleNamespace

import pytest

from swarms.structs.ma_utils import check_duplicate_agent_names


def test_check_duplicate_agent_names_rejects_a_shared_name():
    first = SimpleNamespace(agent_name="Writer")
    second = SimpleNamespace(agent_name="Writer")
    nested = SimpleNamespace(name="Writer")
    unnamed = SimpleNamespace()

    check_duplicate_agent_names([first, unnamed, unnamed])
    check_duplicate_agent_names([first, first], allow_repeats=True)
    check_duplicate_agent_names(["Writer", "Editor"])

    for agents, allow_repeats in [
        ([first, second], True),
        ([first, nested], True),
        ([first, first], False),
        (["Writer", "Writer"], False),
    ]:
        with pytest.raises(ValueError, match="Duplicate agent name"):
            check_duplicate_agent_names(
                agents, allow_repeats=allow_repeats
            )
