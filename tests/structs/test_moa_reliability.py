import pytest

from swarms.structs.mixture_of_agents import MixtureOfAgents


def test_none_agents_raise_the_documented_value_error():
    with pytest.raises(ValueError, match="No agents provided"):
        MixtureOfAgents(agents=None)
