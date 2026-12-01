import pytest

from swarms.tools.tool_registry import ToolStorage


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def test_init_registers_tools():
    storage = ToolStorage(name="t", description="d", tools=[add])
    assert storage.get_tool("add") is add

    with pytest.raises(ValueError, match="already exists"):
        ToolStorage(name="t", description="d", tools=[add, add])
