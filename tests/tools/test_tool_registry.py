import pytest

from swarms.tools.py_func_to_openai_func_str import (
    get_openai_function_schema_from_func,
)
from swarms.tools.tool_registry import ToolStorage, tool_registry


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def test_init_registers_tools():
    storage = ToolStorage(name="t", description="d", tools=[add])
    assert storage.get_tool("add") is add

    with pytest.raises(ValueError, match="already exists"):
        ToolStorage(name="t", description="d", tools=[add, add])


def test_decorated_tool_keeps_its_schema():
    storage = ToolStorage(name="t", description="d")
    decorated = tool_registry(storage)(add)

    assert decorated(2, 3) == 5
    assert get_openai_function_schema_from_func(
        decorated
    ) == get_openai_function_schema_from_func(add)
