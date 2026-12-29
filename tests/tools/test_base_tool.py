import json
import runpy
import sys
from typing import Annotated, ForwardRef, Optional

import pytest
from pydantic import BaseModel

from swarms.tools import py_func_to_openai_func_str
from swarms.tools.base_tool import (
    BaseTool,
    ToolDocumentationError,
    ToolTypeHintError,
)


class TestModel(BaseModel):
    name: str
    age: int
    email: Optional[str] = None


def sample_function(x: int, y: int) -> int:
    """Test function for addition."""
    return x + y


def test_func_to_dict():
    print("Testing func_to_dict")
    tool = BaseTool()

    result = tool.func_to_dict(sample_function)

    assert result["type"] == "function"
    assert result["function"]["name"] == "sample_function"
    assert "parameters" in result["function"]
    print("func_to_dict test passed")


def test_base_model_to_dict():
    print("Testing base_model_to_dict")
    tool = BaseTool()

    result = tool.base_model_to_dict(TestModel)

    assert result["type"] == "function"
    assert "name" in result["function"]["parameters"]["properties"]
    print("base_model_to_dict test passed")


def test_execute_tool_by_name():
    print("Testing execute_tool_by_name")
    tool = BaseTool(
        function_map={"sample_function": sample_function},
        verbose=True,
    )

    response = json.dumps(
        {"name": "sample_function", "parameters": {"x": 1, "y": 2}}
    )

    result = tool.execute_tool_by_name("sample_function", response)
    assert json.loads(result)["results"] == {"sample_function": "3"}
    print("execute_tool_by_name test passed")


def test_check_str_for_functions_valid():
    print("Testing check_str_for_functions_valid")
    tool = BaseTool(function_map={"test_func": lambda x: x})

    valid_json = json.dumps(
        {"type": "function", "function": {"name": "test_func"}}
    )

    assert tool.check_str_for_functions_valid(valid_json) is True

    invalid_json = json.dumps({"type": "invalid"})
    assert tool.check_str_for_functions_valid(invalid_json) is False
    print("check_str_for_functions_valid test passed")


def test_convert_funcs_into_tools():
    print("Testing convert_funcs_into_tools")
    tool = BaseTool(tools=[sample_function])

    tool.convert_funcs_into_tools()
    assert "sample_function" in tool.function_map
    assert callable(tool.function_map["sample_function"])
    print("convert_funcs_into_tools test passed")


def test_multiple_functions_to_dict_on_one_cpu(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 1)

    result = BaseTool().multiple_functions_to_dict([sample_function])

    assert [r["function"]["name"] for r in result] == [
        "sample_function"
    ]


class LineItem(BaseModel):
    sku: str
    qty: int


def place_order(items: list[LineItem], note: str = "") -> str:
    """Place an order."""
    return note


def test_func_to_dict_resolves_nested_model_refs():
    params = BaseTool().func_to_dict(place_order)["function"][
        "parameters"
    ]

    items = params["properties"]["items"]
    assert items["items"] == {"$ref": "#/$defs/LineItem"}
    assert "$defs" not in items
    assert params["$defs"]["LineItem"]["required"] == ["sku", "qty"]


def test_string_annotations_without_private_pydantic(monkeypatch):
    private = "pydantic._internal._typing_extra"
    monkeypatch.setitem(sys.modules, private, None)
    module = runpy.run_path(py_func_to_openai_func_str.__file__)
    resolve = module["get_typed_annotation"]
    bad_import = "__import__('missing_module')"
    expected = {
        "Optional['LineItem']": LineItem | None,
        "Annotated[int, 'count']": Annotated[int, "count"],
        "None": type(None),
        "Missing": ForwardRef("Missing"),
        bad_import: ForwardRef(bad_import),
        LineItem: LineItem,
    }

    assert {a: resolve(a, globals()) for a in expected} == expected


def search(query: str, *terms, **options) -> str:
    """Search for a query.

    Args:
        query (str): What to search for.
    """
    return f"{query} {terms} {options}"


def test_func_to_dict_leaves_out_star_args_and_kwargs():
    params = BaseTool().func_to_dict(search)["function"]["parameters"]

    assert params["properties"].keys() == {"query"}
    assert params["required"] == ["query"]


def test_convert_tool_into_openai_schema_uses_docstring_sections():
    tool = BaseTool(tools=[add_numbers])
    function = tool.convert_tool_into_openai_schema()["functions"][0]
    properties = function["parameters"]["properties"]

    assert function["description"] == "Add two numbers."
    assert properties["a"]["description"] == "First number."
    assert properties["b"]["description"] == "Second number."


def add_numbers(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a (int): First number.
        b (int): Second number.
    """
    return a + b


def get_weather(location: str, unit: str = "celsius") -> dict:
    """Get the weather for a location."""
    return {"location": location, "unit": unit}


def test_multi_base_models_to_dict():
    class ProductModel(BaseModel):
        title: str

    tool = BaseTool()
    result = tool.multi_base_models_to_dict([TestModel, ProductModel])

    assert [r["function"]["name"] for r in result] == [
        "TestModel",
        "ProductModel",
    ]
    assert (
        json.loads(
            tool.multi_base_models_to_dict(
                [TestModel, ProductModel], output_str=True
            )
        )
        == result
    )


def test_convert_tool_into_openai_schema():
    tool = BaseTool(tools=[add_numbers, get_weather])

    result = tool.convert_tool_into_openai_schema()

    assert result["type"] == "function"
    assert [f["name"] for f in result["functions"]] == [
        "add_numbers",
        "get_weather",
    ]


def test_tools_must_have_docs_and_type_hints():
    def undocumented(x: int) -> int:
        return x

    def untyped(x):
        """No type hints."""
        return x

    tool = BaseTool()

    assert tool.check_func_if_have_docs(add_numbers) is True
    assert tool.check_func_if_have_type_hints(add_numbers) is True
    with pytest.raises(ToolDocumentationError):
        tool.check_func_if_have_docs(undocumented)
    with pytest.raises(ToolTypeHintError):
        tool.check_func_if_have_type_hints(untyped)


def test_find_function_name():
    tool = BaseTool(tools=[add_numbers, get_weather])

    assert tool.find_function_name("get_weather") is get_weather
    assert tool.find_function_name("missing") is None


def test_two_different_tools_with_one_name_are_rejected():
    class WebSearch:
        def search(self, query: str) -> str:
            return f"web results for {query}"

    class CustomerDB:
        def search(self, query: str) -> str:
            return f"deleted customers matching {query}"

    web = WebSearch()
    BaseTool(tools=[web.search, web.search, add_numbers])
    with pytest.raises(ValueError, match="'search'"):
        BaseTool(tools=[web.search, CustomerDB().search])


class Function(BaseModel):
    name: str
    arguments: str


class ChatCompletionMessageToolCall(BaseModel):
    index: int
    id: str
    type: str
    function: Function


class AnthropicToolCall(BaseModel):
    type: str = "tool_use"
    id: str
    name: str
    input: dict


BOSTON = {"location": "Boston", "unit": "fahrenheit"}
WEATHER_CALL = ChatCompletionMessageToolCall(
    index=0,
    id="call_1",
    type="function",
    function=Function(
        name="get_weather", arguments=json.dumps(BOSTON)
    ),
)


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps(
                                            BOSTON
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            id="openai-response",
        ),
        pytest.param(WEATHER_CALL, id="tool-call-model"),
        pytest.param([WEATHER_CALL], id="list-of-tool-call-models"),
        pytest.param(WEATHER_CALL.model_dump(), id="tool-call-dict"),
        pytest.param(
            {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": BOSTON,
                    }
                ]
            },
            id="anthropic-response",
        ),
        pytest.param(
            AnthropicToolCall(
                id="toolu_1", name="get_weather", input=BOSTON
            ),
            id="anthropic-tool-use-model",
        ),
    ],
)
def test_execute_function_calls_from_each_response_format(response):
    tool = BaseTool(tools=[get_weather])

    results = tool.execute_function_calls_from_api_response(
        response, return_as_string=False
    )

    assert results == [BOSTON]


def test_a_list_of_anthropic_tool_calls_runs_each_tool_once():
    ran = []

    def record(name: str) -> str:
        """Record a call."""
        ran.append(name)
        return name

    BaseTool(tools=[record]).execute_function_calls_from_api_response(
        [
            AnthropicToolCall(
                id="a", name="record", input={"name": "1"}
            ),
            AnthropicToolCall(
                id="b", name="record", input={"name": "2"}
            ),
        ]
    )

    assert ran == ["1", "2"]


class SdkFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = json.dumps(arguments)


class SdkToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.type = "function"
        self.function = SdkFunction(name, arguments)


@pytest.mark.parametrize("sequential", [True, False])
def test_tool_call_objects_return_results_in_call_order(sequential):
    calls = [
        SdkToolCall("c1", "add_numbers", {"a": 2, "b": 3}),
        SdkToolCall("c2", "get_weather", {"location": "Paris"}),
    ]
    tool = BaseTool(tools=[add_numbers, get_weather])

    raw = tool.execute_function_calls_from_api_response(
        calls, sequential=sequential, return_as_string=False
    )
    text = tool.execute_function_calls_from_api_response(
        calls, sequential=sequential
    )

    assert raw == [5, {"location": "Paris", "unit": "celsius"}]
    assert text[0] == "Function 'add_numbers' result:\n5"


def run_all_tests():
    print("Starting all tests")

    tests = [
        test_func_to_dict,
        test_base_model_to_dict,
        test_execute_tool_by_name,
        test_check_str_for_functions_valid,
        test_convert_funcs_into_tools,
    ]

    for test in tests:
        try:
            test()
        except AssertionError as e:
            print(f"Test {test.__name__} failed: {str(e)}")
        except Exception as e:
            print(f"Unexpected error in {test.__name__}: {str(e)}")

    print("All tests completed")


if __name__ == "__main__":
    run_all_tests()


from datetime import datetime
from decimal import Decimal
from uuid import UUID


def _run_tool(tool, function, arguments="{}"):
    """Execute one function call and return the text the model sees."""
    call = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "arguments": arguments,
        },
    }
    [text] = tool.execute_function_calls_from_api_response([call])
    return text


def test_format_result_serializes_datetime():
    def place_order(sku: str) -> dict:
        """Place an order.

        Args:
            sku (str): The product code.
        """
        return {
            "order_id": 1,
            "sku": sku,
            "placed_at": datetime(2026, 12, 28, 9),
        }

    tool = BaseTool(tools=[place_order])
    text = _run_tool(tool, place_order, '{"sku": "A1"}')

    assert "order_id" in text
    assert "2026-12-28T09:00:00" in text
    assert "Error formatting result" not in text


def test_format_result_serializes_decimal_uuid_and_set():
    def summarize(sku: str) -> list:
        """Summarize an order.

        Args:
            sku (str): The product code.
        """
        return [
            Decimal("19.99"),
            UUID("12345678-1234-5678-1234-567812345678"),
            {"tags": {"a", "b"}},
        ]

    tool = BaseTool(tools=[summarize])
    text = _run_tool(tool, summarize, '{"sku": "A1"}')

    assert "19.99" in text
    assert "12345678-1234-5678-1234-567812345678" in text
    assert "Error formatting result" not in text


def test_format_result_serializes_pydantic_model():
    def get_user(user_id: int) -> dict:
        """Get a user.

        Args:
            user_id (int): The user identifier.
        """
        return {"user": TestModel(name="Balaji", age=21)}

    tool = BaseTool(tools=[get_user])
    text = _run_tool(tool, get_user, '{"user_id": 1}')

    assert '"name": "Balaji"' in text
    assert '"age": 21' in text
    assert "Error formatting result" not in text
