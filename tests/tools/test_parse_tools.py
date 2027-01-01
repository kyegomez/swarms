import json

from swarms.tools.tool_parse_exec import parse_and_execute_json


# Mock functions for testing
def mock_function_a(param1, param2):
    return param1 + param2


def mock_function_b(param1):
    if param1 < 0:
        raise ValueError("Negative value not allowed")
    return param1 * 2


# Test cases
def test_parse_and_execute_json_success():
    functions = [mock_function_a, mock_function_b]
    json_string = '{"functions": [{"name": "mock_function_a", "parameters": {"param1": 1, "param2": 2}}, {"name": "mock_function_b", "parameters": {"param1": 3}}]}'

    result = parse_and_execute_json(functions, json_string)
    expected_result = {
        "results": {"mock_function_a": "3", "mock_function_b": "6"},
        "summary": "mock_function_a: 3\nmock_function_b: 6",
    }

    assert (
        json.loads(result) == expected_result
    ), f"Expected {expected_result}, but got {result}"


def test_parse_and_execute_json_function_not_found():
    functions = [mock_function_a]
    json_string = '{"functions": [{"name": "non_existent_function", "parameters": {}}]}'

    result = parse_and_execute_json(functions, json_string)
    expected_result = {
        "results": {
            "non_existent_function": "Error: Function not found"
        },
        "summary": "non_existent_function: Error: Function not found",
    }

    assert (
        json.loads(result) == expected_result
    ), f"Expected {expected_result}, but got {result}"


def test_parse_and_execute_json_error_handling():
    functions = [mock_function_b]
    json_string = '{"functions": [{"name": "mock_function_b", "parameters": {"param1": -1}}]}'

    result = parse_and_execute_json(
        functions, json_string, max_retries=3
    )
    expected_result = {
        "results": {
            "mock_function_b": "Error after 3 attempts: Negative value not allowed"
        },
        "summary": "mock_function_b: Error after 3 attempts: Negative value not allowed",
    }

    assert (
        json.loads(result) == expected_result
    ), f"Expected {expected_result}, but got {result}"

    invalid = json.loads(
        parse_and_execute_json(functions, "not json")
    )
    assert invalid["error"].startswith("Invalid JSON format")
    blank = json.loads(parse_and_execute_json(functions, "  "))
    assert blank["error"].startswith("Unexpected error")


def test_parse_and_execute_json_runs_a_failing_tool_once():
    runs = []

    def charge():
        runs.append("charge")
        raise ValueError("declined")

    result = json.loads(
        parse_and_execute_json(
            [charge], json.dumps({"name": "charge", "parameters": {}})
        )
    )
    assert runs == ["charge"]
    assert result["results"] == {"charge": "Error: declined"}


def test_parse_and_execute_json_keeps_every_call_to_one_tool():
    def pay(amount: int) -> str:
        return f"paid {amount}"

    calls = [
        {"name": "pay", "parameters": {"amount": 1}},
        {"name": "pay", "parameters": {"amount": 2}},
    ]
    result = json.loads(
        parse_and_execute_json([pay], json.dumps({"functions": calls}))
    )
    assert result["results"] == {"pay": "paid 1", "pay (2)": "paid 2"}
