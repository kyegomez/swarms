import json
from typing import Dict, List, Optional, Tuple

import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from pydantic import BaseModel, Field

from swarms import Agent
from swarms.utils import llm_backend
from swarms.utils.claude_output_format import use_native_output_format
from swarms.utils.litellm_wrapper import LiteLLM


class Line(BaseModel):
    sku: str
    quantity: int = Field(gt=0, description="How many.")


class Order(BaseModel):
    lines: List[Line]
    note: Optional[str] = None


REPLY = {"lines": [{"sku": "A1", "quantity": 2}], "note": None}


def test_output_schema_works_on_a_model_that_rejects_a_forced_tool(
    monkeypatch, tmp_path
):
    """litellm forces a tool for response_format, which gets a 400 there."""
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(llm_backend, "BACKEND", "litellm")
    monkeypatch.setattr(llm_backend, "_module", None)
    bodies = []

    def post(self, url, data=None, **kwargs):
        body = kwargs.get("json") or json.loads(data)
        bodies.append(body)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "stop_reason": "end_turn",
                "content": [
                    {"type": "text", "text": json.dumps(REPLY)}
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(HTTPHandler, "post", post)
    agent = Agent(
        agent_name="Clerk",
        model_name="anthropic/claude-opus-5-6",
        max_loops=1,
        print_on=False,
        output_schema=Order,
    )

    assert agent.run("Read this order: two A1") == Order(**REPLY)

    [body] = bodies
    assert "tools" not in body and "tool_choice" not in body
    assert body["output_config"]["format"]["type"] == "json_schema"
    schema = body["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["lines"]
    assert schema["$defs"]["Line"] == {
        "title": "Line",
        "type": "object",
        "properties": {
            "sku": {"title": "Sku", "type": "string"},
            "quantity": {
                "title": "Quantity",
                "type": "integer",
                "description": "How many. {exclusiveMinimum: 0}",
            },
        },
        "required": ["sku", "quantity"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "model, native",
    [
        ("claude-opus-5-6", True),
        ("anthropic/claude-sonnet-5-5-20260901", True),
        ("vertex_ai/claude-fable-5-2@20261101", True),
        ("claude-opus-5", False),
        ("claude-opus-4-8", False),
        ("claude-sonnet-4-20250514", False),
        ("claude-haiku-5-5", False),
        ("bedrock/us.anthropic.claude-opus-5-6-v1:0", False),
        ("openrouter/anthropic/claude-opus-5.6", False),
        ("gpt-6.2-sol", False),
    ],
)
def test_only_models_that_reject_a_forced_tool_change(
    monkeypatch, model, native
):
    monkeypatch.setattr(llm_backend, "BACKEND", "litellm")
    params = LiteLLM(
        model_name=model, response_format=Order
    )._build_completion_params("task")

    assert ("output_config" in params) is native
    assert ("response_format" in params) is not native


def _sent_schema(model):
    params = {"model": "claude-opus-5-6", "response_format": model}
    use_native_output_format(params)
    return params["output_config"]["format"]["schema"]


def test_a_keyword_claude_rejects_moves_to_the_description():
    class Invoice(BaseModel):
        model_config = {"json_schema_extra": {"x-owner": "billing"}}

        code: str = Field(pattern="^[A-Z]+$")
        size: Tuple[int, int]

    schema = _sent_schema(Invoice)

    assert schema["description"] == "{x-owner: billing}"
    assert schema["properties"]["code"]["pattern"] == "^[A-Z]+$"
    assert set(schema["properties"]["size"]) == {
        "title",
        "type",
        "description",
    }


def test_a_dict_field_raises_instead_of_coming_back_empty():
    class Scores(BaseModel):
        by_name: Dict[str, float]

    with pytest.raises(ValueError, match="without fixed fields"):
        _sent_schema(Scores)


def test_a_schema_dict_keeps_its_field_names_and_the_effort():
    schema = {
        "type": "object",
        "properties": {
            "minimum": {"type": "number", "maximum": 10},
            "price": {"type": "string", "pattern": "^(?!0)[0-9]+$"},
            "tags": {
                "type": "array",
                "items": {"oneOf": [{"type": "string"}]},
                "minItems": 2,
            },
        },
    }
    params = {
        "model": "claude-opus-5-6",
        "output_config": {"effort": "high"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": schema},
        },
    }

    use_native_output_format(params)

    assert params["output_config"]["effort"] == "high"
    sent = params["output_config"]["format"]["schema"]
    assert sent["properties"] == {
        "minimum": {
            "type": "number",
            "description": "{maximum: 10}",
        },
        "price": {
            "type": "string",
            "description": "{pattern: ^(?!0)[0-9]+$}",
        },
        "tags": {
            "type": "array",
            "items": {"anyOf": [{"type": "string"}]},
            "description": "{minItems: 2}",
        },
    }


@pytest.mark.parametrize(
    "schema, expected",
    [
        (
            {
                "type": "object",
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                    }
                ],
            },
            {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                        "additionalProperties": False,
                    }
                ],
            },
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "anyOf": [{"type": "object", "required": ["a"]}],
            },
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": False,
                "description": "{anyOf: [{'type': 'object', 'required': ['a']}]}",
            },
        ),
        (
            {
                "type": "array",
                "items": {"properties": {"a": {"type": "string"}}},
                "oneOf": [{"minItems": 1}],
            },
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": False,
                },
                "description": "{oneOf: [{'minItems': 1}]}",
            },
        ),
        (
            {
                "type": "string",
                "anyOf": [{"format": "date"}, {"format": "time"}],
            },
            {
                "anyOf": [
                    {"type": "string", "format": "date"},
                    {"type": "string", "format": "time"},
                ],
            },
        ),
    ],
)
def test_hand_written_schemas_fit_the_documented_rules(
    schema, expected
):
    sent = _sent_schema(
        {"type": "json_schema", "json_schema": {"schema": schema}}
    )

    assert sent == expected
