import asyncio
import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from dotenv import load_dotenv
from litellm import ModelResponse
from pydantic import BaseModel

import swarms.utils.litellm_wrapper as litellm_wrapper
from swarms.structs.file_channel import FileChannel
from swarms import Agent, Conversation
from swarms.agents.tool_manager import ToolManager
from swarms.agents.autonomous_loop import AutonomousAgentLoop
from swarms.structs.agent import DEFAULT_AGENT_DESCRIPTION
from swarms.structs.transforms import (
    MessageTransforms,
    TransformConfig,
)
from swarms.schemas.agent_errors import (
    AgentInitializationError,
    AgentLLMError,
    AgentOutputSchemaError,
    AgentToolExecutionError,
)
from swarms.tools.base_tool import BaseTool

load_dotenv()


@pytest.fixture
def mocked_llm():
    """Stand-in for the LLM, so these tests need no provider.

    `6f4803ef` (2025-10-21) deleted this but left the fixtures requesting it,
    so the tests below errored at setup and have not run since. Echoing the
    task back keeps every assertion about plumbing, not model output.
    """

    class MockedLLM:
        def run(self, task=None, *args, **kwargs):
            return task

        async def arun(self, task=None, *args, **kwargs):
            return task

    return MockedLLM()


def _patched_agent(name, **kwargs):
    """An Agent with the model client stubbed, so __init__ makes no calls."""
    # setdefault, not a keyword: callers override max_loops (notably "auto").
    kwargs.setdefault("max_loops", 1)
    with patch("swarms.agents.tool_manager.LiteLLM"):
        return Agent(
            agent_name=name,
            print_on=False,
            verbose=False,
            persistent_memory=False,
            **kwargs,
        )


def _flow(name, llm, tmp_path, **kwargs):
    return Agent(
        agent_name=name,
        llm=llm,
        max_loops=1,
        print_on=False,
        verbose=False,
        persistent_memory=False,
        autosave=False,
        workspace_dir=str(tmp_path),
        **kwargs,
    )


@pytest.fixture
def basic_flow(mocked_llm, tmp_path):
    return _flow("basic-flow", mocked_llm, tmp_path)


@pytest.fixture
def flow_with_condition(mocked_llm, tmp_path):
    return _flow(
        "flow-with-condition",
        mocked_llm,
        tmp_path,
        stopping_condition=lambda text: "stop" in text.lower(),
    )


class TestBasicAgent:
    """Constructor, run plumbing and the save/load round trip."""

    def test_flow_initialization(self, basic_flow):
        """The constructor arguments survive __init__.

        This asserted `max_loops == 5` against a fixture passing 1, plus
        `.feedback` and `.memory`, which the Agent has long since dropped.
        """
        assert basic_flow.max_loops == 1
        assert basic_flow.stopping_condition is None
        assert basic_flow.retry_attempts == 3
        assert basic_flow.stopping_token is None
        assert not basic_flow.interactive

    @patch("time.sleep", return_value=None)
    def test_run_without_stopping_condition(
        self, mocked_sleep, basic_flow
    ):
        assert basic_flow.run("Test task") is not None

    @patch("time.sleep", return_value=None)
    def test_run_with_stopping_condition(
        self, mocked_sleep, flow_with_condition
    ):
        assert flow_with_condition.run("Stop") is not None

    def test_run_after_reset_starts_a_fresh_conversation(
        self, mocked_llm, tmp_path
    ):
        class Weather(BaseModel):
            city: str

        agent = _flow(
            "reset-flow",
            mocked_llm,
            tmp_path,
            list_base_models=[Weather],
        )
        agent.run("first task")
        agent.autonomous_subtasks = [{"step_id": "old"}]
        agent.reset()
        agent.run("second task")

        history = agent.short_memory.conversation_history
        contents = [str(row["content"]) for row in history]
        assert agent.autonomous_subtasks == []
        assert not any(row["role"] == "System" for row in history)
        assert any("Weather" in c for c in contents)
        assert not any("first task" in c for c in contents)
        assert any("second task" in c for c in contents)

    def test_no_system_prompt_seeds_no_system_row(
        self, mocked_llm, tmp_path
    ):
        agent = _flow("blank-flow", mocked_llm, tmp_path)
        agent.run("the task")

        history = agent.short_memory.conversation_history

        assert [row["role"] for row in history] == [
            agent.user_name,
            "blank-flow",
        ]
        assert str(history[0]["content"]) == "the task"

    def test_save_and_load(self, basic_flow, mocked_llm, tmp_path):
        """save() and load() round-trip the settings and the history."""
        file_path = str(tmp_path / "agent_state.json")
        basic_flow.run("remember this")
        basic_flow.max_loops = 3
        basic_flow.save(file_path)

        assert os.path.exists(file_path)

        restored = _flow(
            "basic-flow-restored",
            mocked_llm,
            tmp_path,
            system_prompt="old",
        )
        restored.load(file_path)
        saved = basic_flow.short_memory.conversation_history

        assert restored.max_loops == 3
        assert restored.agent_name == "basic-flow"
        assert restored.short_memory.conversation_history == saved

        # A state file saved before the history was written still loads.
        with open(file_path, "w") as f:
            json.dump({"max_loops": 2}, f)
        restored.load(file_path)
        assert restored.max_loops == 2
        assert restored.short_memory.conversation_history == saved

    def test_concurrent_saves_of_one_agent_both_land(
        self, basic_flow, monkeypatch, tmp_path
    ):
        file_path = str(tmp_path / "agent_state.json")
        both_written = threading.Barrier(2, timeout=5)
        real_replace = os.replace

        def replace_after_both_writes(src, dst):
            both_written.wait()
            real_replace(src, dst)

        monkeypatch.setattr(os, "replace", replace_after_both_writes)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(basic_flow.save, [file_path] * 2))

        with open(file_path) as f:
            assert json.load(f)["agent_name"] == "basic-flow"

    def test_flow_call(self, basic_flow):
        """__call__ forwards to run() rather than doing its own thing.

        Comparing two live calls does not work — the conversation grows
        between them — so the delegation is what is worth pinning.
        """
        with patch.object(
            basic_flow, "run", return_value="routed"
        ) as run:
            assert basic_flow("Test call") == "routed"

        run.assert_called_once()
        assert "Test call" in run.call_args.args or (
            run.call_args.kwargs.get("task") == "Test call"
        )

        handler = basic_flow._handle_run_error
        with (
            patch.object(
                basic_flow.llm,
                "run",
                side_effect=RuntimeError("boom"),
            ),
            patch.object(
                basic_flow, "_handle_run_error", wraps=handler
            ) as handled,
        ):
            with pytest.raises(AgentLLMError, match="boom"):
                basic_flow("Test call")
        handled.assert_called_once()


class TestAgentFeatures:
    """End-to-end agent behaviour against a live model."""

    def test_basic_agent_functionality(self):
        agent = Agent(
            agent_name="Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
        )

        assert agent.run("What is 2+2?") is not None
        assert agent.llm is not None

    @pytest.mark.parametrize(
        "output_type",
        ["str", "string", "list", "json", "dict", "yaml"],
    )
    def test_agent_output_formats(self, output_type):
        agent = Agent(
            agent_name=f"{output_type.capitalize()}-Output-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            output_type=output_type,
        )

        response = agent.run("Say hello!")
        assert response is not None

        if output_type == "yaml":
            yaml.safe_load(response)
        elif output_type == "json":
            json.loads(response)
        elif output_type == "list":
            assert isinstance(response, list)

    def test_yaml_exports_use_the_fast_emitter(
        self, monkeypatch, tmp_path
    ):
        if yaml.__with_libyaml__:
            monkeypatch.setattr(yaml.Dumper, "__init__", None)
        agent = Agent(agent_name="Exported", model_name="gpt-5.4")
        path = tmp_path / "agent.yaml"

        agent.save_to_yaml(str(path))
        saved_to = agent.model_dump_yaml().split("saved to ")[1]

        for text in (path.read_text(), Path(saved_to).read_text()):
            assert "agent_name: Exported" in text

    def test_agent_state_management(self):
        """save() writes to the caller's saved_state_path, load() restores
        scalar config, and autosave writes with no explicit call.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = os.path.join(temp_dir, "agent_state.json")

            def build(name, **kwargs):
                return Agent(
                    agent_name=name,
                    model_name="gpt-5.4",
                    max_loops=1,
                    **kwargs,
                )

            agent1 = build("State", saved_state_path=state_path)
            agent1.run("Remember this: Test message 1")
            agent1.max_loops = 7
            agent1.save()

            assert os.path.exists(state_path)

            agent2 = build("State")
            agent2.load(state_path)

            assert agent2.max_loops == 7

            autosave_path = os.path.join(temp_dir, "autosave.json")
            build(
                "Autosave",
                saved_state_path=autosave_path,
                autosave=True,
            ).run("Test autosave")
            time.sleep(2)

            assert os.path.exists(autosave_path)

    def test_agent_concurrent_execution(self):
        agent = Agent(
            agent_name="Concurrent-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
        )

        tasks = [
            {"task": "Count to 3"},
            {"task": "Say hello"},
            {"task": "Tell a short joke"},
        ]
        responses = [agent.run(**task) for task in tasks]
        assert len(responses) == len(tasks)
        assert all(r is not None for r in responses)

        concurrent = agent.run_concurrent_tasks(
            ["Task 1", "Task 2", "Task 3"]
        )
        assert len(concurrent) == 3

    def test_agent_error_handling(self):
        """A malformed tool call must not stop the next run from working."""
        agent = Agent(
            agent_name="Error-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            retry_attempts=3,
        )

        try:
            agent.parse_and_execute_tools("invalid_json")
        except Exception:
            pass

        assert agent.run("Continue after error") is not None

    def test_agent_configuration(self):
        agent = Agent(
            agent_name="Config-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            temperature=0.7,
            max_tokens=4000,
            context_length=8192,
        )

        agent.update_system_prompt("New system prompt")
        agent.update_max_loops(2)
        agent.update_loop_interval(2)

        assert agent.system_prompt == "New system prompt"
        assert agent.max_loops == 2
        assert agent.loop_interval == 2
        assert isinstance(agent.to_dict(), dict)

    def test_agent_with_stopping_condition(self):
        def custom_stopping_condition(response: str) -> bool:
            return "STOP" in response.upper()

        agent = Agent(
            agent_name="Stopping-Condition-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            stopping_condition=custom_stopping_condition,
        )

        assert (
            agent.run("Count up until you see the word STOP")
            is not None
        )

    async def test_async_operations(self):
        agent = Agent(
            agent_name="Async-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
        )

        assert await agent.arun("What is 1+1?") is not None

        tasks = ["Task 1", "Task 2", "Task 3"]
        responses = await asyncio.gather(
            *[agent.arun(task) for task in tasks]
        )
        assert len(responses) == len(tasks)

    def test_sentiment_and_evaluation(self):
        """Both hooks must run without breaking the loop."""
        agent = Agent(
            agent_name="Sentiment-Eval-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            sentiment_analyzer=lambda text: 0.7,
            sentiment_threshold=0.5,
            evaluator=lambda response: "GOOD",
        )

        assert agent.run("Generate a positive message") is not None


def _file_tool(filename: str, content: str) -> str:
    """Write content to a file."""
    return f"Written {len(content)} characters to {filename}"


def _url_tool(url: str) -> str:
    """Process a URL."""
    return f"Processing URL: {url}"


def _query_tool(table: str, limit: int) -> str:
    """Query a database table."""
    return f"Queried {table}, limit {limit}"


def _predict_tool(features: list) -> str:
    """Run an ML prediction."""
    return f"Prediction for features {features}: 0.85"


def _resize_tool(image_path: str, width: int, height: int) -> str:
    """Resize an image."""
    return f"Resized {image_path} to {width}x{height}"


def _summarize_tool(text: str) -> str:
    """Summarize text."""
    return f"Summary of {len(text)} characters"


def _math_tool(expression: str) -> str:
    """Evaluate a mathematical expression."""
    return f"Result of {expression}"


def _json_tool(data: dict) -> str:
    """Return the given data as a JSON string."""
    return json.dumps(data)


def _dict_tool(x: int) -> dict:
    """Return a dictionary describing x."""
    return {"value": x, "squared": x**2}


DOMAIN_TOOLS = [
    pytest.param(_file_tool, "write 'hi' to notes.txt", id="file"),
    pytest.param(_url_tool, "process https://example.com", id="net"),
    pytest.param(_query_tool, "query users with limit 10", id="db"),
    pytest.param(_predict_tool, "predict for [1, 2, 3]", id="ml"),
    pytest.param(_resize_tool, "resize a.png to 64x64", id="image"),
    pytest.param(_summarize_tool, "summarize 'hello'", id="text"),
    pytest.param(_math_tool, "evaluate 2 + 2 * 3", id="math"),
    pytest.param(_json_tool, "serialize {'a': 1}", id="json-out"),
    pytest.param(_dict_tool, "describe 5", id="dict-out"),
]


class TestAgentToolUsage:
    """Tool registration, schema generation and execution."""

    def test_callable_tools_register_and_unregister(self):
        """Functions, lambdas and bound methods all register, and add/remove
        in both singular and plural forms keep the list consistent."""

        def tool1(x: int) -> int:
            """Tool 1"""
            return x + 1

        def tool2(x: int) -> int:
            """Tool 2"""
            return x * 2

        agent = Agent(
            agent_name="Callable-Tools-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            tools=[tool1, tool2],
        )
        assert len(agent.tools) == 2
        assert agent.run("Use tool1 to add 1 to 5") is not None

        class MathOperations:
            def multiply(self, x: int, y: int) -> int:
                """Multiply two numbers"""
                return x * y

        agent.add_tool(lambda x: x**2)
        agent.add_tool(MathOperations().multiply)
        assert len(agent.tools) == 4

        agent.add_tools([lambda x: x // 2, lambda x: x - 1])
        assert len(agent.tools) == 6

        agent.remove_tool(tool1)
        assert len(agent.tools) == 5

        agent.remove_tools([tool2])
        assert len(agent.tools) == 4

    @staticmethod
    def _mcp_schema(name, prop):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} description",
                "parameters": {
                    "type": "object",
                    "properties": {prop: {"type": "string"}},
                },
            },
        }

    @pytest.mark.parametrize(
        "kwargs, names",
        [
            (
                {"mcp_url": "http://localhost:8000/mcp"},
                ["mcp_calculator", "mcp_weather"],
            ),
            (
                {
                    "mcp_urls": [
                        "http://localhost:8000/mcp1",
                        "http://localhost:8000/mcp2",
                    ]
                },
                ["server1_tool", "server2_tool"],
            ),
        ],
        ids=["single-url", "multiple-urls"],
    )
    def test_mcp_tools_reach_the_agent(self, kwargs, names):
        schemas = [self._mcp_schema(n, "input") for n in names]
        with patch(
            "swarms.tools.mcp_manager.MCPManager.get_tools",
            return_value=schemas,
        ) as get_tools:
            agent = Agent(
                agent_name="MCP-Test-Agent",
                model_name="gpt-5.4",
                max_loops=1,
                **kwargs,
            )
            tools = agent.tool_manager.add_mcp_tools_to_memory()

        assert len(tools) == len(names)
        assert get_tools.called
        for name in names:
            assert name in str(tools)

    def test_tool_execution_and_error_recovery(self):
        """A raising tool must not take the agent down, and retry_attempts
        must carry the run past it."""

        def valid_tool(x: int) -> int:
            """Valid tool that works correctly"""
            return x * 2

        def error_tool(x: int) -> int:
            """Tool that always raises"""
            raise ValueError("Test error")

        agent = Agent(
            agent_name="Tool-Execution-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            tools=[valid_tool, error_tool],
            retry_attempts=3,
        )

        assert (
            agent.run("Use the valid tool with input 5") is not None
        )

        try:
            agent.run("Use the error tool")
        except Exception:
            pass

    def test_tool_schema_generation_and_typed_parameters(self):
        """Mixed required and optional parameter types survive both schema
        conversion and a typed call."""

        def complex_tool(
            name: str,
            age: int,
            email: str = None,
            is_active: bool = True,
        ) -> dict:
            """Complex tool with various parameter types"""
            return {
                "name": name,
                "age": age,
                "email": email,
                "is_active": is_active,
            }

        agent = Agent(
            agent_name="Tool-Schema-Test-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            tools=[complex_tool],
        )

        assert len(agent.tools) == 1
        assert (
            agent.run("Use complex_tool with name 'John', age 30")
            is not None
        )

    @pytest.mark.parametrize("tool_choice", ["auto", "tool_a"])
    def test_tool_choice_modes(self, tool_choice):
        def tool_a(x: int) -> int:
            """Tool A"""
            return x + 1

        def tool_b(x: int) -> int:
            """Tool B"""
            return x * 2

        agent = Agent(
            agent_name=f"Tool-Choice-{tool_choice}-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            tools=[tool_a, tool_b],
            tool_choice=tool_choice,
        )

        assert agent.run("Use tool_a with input 5") is not None

    @pytest.mark.parametrize("tool, prompt", DOMAIN_TOOLS)
    def test_domain_tools_execute(self, tool, prompt):
        """One live run per tool domain the suite used to cover with seven
        near-identical tests. The domain is incidental — what is pinned is
        that an arbitrary typed callable survives registration and a run.
        """
        agent = Agent(
            agent_name=f"Domain-{tool.__name__}-Agent",
            model_name="gpt-5.4",
            max_loops=1,
            tools=[tool],
        )

        assert (
            agent.run(f"Use {tool.__name__} to {prompt}") is not None
        )


class TestLLMArgsAndHandling:
    """llm_args, credentials and the kwargs path into litellm."""

    TOOLS_LIST = [
        {
            "type": "function",
            "function": {
                "name": "test_function",
                "description": "A test function",
                "parameters": {
                    "type": "object",
                    "properties": {"test_param": {"type": "string"}},
                },
            },
        }
    ]

    LLM_ARGS = {
        "api_version": "2024-02-15-preview",
        "base_url": "https://your-resource.openai.azure.com/",
        "api_key": "your-api-key",
    }

    @pytest.mark.parametrize(
        "model_name", ["gpt-5.4", "azure/gpt-5.4"]
    )
    def test_llm_args_and_tools_survive_together(self, model_name):
        """llm_args — including the api_version an Azure deployment needs —
        and tools_list_dictionary must both be preserved."""
        agent = Agent(
            agent_name="llm-args-agent",
            model_name=model_name,
            llm_args=self.LLM_ARGS,
            tools_list_dictionary=self.TOOLS_LIST,
        )

        assert agent.llm_args == self.LLM_ARGS
        assert "api_version" in agent.llm_args
        assert agent.tools_list_dictionary == self.TOOLS_LIST
        assert agent.llm is not None

    def test_llm_handling_args_kwargs(self):
        """llm_handling accepts kwargs, dict-args, both, and loose args."""
        agent = Agent(
            agent_name="test-agent",
            model_name="gpt-5.4",
            temperature=0.7,
            max_tokens=1000,
        )

        agent.llm_handling(top_p=0.9, frequency_penalty=0.1)
        agent.llm_handling({"presence_penalty": 0.2})
        agent.llm_handling({"presence_penalty": 0.3}, top_p=0.8)
        agent.llm_handling("some_string", 123, ["list"])

    def _capture_completion_params(self, llm):
        """Run llm with completion stubbed, returning the kwargs it got."""
        captured = {}
        message = SimpleNamespace(content="ok", tool_calls=None)
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )

        def fake_completion(**kwargs):
            captured.update(kwargs)
            return response

        with patch.object(
            litellm_wrapper, "completion", side_effect=fake_completion
        ):
            llm.run("hello")

        return captured

    def test_reasoning_effort_is_absent_by_default(self):
        """It defaulted to "medium" and rode along on every request. OpenAI
        rejects reasoning_effort alongside function tools on
        /v1/chat/completions, so `Agent(model_name="gpt-5.4-mini",
        tools=[...])` raised BadRequestError out of the box.
        """
        agent = Agent(
            agent_name="reasoning-default-probe",
            model_name="gpt-5.4-mini",
            max_loops=1,
            persistent_memory=False,
            print_on=False,
        )

        assert agent.reasoning_effort is None
        params = self._capture_completion_params(agent.llm)
        assert "reasoning_effort" not in params

    def test_explicit_reasoning_effort_still_reaches_the_provider(
        self,
    ):
        """Defaulting to absent must not make the option unusable."""
        agent = Agent(
            agent_name="reasoning-explicit-probe",
            model_name="gpt-5.4-mini",
            reasoning_effort="high",
            max_loops=1,
            persistent_memory=False,
            print_on=False,
        )

        params = self._capture_completion_params(agent.llm)
        assert params.get("reasoning_effort") == "high"

    def test_llm_base_url_and_api_key_reach_the_provider_call(self):
        """A custom endpoint and key must survive Agent -> completion().

        Both values cross two layers and each dropped them independently, so
        requests silently went to the default provider instead.
        """
        base_url = "https://api.together.xyz/v1"
        api_key = "sk-test-not-a-real-key"

        agent = Agent(
            agent_name="credential-forwarding-probe",
            model_name="gpt-5.4-mini",
            llm_base_url=base_url,
            llm_api_key=api_key,
            max_loops=1,
            persistent_memory=False,
            print_on=False,
        )

        assert agent.llm.base_url == base_url
        assert agent.llm.api_key == api_key

        params = self._capture_completion_params(agent.llm)
        assert params.get("base_url") == base_url
        assert params.get("api_key") == api_key

    def test_unset_credentials_are_omitted_from_the_provider_call(
        self,
    ):
        """An unset key must be absent, not passed as None.

        litellm falls back to the provider env var only when the kwarg is
        absent; an explicit None would override that and break every caller
        not using a custom endpoint.
        """
        agent = Agent(
            agent_name="credential-default-probe",
            model_name="gpt-5.4-mini",
            max_loops=1,
            persistent_memory=False,
            print_on=False,
        )

        params = self._capture_completion_params(agent.llm)
        assert "api_key" not in params
        assert "base_url" not in params

    def test_random_models_on_builds_the_client_for_that_model(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            "swarms.structs.agent.set_random_models_for_agents",
            lambda: "gpt-5.4",
        )
        agent = Agent(
            agent_name="random-models-agent",
            model_name="gpt-5.4-mini",
            random_models_on=True,
            max_tokens=None,
        )

        assert agent.model_name == "gpt-5.4"
        assert agent.llm.model_name == "gpt-5.4"
        assert agent.max_tokens == agent._default_max_tokens()


class TestConstructorWindows:
    """context_length and max_tokens must survive __init__ rather than being
    overwritten with a flat default."""

    @staticmethod
    def _agent(**kwargs):
        return _patched_agent("window_agent", **kwargs)

    def test_context_length_explicit_value_is_honoured(self):
        """The constructor argument used to be overwritten with 16000."""
        agent = self._agent(
            model_name="gpt-5.4", context_length=200000
        )

        assert agent.context_length == 200000
        assert agent.short_memory.context_length == 200000

    def test_defaults_skip_the_model_lookup(self):
        with patch(
            "swarms.utils.llm_backend.get_model_info"
        ) as lookup:
            agent = self._agent(model_name="default-window-probe")

        assert (agent.context_length, agent.max_tokens) == (
            128000,
            16384,
        )
        assert lookup.call_count == 0

    def test_context_length_none_uses_the_model_input_window(self):
        # The relation, not the literal, so a litellm model-table refresh
        # does not break this.
        agent = self._agent(model_name="gpt-4o", context_length=None)

        assert agent.context_length > 16000

    def test_max_tokens_explicit_value_is_honoured(self):
        """A caller capping output was overwritten with the model's limit."""
        agent = self._agent(model_name="gpt-5.4-mini", max_tokens=500)

        assert agent.max_tokens == 500

    def test_max_tokens_none_uses_the_model_output_window(self):
        agent = self._agent(model_name="gpt-4o-mini", max_tokens=None)

        assert agent.max_tokens > 500

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tokens": 0},
            {"max_tokens": -1},
            {"context_length": 0},
            {"context_length": -1},
        ],
    )
    def test_non_positive_windows_raise_without_a_lookup(
        self, kwargs
    ):
        with (
            patch(
                "swarms.utils.llm_backend.get_model_info"
            ) as lookup,
            pytest.raises(AgentInitializationError),
        ):
            self._agent(model_name="non-positive-probe", **kwargs)

        assert lookup.call_count == 0

    def test_saved_state_path_is_honoured(self):
        """It was assigned, then overwritten with a generated name twelve
        lines later, so the caller's path never reached save()."""
        agent = self._agent(saved_state_path="/tmp/chosen-state.json")

        assert agent.saved_state_path == "/tmp/chosen-state.json"

    def test_saved_state_path_defaults_when_unset(self):
        paths = {self._agent().saved_state_path for _ in range(2)}

        assert len(paths) == 2
        for path in paths:
            assert re.fullmatch(
                r"agent-[0-9a-f]{32}_state\.json", path
            )

    def test_unknown_model_falls_back_for_both(self):
        """An unrecognised model must not raise out of __init__."""
        agent = self._agent(
            model_name="totally-made-up-model-xyz",
            context_length=None,
            max_tokens=None,
        )

        assert agent.context_length == 16000
        assert agent.max_tokens == 16000

    def test_model_info_is_looked_up_once_per_model(self):
        info = {"max_input_tokens": 90000, "max_output_tokens": 9000}
        with patch(
            "swarms.utils.llm_backend.get_model_info",
            return_value=info,
        ) as lookup:
            agents = [
                self._agent(
                    model_name="model-info-cache-probe",
                    context_length=None,
                    max_tokens=None,
                )
                for _ in range(2)
            ]

        assert lookup.call_count == 1
        assert [(a.context_length, a.max_tokens) for a in agents] == [
            (90000, 9000),
            (90000, 9000),
        ]


class TestFunctionCallingWarning:
    """The function-calling warning is for agents that actually have tools."""

    @staticmethod
    def _warnings_for(**kwargs):
        agent = _patched_agent(
            "warn_agent", model_name="gpt-5.4", **kwargs
        )
        with (
            patch(
                "swarms.agents.llm_manager._model_supports_function_calling",
                return_value=False,
            ),
            patch(
                "swarms.agents.llm_manager._logged_capability_messages",
                set(),
            ),
            patch("swarms.agents.llm_manager.logger") as log,
        ):
            agent.check_model_supports_utilities()
        return " ".join(str(c) for c in log.log.call_args_list)

    def test_no_tools_no_function_calling_warning(self):
        assert (
            "does not support function calling"
            not in self._warnings_for()
        )

    def test_with_tools_the_warning_still_fires(self):
        warnings = self._warnings_for(
            tools_list_dictionary=[{"function": {"name": "x"}}]
        )
        assert "does not support function calling" in warnings


class TestToolsListIsolation:
    """tools_list_dictionary must not be shared between Agent instances."""

    @staticmethod
    def _agent(name, **kwargs):
        return _patched_agent(name, model_name="gpt-5.4", **kwargs)

    def test_default_is_per_instance(self):
        """One agent's tools must not reach another, or the next one."""
        first = self._agent("First")
        second = self._agent("Second")
        first.tools_list_dictionary.append(
            {"function": {"name": "x"}}
        )

        assert second.tools_list_dictionary == []
        # a fresh agent too: the old pollution outlived agents on __defaults__
        assert self._agent("Third").tools_list_dictionary == []
        given = [{"function": {"name": "given"}}]
        assert (
            self._agent(
                "Fourth", tools_list_dictionary=given
            ).tools_list_dictionary
            == given
        )


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, DEFAULT_AGENT_DESCRIPTION),
        ({"agent_description": "x"}, "x"),
        ({"description": "Checks tax math."}, "Checks tax math."),
        ({"agent_description": None, "description": "y"}, "y"),
        ({"agent_description": "x", "description": "y"}, "x"),
    ],
)
def test_description_is_another_name_for_agent_description(
    kwargs, expected
):
    agent = _patched_agent("described", **kwargs)
    assert (agent.agent_description, agent.description) == (
        expected,
        expected,
    )


def test_list_base_models_schema_reaches_short_memory():
    class Order(BaseModel):
        item: str
        qty: int

    agent = _patched_agent(
        "Order-Agent",
        model_name="gpt-5.4-mini",
        list_base_models=[Order],
    )

    schema = agent.short_memory.conversation_history[-1]["content"]
    assert "Order" in schema and "item" in schema and "qty" in schema


def test_safety_prompt_on_reaches_the_model():
    from swarms.prompts.safety_prompt import SAFETY_PROMPT

    agent = Agent(
        agent_name="Safety-Agent",
        model_name="gpt-5.4-mini",
        system_prompt="Be terse.",
        safety_prompt_on=True,
        max_loops=1,
        print_on=False,
        persistent_memory=False,
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None)
            )
        ],
        usage=None,
    )
    with patch(
        "swarms.utils.litellm_wrapper.completion",
        return_value=response,
    ) as completion:
        agent.run("hi")

    system = [
        m["content"]
        for m in completion.call_args.kwargs["messages"]
        if m["role"] == "system"
    ]
    assert system == [f"Be terse.\n\n{SAFETY_PROMPT}".strip()]


def test_system_prompt_defaults_follow_max_loops():
    from swarms.prompts.autonomous_agent_prompt import (
        get_autonomous_agent_prompt,
    )
    from swarms.tools.autonomous_loop_tools import (
        get_autonomous_loop_tool_names,
    )

    auto = get_autonomous_agent_prompt(
        selected_tools=[
            name
            for name in get_autonomous_loop_tool_names()
            if name != "bash"
        ]
    )
    for options, expected in (
        ({"max_loops": 1}, ""),
        ({"max_loops": 3}, ""),
        ({"max_loops": "auto"}, auto),
        (
            {"system_prompt": "Be terse.", "max_loops": "auto"},
            f"Be terse.\n\n{auto}",
        ),
    ):
        agent = Agent(
            agent_name="Prompt-Agent",
            model_name="gpt-5.4-mini",
            print_on=False,
            persistent_memory=False,
            **options,
        )
        assert agent.system_prompt == expected


class TestAutonomousAgentLoop:
    """The ``max_loops="auto"`` loop lives in ``AutonomousAgentLoop``, not on
    ``Agent``. These pin the seam: the loop is wired up, it reads and writes
    agent state through its back-reference, and ``Agent.run`` routes to it.
    """

    @staticmethod
    def _agent(max_loops="auto", **kwargs):
        return _patched_agent(
            "AutoLoopAgent",
            model_name="gpt-5.4",
            max_loops=max_loops,
            **kwargs,
        )

    def test_loop_is_built_on_first_read_and_back_references_agent(
        self,
    ):
        """The loop and its transcript are built on first read, once."""
        with patch(
            "swarms.agents.autonomous_loop.Conversation"
        ) as transcript:
            agent = self._agent(max_loops=1)
            assert transcript.call_count == 0
            loop = agent.autonomous_loop
        assert isinstance(loop, AutonomousAgentLoop)
        assert loop.agent is agent
        assert agent.autonomous_loop is loop

    def test_unused_helpers_are_built_on_first_read(self, mocked_llm):
        """A plain agent builds its optional helpers only when read."""
        lazy = ("skills", "marketplace", "tool_struct", "mcp_manager")
        agent = self._agent(max_loops=1, llm=mocked_llm)
        agent.run("hi")
        assert agent.mcp_enabled is False and agent.skills_dir is None
        assert not set(lazy) & set(vars(agent))
        for name in lazy:
            assert getattr(agent, name) is getattr(agent, name)
        assert agent.marketplace.agent is agent
        assert not set(lazy) - set(vars(agent))
        with_tools = self._agent(llm=mocked_llm, tools=[_add])
        assert "tool_struct" in vars(with_tools)
        with pytest.raises(Exception, match="oauth must be"):
            self._agent(llm=mocked_llm, mcp_oauth=1)

    def test_loop_owns_the_tool_methods_not_the_agent(self):
        """The moved methods live on the loop; Agent must not regrow them."""
        agent = self._agent()
        for name in (
            "_create_plan_tool",
            "_think_tool",
            "_subtask_done_tool",
            "_get_next_executable_subtask",
            "_all_subtasks_complete",
        ):
            assert hasattr(agent.autonomous_loop, name)
            assert not hasattr(agent, name)

    def test_agent_entry_point_delegates_to_the_loop(self):
        """Agent._run_autonomous_loop is a passthrough, not a rewrite."""
        agent = self._agent()
        with patch.object(
            agent.autonomous_loop,
            "_run_autonomous_loop",
            return_value="delegated",
        ) as loop_run:
            result = agent._run_autonomous_loop(task="do it")

        assert result == "delegated"
        loop_run.assert_called_once()
        assert loop_run.call_args.kwargs["task"] == "do it"

    def test_run_routes_auto_mode_to_the_loop(self):
        """max_loops="auto" reaches the loop; a fixed count does not."""
        agent = self._agent()
        with patch.object(
            agent.autonomous_loop,
            "_run_autonomous_loop",
            return_value="auto-path",
        ) as loop_run:
            assert agent.run("go") == "auto-path"
        loop_run.assert_called_once()

        fixed = self._agent(max_loops=1)
        with (
            patch.object(
                fixed.autonomous_loop, "_run_autonomous_loop"
            ) as loop_run,
            patch.object(fixed, "_run", return_value="fixed-path"),
        ):
            assert fixed.run("go") == "fixed-path"
        loop_run.assert_not_called()

    def test_all_subtasks_complete_reads_agent_state(self):
        """The loop's view of completion comes from the agent, not itself."""
        agent = self._agent()
        loop = agent.autonomous_loop

        agent.autonomous_subtasks = []
        assert loop._all_subtasks_complete() is False

        agent.autonomous_subtasks = [
            {"id": 1, "status": "completed"},
            {"id": 2, "status": "pending"},
        ]
        assert loop._all_subtasks_complete() is False

        # "failed" counts as finished -- the loop must not spin on it
        agent.autonomous_subtasks = [
            {"id": 1, "status": "completed"},
            {"id": 2, "status": "failed"},
        ]
        assert loop._all_subtasks_complete() is True

    def test_next_executable_subtask_respects_dependencies(self):
        """A pending subtask is only returned once its dependencies finish."""
        agent = self._agent()
        loop = agent.autonomous_loop

        agent.autonomous_subtasks = []
        agent.subtask_status = {}
        assert loop._get_next_executable_subtask() is None

        agent.autonomous_subtasks = [
            {"id": 1, "status": "pending", "dependencies": []},
            {"id": 2, "status": "pending", "dependencies": [1]},
        ]
        agent.subtask_status = {1: "pending"}
        assert loop._get_next_executable_subtask()["id"] == 1

        agent.autonomous_subtasks[0]["status"] = "completed"
        agent.subtask_status = {1: "completed"}
        assert loop._get_next_executable_subtask()["id"] == 2

        agent.autonomous_subtasks[1]["status"] = "completed"
        assert loop._get_next_executable_subtask() is None

    @pytest.mark.parametrize("entry", ["run", "arun"])
    def test_loop_drives_plan_then_execution_against_a_stub_llm(
        self, entry
    ):
        """A canned LLM carries the loop from planning through completion."""
        prompts = []
        tokens = []

        async def on_token(token):
            tokens.append(token)

        step = {
            "step_id": "s1",
            "description": "step one",
            "priority": "high",
            "dependencies": [],
        }
        plan = {"task_description": "the loop", "steps": [step]}
        done = {
            "task_id": "s1",
            "summary": "done",
            "success": True,
        }

        def call(name, arguments):
            fn = {"name": name, "arguments": json.dumps(arguments)}
            return [{"function": fn}]

        def fake_call_llm(self, task=None, *args, **kwargs):
            prompts.append(task)
            if kwargs.get("streaming_callback"):
                kwargs["streaming_callback"]("tok")
            if len(prompts) == 1:
                return call("create_plan", plan)
            if len(prompts) <= 3:
                return call("subtask_done", done)
            return "FINAL"

        agent = self._agent()
        with patch.object(Agent, "call_llm", fake_call_llm):
            if entry == "run":
                output = agent.run("exercise the loop")
            else:
                # arun hands the worker thread a bridge to the async callback.
                output = asyncio.run(
                    agent.arun(
                        "exercise the loop",
                        streaming_callback=on_token,
                    )
                )
                assert tokens and set(tokens) == {"tok"}

        assert prompts, "the loop never called the LLM"
        assert output is not None
        # the plan the loop built lands on the agent, reached via self.agent
        assert agent.plan_created is True
        assert [s["step_id"] for s in agent.autonomous_subtasks] == [
            "s1"
        ]
        assert agent.subtask_status["s1"] == "completed"


def _stream_chunk(content=None, tool=None):
    tool_calls = None
    if tool:
        tool_calls = [
            SimpleNamespace(
                index=0,
                id=tool.get("id"),
                function=SimpleNamespace(
                    name=tool.get("name"),
                    arguments=tool.get("arguments"),
                ),
            )
        ]
    delta = SimpleNamespace(
        content=content, tool_calls=tool_calls, reasoning_content=None
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=None)],
        model="stub",
        usage=None,
    )


def _add(a: int, b: int) -> str:
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return str(a + b)


class TestArunNative:
    """arun() awaits the provider on the event loop instead of threading run()."""

    def _bare_agent(self):
        agent = Agent.__new__(Agent)
        agent.autosave = False
        agent.agent_name = "arun-test"
        agent.to_dict = lambda: {}
        return agent

    @staticmethod
    def _provider(turns, seen_threads, gate=None):
        """An acompletion stub replaying one list of chunks per call."""
        turns = iter(turns)

        async def acompletion(**params):
            seen_threads.add(threading.current_thread())
            chunks = next(turns)
            if not params.get("stream"):
                message = SimpleNamespace(
                    content=chunks, tool_calls=None
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=message, finish_reason="stop"
                        )
                    ],
                    model="stub",
                    usage=None,
                )

            async def stream():
                for i, chunk in enumerate(chunks):
                    # The consumer opens the gate only once it holds the first token.
                    if gate is not None and i == 1:
                        await asyncio.wait_for(gate.wait(), 5)
                    yield chunk

            return stream()

        return acompletion

    def _run(self, turns, body, gate=None, **agent_kwargs):
        threads = set()
        with (
            patch.object(
                litellm_wrapper,
                "acompletion",
                self._provider(turns, threads, gate),
            ),
            patch.object(
                litellm_wrapper,
                "completion",
                side_effect=AssertionError(
                    "blocking completion used"
                ),
            ),
        ):
            agent = Agent(
                agent_name="native",
                model_name="gpt-5.4",
                max_loops=agent_kwargs.pop("max_loops", 1),
                print_on=False,
                verbose=False,
                **agent_kwargs,
            )
            result = body(agent)
        assert threads == {threading.main_thread()}
        return agent, result

    def test_arun_awaits_the_provider_on_the_loop(self):
        _, result = self._run(
            ["4"], lambda agent: asyncio.run(agent.arun("2+2?"))
        )
        assert result == "4"

    def test_arun_stream_yields_tokens_before_the_stream_ends(self):
        async def consume(agent, gate):
            tokens = []
            async for token in agent.arun_stream("hi"):
                tokens.append(token)
                gate.set()
            return tokens

        # The provider waits on the gate, so a buffered stream would time out.
        gate = asyncio.Event()

        async def run(agent):
            return await consume(agent, gate)

        _, tokens = self._run(
            [[_stream_chunk("Hel"), _stream_chunk("lo")]],
            lambda agent: asyncio.run(run(agent)),
            gate=gate,
        )
        assert tokens == ["Hel", "lo"]

    @pytest.mark.parametrize("is_async", [True, False])
    def test_arun_streams_to_sync_and_async_callbacks_through_a_tool_call(
        self, is_async
    ):
        tokens = []

        async def async_callback(token):
            tokens.append(token)

        callback = async_callback if is_async else tokens.append
        call = {
            "id": "c1",
            "name": "_add",
            "arguments": '{"a": 2, "b": 3}',
        }
        agent, _ = self._run(
            [[_stream_chunk(tool=call)], [_stream_chunk("5")]],
            lambda agent: asyncio.run(
                agent.arun("add", streaming_callback=callback)
            ),
            max_loops=2,
            tools=[_add],
        )
        assert tokens[-1] == "5" and "_add" in tokens
        history = agent.short_memory.conversation_history
        assert any("result:\n5" in str(m["content"]) for m in history)

    def test_arun_raises_the_original_error(self):
        agent = self._bare_agent()
        agent.interactive = False

        with pytest.raises(ValueError, match="No task provided"):
            asyncio.run(Agent.arun(agent, None))

    def test_handle_run_error_tolerates_braces_in_provider_message(
        self,
    ):
        """Provider JSON bodies contain braces; logging must not KeyError (#2861)."""
        agent = self._bare_agent()
        agent.autosave = False
        err = ValueError(
            "Error code: 404 - [{'error': {'code': 404, 'message': 'missing'}}]"
        )
        with pytest.raises(ValueError, match="Error code: 404"):
            agent._handle_run_error(err)


def test_run_stream_close_stops_the_run():
    calls = []

    def completion(**params):
        calls.append(params)
        # 300 chunks 10 ms apart, so the test closes it mid-response.
        for _ in range(300):
            yield _stream_chunk("a")
            time.sleep(0.01)

    with patch.object(litellm_wrapper, "completion", completion):
        agent = Agent(agent_name="close", max_loops=3, print_on=False)
        stream = agent.run_stream("hi")
        assert next(stream) == "a"
        stream.close()
    assert len(calls) == 1
    assert agent.streaming_on is False
    assert agent.llm.stream is False


def test_run_stream_close_returns_while_the_run_is_silent():
    """Closing the stream does not wait for a run that sends no further token."""
    release = threading.Event()

    def completion(**params):
        yield _stream_chunk("a")
        release.wait(10)

    with patch.object(litellm_wrapper, "completion", completion):
        agent = Agent(
            agent_name="silent", max_loops=1, print_on=False
        )
        stream = agent.run_stream("hi")
        assert next(stream) == "a"

        started = time.perf_counter()
        stream.close()
        waited = time.perf_counter() - started
        release.set()

    assert waited < 3


class TestEmptyTaskGuard:
    """run() must not read stdin for an empty task when interactive=False."""

    @pytest.mark.parametrize("empty_task", ["", "   ", "\n\t ", None])
    def test_non_interactive_empty_task_raises(self, empty_task):
        """A commented-out `self.interactive and ...` left the guard
        unconditional, so an empty task blocked on console input. Raising
        proves the prompt, which follows this branch, is never reached.
        """
        agent = Agent.__new__(Agent)
        agent.interactive = False

        with pytest.raises(ValueError, match="No task provided"):
            Agent.run(agent, empty_task)


class TestToolExecutionRetry:
    """#1794: it called execute_tools once regardless of tool_retry_attempts,
    caught only AgentToolExecutionError — which nothing raises — and returned,
    so a failed tool run left no Tool Executor entry and the model carried on
    as though the call had succeeded.
    """

    @staticmethod
    def _agent(attempts=3, name="A"):
        """A bare Agent carrying only what tool_execution_retry reads."""
        agent = Agent.__new__(Agent)
        agent.agent_name = name
        agent.tool_retry_attempts = attempts
        agent.tool_manager = ToolManager(agent)
        return agent

    @pytest.mark.parametrize("attempts", [3, 5])
    def test_retries_up_to_the_configured_attempts(self, attempts):
        agent = self._agent(attempts=attempts)
        calls = []

        def failing(response, loop_count):
            calls.append(loop_count)
            raise RuntimeError("simulated tool failure")

        agent.tool_manager.execute_tools = failing
        with pytest.raises(AgentToolExecutionError):
            agent.tool_manager.tool_execution_retry(
                [{"function": {}}], 1
            )

        # The regression: this was 1 regardless of tool_retry_attempts.
        assert len(calls) == attempts

    def test_failure_is_raised_not_swallowed(self):
        """Returning None hid tool failures: no error, and no Tool Executor
        entry in short_memory."""
        agent = self._agent(attempts=1)

        def failing(response, loop_count):
            raise RuntimeError("simulated tool failure")

        agent.tool_manager.execute_tools = failing
        with pytest.raises(AgentToolExecutionError) as excinfo:
            agent.tool_manager.tool_execution_retry(
                [{"function": {}}], 1
            )

        # The underlying error is chained, not discarded.
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert "simulated tool failure" in str(
            excinfo.value.__cause__
        )

    def test_catches_the_exception_types_actually_raised(self):
        """Nothing raises AgentToolExecutionError, so catching only that type
        caught nothing. A ValueError must be retried like any other.
        """
        agent = self._agent(attempts=2)
        calls = []

        def failing(response, loop_count):
            calls.append(1)
            raise ValueError("a tool's own error type")

        agent.tool_manager.execute_tools = failing
        with pytest.raises(AgentToolExecutionError):
            agent.tool_manager.tool_execution_retry(
                [{"function": {}}], 1
            )
        assert len(calls) == 2

    def test_stops_retrying_once_a_attempt_succeeds(self):
        agent = self._agent(attempts=4)
        calls = []

        def flaky(response, loop_count):
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("transient")

        agent.tool_manager.execute_tools = flaky
        agent.tool_manager.tool_execution_retry([{"function": {}}], 1)

        # Third attempt succeeded, so the fourth must not run.
        assert len(calls) == 3

    def test_a_failing_tool_runs_once_per_attempt(self):
        runs = []

        def charge_card(amount: int) -> str:
            runs.append(amount)
            raise RuntimeError("gateway timeout")

        agent = self._agent(attempts=3)
        agent.print_on = False
        agent.tool_struct = BaseTool(tools=[charge_card])
        call = {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "charge_card",
                "arguments": json.dumps({"amount": 500}),
            },
        }

        with pytest.raises(AgentToolExecutionError):
            agent.tool_manager.tool_execution_retry([call], 1)
        assert len(runs) == 3

    def test_only_the_failing_call_is_retried(self):
        runs = []

        def send_email(to: str) -> str:
            runs.append("send_email")
            return "sent"

        def charge_card(amount: int) -> str:
            runs.append("charge_card")
            raise RuntimeError("gateway timeout")

        agent = self._agent(attempts=3)
        agent.print_on = False
        agent.short_memory = SimpleNamespace(add=lambda **kw: None)
        agent.tool_struct = BaseTool(tools=[send_email, charge_card])
        calls = [
            {
                "id": "e1",
                "type": "function",
                "function": {
                    "name": "send_email",
                    "arguments": json.dumps({"to": "a@b.c"}),
                },
            },
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "charge_card",
                    "arguments": json.dumps({"amount": 500}),
                },
            },
        ]

        with pytest.raises(AgentToolExecutionError):
            agent.tool_manager.tool_execution_retry(calls, 1)
        assert runs.count("send_email") == 1
        assert runs.count("charge_card") == 3

    @pytest.mark.parametrize("use_arun", [False, True])
    @pytest.mark.parametrize("local_fails", [False, True])
    def test_python_and_mcp_calls_of_one_turn_are_both_answered(
        self, use_arun, local_fails
    ):
        """Each call runs once where it belongs, even when the other fails."""
        runs, sent, mcp_batches = [], [], []

        def write_note(text: str) -> str:
            """Write a note.

            Args:
                text: The note.
            """
            runs.append(text)
            if local_fails:
                raise RuntimeError("disk full")
            return "written"

        def function_call(call_id, name, arguments):
            return {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }

        def completion(**params):
            sent.append(params["messages"])
            message = {"role": "assistant", "content": "done"}
            if len(sent) == 1:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        function_call(
                            "w1", "write_note", '{"text": "hi"}'
                        ),
                        function_call("m1", "lookup", "{}"),
                    ],
                }
            return ModelResponse(choices=[{"message": message}])

        async def acompletion(**params):
            return completion(**params)

        def run_mcp(response, output_type="dict"):
            if not isinstance(response, list):
                return []
            mcp_batches.append(
                [call["function"]["name"] for call in response]
            )
            return [{"tool": "lookup", "result": "MCP-ANSWER"}]

        async def arun_mcp(response, output_type="dict"):
            return run_mcp(response)

        with (
            patch.object(litellm_wrapper, "completion", completion),
            patch.object(litellm_wrapper, "acompletion", acompletion),
            patch.object(
                ToolManager,
                "add_mcp_tools_to_memory",
                return_value=[],
            ),
        ):
            agent = Agent(
                agent_name="mixed",
                model_name="gpt-5.4",
                max_loops=2,
                tools=[write_note],
                mcp_url="http://localhost:9/mcp",
                tool_retry_attempts=1,
                print_on=False,
            )
            agent.mcp_manager.execute_tool_calls = run_mcp
            agent.mcp_manager.aexecute_tool_calls = arun_mcp
            agent.llm_manager.run_side_call = (
                lambda *a, **kw: "summary"
            )

            async def side_call(*args, **kwargs):
                return "summary"

            agent.llm_manager.arun_side_call = side_call
            if use_arun:
                asyncio.run(agent.arun("go"))
            else:
                agent.run("go")

        answers = {
            message["tool_call_id"]: message["content"]
            for message in sent[-1]
            if message["role"] == "tool"
        }
        assert runs == ["hi"]
        assert mcp_batches == [["lookup"]]
        assert "MCP-ANSWER" in answers["m1"]
        assert ("disk full" if local_fails else "written") in answers[
            "w1"
        ]

    @staticmethod
    def _tool_agent(tools, attempts=1):
        agent = TestToolExecutionRetry._agent(attempts=attempts)
        agent.tools = tools
        agent.tool_struct = BaseTool(tools=tools)
        agent.tool_loader = None
        agent.print_on = False
        agent.tool_call_summary = False
        agent.short_memory = SimpleNamespace(add=lambda **kw: None)
        return agent

    def test_a_call_with_no_output_gets_no_other_calls_result(self):
        def note(text: str) -> str:
            return "noted"

        def search(query: str) -> str:
            return "found"

        agent = self._tool_agent([note, search])
        calls = [
            {
                "id": "n1",
                "type": "function",
                "function": {
                    "name": "note",
                    "arguments": json.dumps({"text": "hi"}),
                },
            },
            {
                "id": "s1",
                "function": {
                    "name": "search",
                    "arguments": json.dumps({"query": "q"}),
                },
            },
        ]
        agent.short_memory = Conversation()
        results = {}
        agent.tool_manager.handle_tool_calls(
            calls,
            1,
            turn_calls=agent.short_memory.record_assistant(calls),
            turn_results=results,
        )
        assert results == {"n1": "Function 'note' result:\nnoted"}

    @pytest.mark.parametrize("use_arun", [False, True])
    def test_results_reach_calls_the_provider_gave_no_id(
        self, use_arun
    ):
        def note(text: str) -> str:
            return f"noted {text}"

        agent = self._tool_agent([note])
        agent.short_memory = Conversation()
        calls = [
            {
                "id": "",
                "type": "function",
                "function": {
                    "name": "note",
                    "arguments": json.dumps({"text": text}),
                },
            }
            for text in ("one", "two")
        ]
        turn_calls = agent.short_memory.record_assistant(calls)
        if use_arun:
            asyncio.run(
                agent.tool_manager.ahandle_tool_calls(
                    calls, 1, turn_calls
                )
            )
        else:
            agent.tool_manager.handle_tool_calls(calls, 1, turn_calls)

        answers = [
            message["content"]
            for message in agent.short_memory.to_messages()
            if message["role"] == "tool"
        ]
        assert [
            "noted one" in answers[0],
            "noted two" in answers[1],
        ] == [
            True,
            True,
        ]

    def test_the_raised_error_is_the_call_that_failed(self):
        tries = []

        def charge_card(amount: int) -> str:
            raise RuntimeError("gateway timeout")

        def search(query: str) -> str:
            tries.append(query)
            if len(tries) == 1:
                raise RuntimeError("rate limited")
            return "found"

        agent = self._tool_agent([charge_card, search], attempts=2)
        calls = [
            {
                "id": name,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }
            for name, arguments in (
                ("charge_card", {"amount": 5}),
                ("search", {"query": "q"}),
            )
        ]
        with pytest.raises(
            AgentToolExecutionError, match="gateway timeout"
        ):
            agent.tool_manager.tool_execution_retry(calls, 1)
        assert len(tries) == 2

    def test_a_failed_call_keeps_the_other_results(self):
        def send_email(to: str) -> str:
            return "sent"

        def charge_card(amount: int) -> str:
            raise RuntimeError("gateway timeout")

        agent = self._tool_agent([send_email, charge_card])
        calls = [
            {
                "id": "e1",
                "type": "function",
                "function": {
                    "name": "send_email",
                    "arguments": json.dumps({"to": "a@b.c"}),
                },
            },
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "charge_card",
                    "arguments": json.dumps({"amount": 500}),
                },
            },
        ]
        results = {}
        with pytest.raises(AgentToolExecutionError):
            agent.tool_manager.handle_tool_calls(
                calls, 1, turn_results=results
            )
        assert results["e1"] == "Function 'send_email' result:\nsent"
        assert results["c1"].startswith(
            "Error: Tool execution failed"
        )
        assert "gateway timeout" in results["c1"]

    def test_none_response_does_not_execute_or_raise(self):
        agent = self._agent()
        called = []
        agent.tool_manager.execute_tools = lambda **kw: called.append(
            1
        )

        agent.tool_manager.tool_execution_retry(None, 1)
        assert called == []

    def test_a_zero_or_none_attempt_count_still_runs_once(self):
        """0 must not mean 'never run the tools', which would silently
        disable tool execution entirely.
        """
        for attempts in (0, None):
            agent = self._agent(attempts=attempts)
            calls = []
            agent.tool_manager.execute_tools = (
                lambda response, loop_count: calls.append(1)
            )
            agent.tool_manager.tool_execution_retry(
                [{"function": {}}], 1
            )
            assert (
                len(calls) == 1
            ), f"attempts={attempts!r} should still run once"


class TestInteractiveFollowUp:
    def test_follow_up_input_reaches_the_next_request(self):
        agent = _patched_agent(
            "InteractiveAgent",
            model_name="gpt-5.4",
            max_loops=2,
            interactive=True,
        )
        requests = []

        def fake_call_llm(task=None, *args, **kwargs):
            requests.append(list(kwargs["messages"]))
            return "ok"

        agent.call_llm = fake_call_llm
        replies = iter(["What is the capital of Peru?", "exit"])
        with patch(
            "swarms.structs.agent.formatter.console.input",
            lambda *a, **k: next(replies),
        ):
            agent.run("Name a prime number.")

        assert len(requests) == 2
        assert requests[1][-1] == {
            "role": "user",
            "content": "What is the capital of Peru?",
        }


class TestToolFailureIsNotAnLLMError:
    """#1924: a tool that exhausted its own retries raised into the generation
    handler, which logged it as Agent.llm_error and re-ran the model, so one
    broken tool cost up to retry_attempts extra completions.
    """

    @staticmethod
    def _broken_tool(query: str) -> str:
        """Always fails.

        Args:
            query: anything at all.
        """
        raise RuntimeError("tool is broken")

    def test_a_failing_tool_does_not_re_run_the_model(self):
        agent = _patched_agent(
            "ToolFailAgent",
            model_name="gpt-5.4",
            dynamic_tools=False,
            tools=[self._broken_tool],
            retry_attempts=3,
        )

        llm_calls = []

        def fake_call_llm(task=None, *args, **kwargs):
            llm_calls.append(task)
            return [
                {
                    "type": "function",
                    "id": "call-1",
                    "function": {
                        "name": "_broken_tool",
                        "arguments": '{"query": "x"}',
                    },
                }
            ]

        agent.call_llm = fake_call_llm
        agent.run("use the tool")

        assert (
            len(llm_calls) == 1
        ), f"a tool failure re-ran the model {len(llm_calls)} times"


def test_failed_worker_keeps_its_error_instead_of_its_prompt():
    from swarms.structs.context_utils import (
        agent_answer,
        get_final_agent_answer,
    )
    from swarms.structs.multi_agent_exec import (
        run_agents_concurrently,
    )

    def _down(*args, **kwargs):
        raise RuntimeError("provider down")

    ok = _patched_agent("Ok", retry_attempts=1, retry_interval=0)
    ok.call_llm = lambda task=None, *a, **k: "4"
    failed = _patched_agent(
        "Failed", retry_attempts=1, retry_interval=0
    )
    failed.call_llm = _down

    outputs = run_agents_concurrently(
        agents=[ok, failed],
        task="What is 2+2?",
        return_agent_output_dict=True,
    )
    answers = get_final_agent_answer([ok, failed], outputs)

    assert isinstance(outputs["Failed"], Exception)
    assert answers == {
        "Ok": "4",
        "Failed": f"Error: {outputs['Failed']}",
    }

    failed.short_memory.add(role="Failed", content="partial answer")
    assert (
        agent_answer(failed, outputs["Failed"])
        == f"Error: {outputs['Failed']}"
    )


def test_blank_reply_on_a_reused_agent_is_not_its_previous_answer():
    from swarms import Conversation
    from swarms.structs.context_utils import run_on_conversation

    replies = iter(["Paris.", ""])
    agent = _patched_agent("Researcher")
    agent.call_llm = lambda task=None, *a, **k: next(replies)

    answers = []
    for task in ["Capital of France?", "Capital of Japan?"]:
        conversation = Conversation()
        conversation.add("User", task)
        answers.append(run_on_conversation(agent, conversation))

    assert answers == ["Paris.", ""]


class TestTextReplyFromAToolAgent:
    """A tool-carrying agent that answers in plain text made no tool call,
    yet execute_tools recorded "[] (empty list)" after the answer and, with
    tool_call_summary on, summarised it under the agent's own name. The
    answer was no longer the final message, so structures recording
    agent_answer() and output_type="final" both lost it.
    """

    @staticmethod
    def _price(ticker: str) -> str:
        """Look up a price.

        Args:
            ticker: The ticker symbol.
        """
        return "100"

    def _agent(self, reply, summary_calls, **kwargs):
        agent = _patched_agent(
            "ToolAgent",
            model_name="gpt-5.4",
            dynamic_tools=False,
            tools=[self._price],
            **kwargs,
        )
        agent.call_llm = lambda task=None, *a, **k: reply
        agent.tool_manager.temp_llm_instance_for_tool_summary = (
            lambda: SimpleNamespace(
                run=lambda prompt: summary_calls.append(prompt)
                or "SUMMARY"
            )
        )
        return agent

    @pytest.mark.parametrize("tool_call_summary", [True, False])
    def test_a_text_reply_stays_the_final_message(
        self, tool_call_summary
    ):
        from swarms.structs.context_utils import agent_answer

        summary_calls = []
        agent = self._agent(
            "The answer is 42.",
            summary_calls,
            tool_call_summary=tool_call_summary,
            output_type="final",
        )

        result = agent.run("What is 6*7?")

        roles = [
            m["role"] for m in agent.short_memory.conversation_history
        ]
        assert "Tool Executor" not in roles
        assert summary_calls == []
        assert agent_answer(agent) == "The answer is 42."
        assert result == "The answer is 42."

    def test_a_real_tool_call_is_still_recorded_and_summarised(self):
        summary_calls = []
        tool_call = {
            "type": "function",
            "id": "call-1",
            "function": {
                "name": "_price",
                "arguments": '{"ticker": "X"}',
            },
        }
        agent = self._agent(
            [tool_call], summary_calls, tool_call_summary=True
        )

        agent.run("price of X")

        history = agent.short_memory.conversation_history
        executor = [
            m for m in history if m["role"] == "Tool Executor"
        ]
        assert len(executor) == 1 and "100" in executor[0]["content"]
        assert len(summary_calls) == 1
        assert history[-1]["content"] == "SUMMARY"

    def test_a_tool_turn_makes_no_summary_call_by_default(self):
        summary_calls = []
        tool_call = {
            "type": "function",
            "id": "call-1",
            "function": {
                "name": "_price",
                "arguments": '{"ticker": "X"}',
            },
        }
        agent = self._agent([tool_call], summary_calls)

        agent.run("price of X")

        history = agent.short_memory.conversation_history
        assert agent.tool_call_summary is False
        assert summary_calls == []
        assert history[-1]["role"] == "Tool Executor"
        assert "100" in history[-1]["content"]


def test_handoff_returns_each_delegates_answer_not_its_transcript(
    tmp_path,
):
    from swarms.tools.handoffs_tool import handoff_task

    class NumberedLLM:
        calls = 0

        def run(self, task=None, *args, **kwargs):
            NumberedLLM.calls += 1
            return f"answer {NumberedLLM.calls}"

    registry = {
        name: _flow(name, NumberedLLM(), tmp_path)
        for name in ("Researcher", "Writer")
    }

    def delegate(*names):
        return handoff_task(
            [
                {"agent_name": name, "task": "t", "reasoning": "r"}
                for name in names
            ],
            agent_registry=registry,
        )

    delegate("Researcher")
    single = delegate("Researcher")
    parallel = delegate("Researcher", "Writer")

    assert "answer 2" in single
    assert "answer 1" not in single
    assert "answer 2" not in parallel


def test_handoffs_with_a_shared_name_are_rejected():
    researcher = Agent(model_name="gpt-4o-mini", print_on=False)
    writer = Agent(model_name="gpt-4o-mini", print_on=False)

    with pytest.raises(ValueError, match="swarm-worker-01"):
        Agent(
            agent_name="Lead",
            model_name="gpt-4o-mini",
            print_on=False,
            handoffs=[researcher, writer],
        )
    lead = Agent(
        agent_name="Lead",
        model_name="gpt-4o-mini",
        print_on=False,
        handoffs=[researcher, researcher],
    )
    assert lead.tool_manager.get_agent_registry() == {
        "swarm-worker-01": researcher
    }


class TestListTools:
    """#2426: Agent.list_tools names every tool the agent can call."""

    @staticmethod
    def _weather(city: str) -> str:
        """Get the weather.

        Args:
            city: The city.
        """
        return "sunny"

    @staticmethod
    def _agent(**kwargs):
        kwargs.setdefault("max_loops", 1)
        return Agent(
            agent_name="ListToolsAgent",
            model_name="gpt-5.4",
            print_on=False,
            **kwargs,
        )

    @staticmethod
    def _mcp_agent(get_tools, **kwargs):
        agent = TestListTools._agent(
            mcp_url="http://localhost:9/mcp", llm=object(), **kwargs
        )
        agent.mcp_manager.get_tools = get_tools
        return agent

    @staticmethod
    def _stock_schemas(*args, **kwargs):
        return [
            {"type": "function", "function": {"name": "lookup_stock"}}
        ]

    def test_local_tools_only(self):
        agent = self._agent(
            tools=[self._weather], dynamic_tools=False
        )
        assert agent.list_tools() == ["_weather"]

    def test_mcp_tools_only(self):
        agent = self._mcp_agent(
            self._stock_schemas, dynamic_tools=False
        )
        assert agent.list_tools() == ["lookup_stock"]

    def test_local_tools_come_before_mcp_tools(self):
        agent = self._mcp_agent(
            self._stock_schemas,
            tools=[self._weather],
            dynamic_tools=False,
        )
        assert agent.list_tools() == ["_weather", "lookup_stock"]

    def test_handoffs_add_handoff_task_last(self):
        agent = self._agent(
            tools=[self._weather],
            dynamic_tools=False,
            handoffs=[self._agent()],
        )
        assert agent.list_tools() == ["_weather", "handoff_task"]

    def test_dynamic_tools_include_deferred_tools_and_tool_search(
        self,
    ):
        agent = self._agent(tools=[self._weather], dynamic_tools=True)
        assert agent.tool_loader.deferred_names == ["_weather"]
        assert agent.list_tools() == ["_weather", "tool_search"]

    def test_autonomous_loop_tools_follow_local_tools(self):
        from swarms.tools.autonomous_loop_tools import (
            get_autonomous_loop_tool_names,
        )

        agent = self._agent(
            tools=[self._weather],
            dynamic_tools=False,
            max_loops="auto",
        )
        loop_tools = [
            name
            for name in get_autonomous_loop_tool_names()
            if name != "bash"
        ]
        assert agent.list_tools() == ["_weather", *loop_tools]

    def test_an_unreachable_mcp_server_leaves_the_other_names(self):
        def unreachable(*args, **kwargs):
            raise ConnectionError("server down")

        agent = self._mcp_agent(
            unreachable, tools=[self._weather], dynamic_tools=False
        )
        assert agent.list_tools() == ["_weather"]

    def test_mcp_tools_are_fetched_once(self):
        calls = []

        def get_tools(*args, **kwargs):
            calls.append(1)
            return self._stock_schemas()

        agent = self._mcp_agent(get_tools, dynamic_tools=False)
        agent.list_tools()
        agent.list_tools()
        assert len(calls) == 1


class TestConcurrentExecutionPool:
    """#1793: both concurrent entry points referenced self.executor, which
    __init__ never assigned — run_concurrent_tasks swallowed the AttributeError
    and returned None, talk_to_multiple_agents raised it. Both now build a
    call-scoped pool.
    """

    @staticmethod
    def _agent(name="A"):
        """A bare Agent — no __init__, so no client or provider calls."""
        agent = Agent.__new__(Agent)
        agent.agent_name = name
        return agent

    def test_no_executor_attribute_is_required(self):
        """The concurrent paths must not depend on an attribute __init__
        does not set."""
        agent = self._agent()
        assert not hasattr(agent, "executor")

    def test_run_concurrent_tasks_returns_one_result_per_task_in_order(
        self,
    ):
        agent = self._agent()
        with patch.object(
            Agent,
            "run",
            side_effect=lambda task, *a, **kw: f"ran:{task}",
        ):
            results = Agent.run_concurrent_tasks(
                agent, ["t1", "t2", "t3"]
            )

        # Order matters: results are zipped against the caller's task list.
        assert results == ["ran:t1", "ran:t2", "ran:t3"]

    def test_concurrent_paths_run_every_item_at_once_on_few_cpus(
        self,
    ):
        """#2713: the pool was os.cpu_count() wide, so on a 1-CPU host
        I/O-bound runs went one at a time."""
        agent = self._agent()
        others = [self._agent(n) for n in "BCDE"]
        barrier = threading.Barrier(4, timeout=5)

        def wait(*a, **kw):
            barrier.wait()
            return "ok"

        with patch("os.cpu_count", return_value=1):
            with patch.object(Agent, "run", side_effect=wait):
                assert (
                    Agent.run_concurrent_tasks(
                        agent, ["a", "b", "c", "d"]
                    )
                    == ["ok"] * 4
                )
            with patch.object(Agent, "talk_to", side_effect=wait):
                assert (
                    Agent.talk_to_multiple_agents(agent, others, "hi")
                    == ["ok"] * 4
                )

    def test_run_concurrent_tasks_propagates_failure(self):
        """The except branch logged and fell through, so a failed batch
        returned None and the caller saw no error."""
        agent = self._agent()
        with patch.object(
            Agent, "run", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="boom"):
                Agent.run_concurrent_tasks(agent, ["t1"])

    def test_talk_to_multiple_agents_returns_one_entry_per_agent(
        self,
    ):
        agent = self._agent()
        others = [self._agent("B"), self._agent("C")]
        with patch.object(
            Agent,
            "talk_to",
            side_effect=lambda other, task, *a, **kw: f"to:{other.agent_name}",
        ):
            outputs = Agent.talk_to_multiple_agents(
                agent, others, "hi"
            )

        assert outputs == ["to:B", "to:C"]

    def test_talk_to_multiple_agents_isolates_a_failing_agent(self):
        """One bad conversation contributes None; the others still return."""
        agent = self._agent()
        others = [self._agent("B"), self._agent("C")]

        def talk(other, task, *a, **kw):
            if other.agent_name == "B":
                raise RuntimeError("dead")
            return f"to:{other.agent_name}"

        with patch.object(Agent, "talk_to", side_effect=talk):
            outputs = Agent.talk_to_multiple_agents(
                agent, others, "hi"
            )

        assert outputs == [None, "to:C"]

    def test_pool_is_shut_down_after_each_call(self):
        """Call-scoped, so a reused agent must not leak a pool per call."""
        agent = self._agent()
        before = threading.active_count()
        with patch.object(
            Agent, "run", side_effect=lambda task, *a, **kw: task
        ):
            for _ in range(3):
                Agent.run_concurrent_tasks(agent, ["t1", "t2"])

        # Worker threads are joined on __exit__; allow a moment for teardown.
        for _ in range(50):
            if threading.active_count() <= before:
                break
            time.sleep(0.02)
        assert threading.active_count() <= before


class TestRunBatchedImagePairing:
    """`for task, imgs in zip(tasks, imgs)` rebound the parameter, so `imgs`
    received a bare str — and with the documented imgs=None default the zip
    raised before any task ran.
    """

    @staticmethod
    def _agent():
        agent = Agent.__new__(Agent)
        agent.agent_name = "batched"
        agent.reset = lambda: None
        return agent

    def test_tasks_without_images_run(self):
        """The documented default: imgs is optional."""
        agent = self._agent()
        with patch.object(Agent, "run", side_effect=lambda **kw: kw):
            assert Agent.run_batched(agent, ["t1", "t2"]) == [
                {"task": "t1"},
                {"task": "t2"},
            ]

    def test_each_task_gets_its_own_image_as_a_single_image(self):
        agent = self._agent()
        with patch.object(Agent, "run", side_effect=lambda **kw: kw):
            assert Agent.run_batched(
                agent, ["t1", "t2"], imgs=["a.png", "b.png"]
            ) == [
                {"task": "t1", "img": "a.png"},
                {"task": "t2", "img": "b.png"},
            ]

    def test_mismatched_lengths_raise_instead_of_dropping_tasks(self):
        """zip() would have run one task and discarded the rest in silence."""
        agent = self._agent()
        with patch.object(Agent, "run", side_effect=lambda **kw: kw):
            with pytest.raises(
                ValueError, match="one image per task"
            ):
                Agent.run_batched(
                    agent, ["t1", "t2", "t3"], imgs=["a.png"]
                )

    def test_each_task_is_sent_without_earlier_tasks(self, tmp_path):
        sent = []

        class RecordingLLM:
            def run(self, task=None, *args, **kwargs):
                sent.append(
                    [m.get("content") for m in kwargs["messages"]]
                )
                return f"answer to {task}"

        agent = _flow("batched", RecordingLLM(), tmp_path)
        results = agent.run_batched(["TASK-A", "TASK-B"])

        assert not any("TASK-A" in str(m) for m in sent[1])
        assert "TASK-A" not in str(results[1])


class TestEmptyToolsList:
    """`tools=[]` must mean the same as `tools=None`.

    `exists()` is `is not None`, so an empty list counted as having tools and
    bought the agent a `tool_search` schema with nothing to search.
    """

    @staticmethod
    def _agent(**kwargs):
        return Agent(
            agent_name="empty_tools_agent",
            model_name="gpt-5.4-mini",
            max_loops=1,
            **kwargs,
        )

    def test_empty_list_advertises_no_tools(self):
        assert self._agent(tools=[]).tools_list_dictionary == []

    def test_empty_list_matches_none(self):
        empty = self._agent(tools=[])
        none = self._agent(tools=None)
        assert (
            empty.tools_list_dictionary == none.tools_list_dictionary
        )
        assert ("tool_search" in empty.system_prompt) == (
            "tool_search" in none.system_prompt
        )

    def test_a_real_tool_still_defers(self):
        def sample(x: str) -> str:
            """Return x.

            Args:
                x: anything
            """
            return x

        agent = self._agent(tools=[sample], dynamic_tools=True)
        assert agent.tools_list_dictionary
        assert "tool_search" in agent.system_prompt


class TestAgentUsage:
    """``agent.usage`` is the provider's token count, summed over the agent's calls."""

    @staticmethod
    def _response(prompt, completion, cached=0):
        from types import SimpleNamespace

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="answer", tool_calls=None
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
                prompt_tokens_details=(
                    SimpleNamespace(cached_tokens=cached)
                    if cached
                    else None
                ),
            ),
        )

    @staticmethod
    def _agent(**kwargs):
        return Agent(
            agent_name="UsageAgent",
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
            verbose=False,
            persistent_memory=False,
            autosave=False,
            **kwargs,
        )

    def test_starts_at_zero_and_returns_a_copy(self):
        agent = _patched_agent("UsageAgent")
        usage = agent.usage
        assert usage == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
        usage["input_tokens"] = 999
        assert agent.usage["input_tokens"] == 0

    def test_a_run_reports_what_the_provider_returned(self):
        agent = self._agent()
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            return_value=self._response(120, 30, cached=100),
        ):
            agent.run("Say hi.")

        assert agent.usage == {
            "input_tokens": 120,
            "output_tokens": 30,
            "cached_tokens": 100,
            "reasoning_tokens": 0,
            "total_tokens": 150,
        }

    def test_totals_survive_an_llm_rebuild(self):
        agent = self._agent()
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            return_value=self._response(10, 5),
        ):
            agent.run("one")
            # tool_search and fallback models rebuild the client mid-run.
            agent.llm = agent.llm_handling()
            agent.run("two")

        assert agent.usage["total_tokens"] == 30

    def test_a_caller_supplied_llm_reports_into_the_agent(self):
        from swarms.utils.litellm_wrapper import LiteLLM

        agent = self._agent(llm=LiteLLM(model_name="gpt-5.4"))
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            return_value=self._response(4, 4),
        ):
            agent.run("x")

        assert agent.usage["total_tokens"] == 8

    def test_every_call_in_a_multi_loop_tool_run_is_counted(self):
        """Each loop makes two provider calls — the tool call and the tool
        summary — and all of them land in the total."""
        import json

        def add(a: int, b: int) -> int:
            """Add two numbers.

            Args:
                a: first
                b: second
            """
            return a + b

        calls = []

        def fake_completion(**kwargs):
            calls.append(kwargs)
            n = len(calls)
            if kwargs.get("tools"):
                tool_call = {
                    "id": f"call_{n}",
                    "type": "function",
                    "function": {
                        "name": "add",
                        "arguments": json.dumps({"a": 1, "b": 2}),
                    },
                }
                response = self._response(100 * n, n)
                response.choices[0].message.content = None
                response.choices[0].message.tool_calls = [tool_call]
                return response
            return self._response(100 * n, n)

        agent = self._agent(
            tools=[add], dynamic_tools=False, tool_call_summary=True
        )
        agent.max_loops = 3
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            side_effect=fake_completion,
        ):
            agent.run("Add 1 and 2.")

        # 3 loops x (tool call + summary call), with no call skipped.
        assert len(calls) == 6
        assert agent.usage == {
            "input_tokens": sum(100 * i for i in range(1, 7)),
            "output_tokens": sum(range(1, 7)),
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": sum(100 * i + i for i in range(1, 7)),
        }

    def test_a_streaming_run_is_counted_from_the_final_chunk(self):
        """Streaming usage arrives in a trailing usage-only chunk; the
        agent's streaming consumer must drain it into agent.usage."""
        from types import SimpleNamespace

        def chunk(text):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=text)
                    )
                ],
                usage=None,
            )

        usage_chunk = SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=40,
                completion_tokens=7,
                total_tokens=47,
                prompt_tokens_details=None,
            ),
        )

        agent = self._agent(streaming_on=True)
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            return_value=iter(
                [
                    chunk("SMH "),
                    chunk("vs "),
                    chunk("SOXX"),
                    usage_chunk,
                ]
            ),
        ) as fake:
            agent.run("Compare them.")

        assert fake.call_args.kwargs["stream_options"] == {
            "include_usage": True
        }
        assert agent.usage == {
            "input_tokens": 40,
            "output_tokens": 7,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 47,
        }


class TestAgentInputTokens:
    """``agent.input_tokens`` is the size of the next request, not a bill."""

    def test_counts_the_system_prompt_before_any_run(self):
        agent = _patched_agent(
            "CtxAgent", system_prompt="You are terse."
        )
        assert agent.input_tokens > 0

    def test_grows_as_the_conversation_grows(self):
        agent = _patched_agent("CtxAgent", system_prompt="Short.")
        before = agent.input_tokens
        agent.short_memory.add("User", "word " * 200)
        assert agent.input_tokens > before + 100

    def test_counts_tool_schemas_too(self):
        bare = _patched_agent("CtxAgent", system_prompt="Short.")
        with_tool = _patched_agent(
            "CtxAgent",
            system_prompt="Short.",
            dynamic_tools=False,
            tools=[_math_tool],
        )
        assert with_tool.input_tokens > bare.input_tokens

    def test_is_independent_of_usage(self):
        """usage is what the provider charged; input_tokens is a size."""
        agent = _patched_agent("CtxAgent", system_prompt="Short.")
        assert agent.usage["input_tokens"] == 0
        assert agent.input_tokens > 0


class TestSeededMessages:
    """``messages`` seeds the conversation and is sent as context."""

    PRIOR = [
        {"role": "user", "content": "My project is called Helios."},
        {"role": "assistant", "content": "Noted: Helios."},
    ]

    def test_constructor_messages_land_in_short_memory(self):
        agent = _patched_agent("SeedAgent", messages=self.PRIOR)

        contents = [
            m["content"]
            for m in agent.short_memory.conversation_history
        ]
        assert "My project is called Helios." in contents
        assert "Noted: Helios." in contents

    def test_constructor_messages_are_sent_as_context(self):
        agent = _patched_agent("SeedAgent", messages=self.PRIOR)
        sent = {}

        def fake_call_llm(task=None, *args, **kwargs):
            sent["messages"] = kwargs.get("messages")
            return "Helios"

        agent.call_llm = fake_call_llm
        agent.run("What is my project called?")

        contents = [m["content"] for m in sent["messages"]]
        assert "My project is called Helios." in contents
        assert "What is my project called?" in contents

    def test_run_messages_are_recorded_and_sent(self):
        agent = _patched_agent("SeedAgent")
        sent = {}

        def fake_call_llm(task=None, *args, **kwargs):
            sent["messages"] = kwargs.get("messages")
            return "Helios"

        agent.call_llm = fake_call_llm
        agent.run("What is my project called?", messages=self.PRIOR)

        assert [m["role"] for m in sent["messages"]] == [
            "user",
            "assistant",
            "user",
        ]

        recorded = [
            m["content"]
            for m in agent.short_memory.conversation_history
        ]
        assert "My project is called Helios." in recorded
        assert "Noted: Helios." in recorded


class TestLLMFailureRaises:
    """#2408: once its retries ran out, _run broke out of the loop and
    returned the formatted history, so run() returned '' with no error and
    fallback_models was never tried. Retries now belong to litellm, so a
    failed call reaches run() at once and run() moves to the next model.
    """

    TASK = "What is 2+2?"

    @staticmethod
    def _completion(calls, down):
        def fake_completion(**params):
            calls.append(params["model"])
            if params["model"] in down:
                raise RuntimeError(f"{params['model']} is down")
            message = SimpleNamespace(
                content=f"answer from {params['model']}",
                tool_calls=None,
                reasoning_content=None,
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=message, finish_reason="stop"
                    )
                ],
                usage=None,
            )

        return fake_completion

    @staticmethod
    def _agent(**kwargs):
        return Agent(
            agent_name="FallbackAgent",
            max_loops=1,
            print_on=False,
            verbose=False,
            persistent_memory=False,
            **kwargs,
        )

    def test_raises_when_the_model_fails(self):
        agent = self._agent(model_name="gpt-5.4")
        history_before = len(agent.short_memory.conversation_history)
        calls = []

        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=self._completion(calls, {"gpt-5.4"}),
        ):
            with pytest.raises(AgentLLMError):
                agent.run(self.TASK)

        assert calls == ["gpt-5.4"]
        assert (
            len(agent.short_memory.conversation_history)
            == history_before
        )

    def test_falls_back_to_the_next_model(self):
        agent = self._agent(
            fallback_models=["gpt-5.4", "claude-sonnet-4-6"]
        )
        calls = []

        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=self._completion(calls, {"gpt-5.4"}),
        ):
            output = agent.run(self.TASK)

        assert calls == ["gpt-5.4", "claude-sonnet-4-6"]
        assert "answer from claude-sonnet-4-6" in str(output)
        task_turns = [
            m
            for m in agent.short_memory.conversation_history
            if m["content"] == self.TASK
        ]
        assert len(task_turns) == 1

    def test_fallback_request_keeps_the_callers_messages(self):
        agent = self._agent(
            fallback_models=["gpt-5.4", "claude-sonnet-4-6"]
        )
        calls = []
        sent = {}
        fake_completion = self._completion(calls, {"gpt-5.4"})

        def recording_completion(**params):
            sent[params["model"]] = [
                m["content"] for m in params["messages"]
            ]
            return fake_completion(**params)

        prior = [
            {"role": "user", "content": "My project is Helios."},
            {"role": "assistant", "content": "Noted: Helios."},
        ]
        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=recording_completion,
        ):
            agent.run(self.TASK, messages=prior)

        assert sent["claude-sonnet-4-6"][-3:] == [
            "My project is Helios.",
            "Noted: Helios.",
            self.TASK,
        ]

    def test_raises_once_every_fallback_fails(self):
        agent = self._agent(
            fallback_models=["gpt-5.4", "claude-sonnet-4-6"]
        )
        calls = []

        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=self._completion(
                calls, {"gpt-5.4", "claude-sonnet-4-6"}
            ),
        ):
            with pytest.raises(AgentLLMError):
                agent.run(self.TASK)

        assert calls == ["gpt-5.4", "claude-sonnet-4-6"]

    def test_the_next_run_starts_from_the_primary_model(self):
        agent = self._agent(
            fallback_models=["gpt-5.4", "claude-sonnet-4-6"]
        )
        calls = []
        down = {"gpt-5.4"}

        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=self._completion(calls, down),
        ):
            agent.run(self.TASK)
            down.clear()
            output = agent.run(self.TASK)

        assert calls == ["gpt-5.4", "claude-sonnet-4-6", "gpt-5.4"]
        assert "answer from gpt-5.4" in str(output)
        assert agent.model_name == "gpt-5.4"

    def test_an_error_outside_the_model_call_keeps_the_model(self):
        agent = self._agent(
            fallback_models=["gpt-5.4", "claude-sonnet-4-6"]
        )
        calls = []

        def broken(response):
            raise ValueError("not a provider error")

        agent.tool_manager.parse_response = broken

        with patch.object(
            litellm_wrapper,
            "completion",
            side_effect=self._completion(calls, set()),
        ):
            with pytest.raises(ValueError):
                agent.run(self.TASK)

        assert calls == ["gpt-5.4"]

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            (
                {
                    "model_name": "claude-sonnet-4-6",
                    "fallback_models": ["gpt-5.4", "gpt-5.4-mini"],
                },
                ["claude-sonnet-4-6", "gpt-5.4", "gpt-5.4-mini"],
            ),
            (
                {"fallback_models": ["gpt-5.4", "gpt-5.4-mini"]},
                ["gpt-5.4", "gpt-5.4-mini"],
            ),
            (
                {
                    "model_name": "claude-sonnet-4-6",
                    "fallback_models": [
                        "claude-sonnet-4-6",
                        "gpt-5.4",
                    ],
                },
                ["claude-sonnet-4-6", "gpt-5.4"],
            ),
        ],
    )
    def test_model_name_runs_before_the_fallback_models(
        self, kwargs, expected
    ):
        agent = self._agent(**kwargs)
        calls = []

        with (
            patch.object(
                litellm_wrapper,
                "completion",
                side_effect=self._completion(calls, set(expected)),
            ),
            pytest.raises(AgentLLMError),
        ):
            agent.run(self.TASK)

        assert calls == expected

    def test_fallback_model_name_joins_the_model_list(self):
        agent = self._agent(
            model_name="gpt-5.4",
            fallback_model_name="claude-sonnet-4-6",
        )
        assert agent.fallback_models == [
            "gpt-5.4",
            "claude-sonnet-4-6",
        ]

        same = self._agent(
            model_name="gpt-5.4", fallback_model_name="gpt-5.4"
        )
        assert same.fallback_models == ["gpt-5.4"]


class TestCommsChannel:
    """An agent given a channel reads it before a run and posts to it after."""

    def _agent(self, name, channel, reply="done"):
        agent = _patched_agent(name, channel=channel)
        agent.requests = []

        def call_llm(task=None, *args, **kwargs):
            agent.requests.append(kwargs.get("messages"))
            return reply

        agent.call_llm = call_llm
        return agent

    def test_reads_prior_turns_and_posts_the_task_and_answer(
        self, tmp_path
    ):
        channel = FileChannel(tmp_path / "run.md")
        channel.post("Researcher", "Growth was 31%.")
        agent = self._agent(
            "Writer", channel, reply="Report: 31% growth."
        )

        agent.run("Write the report.")

        sent = [m["content"] for m in agent.requests[0]]
        assert sent[-2:] == ["Growth was 31%.", "Write the report."]
        assert channel.messages() == [
            {
                "agent_name": "Researcher",
                "content": "Growth was 31%.",
            },
            {
                "agent_name": agent.user_name,
                "content": "Write the report.",
            },
            {
                "agent_name": "Writer",
                "content": "Report: 31% growth.",
            },
        ]

    def test_agents_sharing_a_channel_post_the_task_once(
        self, tmp_path
    ):
        channel = FileChannel(tmp_path / "run.md")
        first = self._agent("First", channel, reply="one")
        second = self._agent("Second", channel, reply="two")

        first.run("Discuss.")
        second.run("Discuss.")

        roles = [m["agent_name"] for m in channel.messages()]
        assert roles == [first.user_name, "First", "Second"]
        # The second agent saw the first's answer, and the task only as its own turn.
        sent = [m["content"] for m in second.requests[0]]
        assert sent.count("Discuss.") == 1
        assert "one" in sent

    def test_given_messages_skip_the_channel_and_only_the_answer_is_posted(
        self, tmp_path
    ):
        channel = FileChannel(tmp_path / "run.md")
        channel.post("Researcher", "Growth was 31%.")
        agent = self._agent("Writer", channel, reply="ok")

        agent.run(
            "Write.",
            messages=[{"role": "user", "content": "Only this."}],
        )

        sent = [m["content"] for m in agent.requests[0]]
        assert "Growth was 31%." not in sent
        assert "Only this." in sent
        assert channel.messages() == [
            {
                "agent_name": "Researcher",
                "content": "Growth was 31%.",
            },
            {"agent_name": "Writer", "content": "ok"},
        ]

    def test_a_failed_run_posts_no_answer(self, tmp_path):
        channel = FileChannel(tmp_path / "run.md")
        agent = _patched_agent("Writer", channel=channel)

        def down(*args, **kwargs):
            raise RuntimeError("provider down")

        agent.llm_manager.call = down

        with pytest.raises(AgentLLMError):
            agent.run("Write.")

        assert [m["agent_name"] for m in channel.messages()] == [
            agent.user_name
        ]


class TestIntegerLoopRequest:
    """The integer max_loops path sends typed messages, not a flattened string."""

    def _agent(self, model_name="gpt-5.4-mini", **kwargs):
        return Agent(
            agent_name="IntPathTest",
            model_name=model_name,
            persistent_memory=False,
            print_on=False,
            verbose=False,
            autosave=False,
            tool_call_summary=False,
            **kwargs,
        )

    def _capture(self, monkeypatch, agent, replies):
        sent = []

        def call_llm(task=None, *args, **kwargs):
            sent.append((task, kwargs.get("messages")))
            return replies[len(sent) - 1]

        async def acall_llm(*args, **kwargs):
            return call_llm(*args, **kwargs)

        monkeypatch.setattr(agent, "call_llm", call_llm)
        monkeypatch.setattr(agent, "acall_llm", acall_llm)
        return sent

    def test_the_task_is_sent_as_a_user_message(self, monkeypatch):
        agent = self._agent(max_loops=1)
        sent = self._capture(monkeypatch, agent, ["done"])

        agent.run("find the bug")

        task, messages = sent[0]
        assert task is None
        assert any(
            m["role"] == "user" and "find the bug" in m["content"]
            for m in messages
        )

    @pytest.mark.parametrize("use_arun", [False, True])
    @pytest.mark.parametrize(
        "fails, expected", [(False, "sunny"), (True, "Error: ")]
    )
    def test_tool_results_are_paired_across_loops(
        self, monkeypatch, fails, expected, use_arun
    ):
        def get_weather(city: str) -> str:
            """Return the weather for a city.

            Args:
                city: The city name.
            """
            if fails:
                raise RuntimeError("weather API down")
            return f"{city}: sunny"

        agent = self._agent(max_loops=2, tools=[get_weather])
        call = {
            "id": "w1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Paris"}),
            },
        }
        sent = self._capture(
            monkeypatch, agent, [[call], "It is sunny in Paris."]
        )

        if use_arun:
            asyncio.run(agent.arun("weather in Paris?"))
        else:
            agent.run("weather in Paris?")

        messages = sent[1][1]
        turn = next(
            i for i, m in enumerate(messages) if m.get("tool_calls")
        )
        assert messages[turn + 1]["role"] == "tool"
        assert messages[turn + 1]["tool_call_id"] == "w1"
        assert expected in messages[turn + 1]["content"]

    def test_transforms_keep_the_flattened_prompt(self, monkeypatch):
        transforms = MessageTransforms(TransformConfig())
        agent = self._agent(max_loops=1, transforms=transforms)
        assert agent.transforms is transforms
        with pytest.raises(
            TypeError, match="MessageTransforms, not int"
        ):
            self._agent(transforms=5)
        sent = self._capture(monkeypatch, agent, ["done"])
        monkeypatch.setattr(
            "swarms.structs.agent.handle_transforms",
            lambda **kw: "FLATTENED",
        )

        agent.run("hello")

        assert sent[0] == ("FLATTENED", None)

    def test_caller_messages_pass_through_as_given(self, monkeypatch):
        agent = self._agent(max_loops=1)
        sent = self._capture(monkeypatch, agent, ["done"])
        image = [
            {"type": "text", "text": "look"},
            {
                "type": "image_url",
                "image_url": {"url": "https://x/a.png"},
            },
        ]

        agent.run(
            "Describe it",
            messages=[
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": image},
            ],
        )

        assert sent[0][1] == [
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": image},
            {"role": "user", "content": "Describe it"},
        ]

    def test_no_loop_markers_are_sent(self, monkeypatch):
        agent = self._agent(max_loops=3)
        sent = self._capture(monkeypatch, agent, ["a", "b", "c"])

        agent.run("Plan a trip")

        assert not any(
            "Reasoning Loop" in str(m["content"])
            for _, messages in sent
            for m in messages
        )

    @pytest.mark.parametrize(
        "model_name, roles",
        [
            (
                "gemini/gemini-3.5-flash-lite",
                ["user", "user", "user"],
            ),
            ("claude-sonnet-5", ["user", "user", "user"]),
            ("gpt-5.4-mini", ["user", "assistant", "assistant"]),
        ],
    )
    def test_later_loops_end_on_a_user_turn_when_the_model_needs_one(
        self, model_name, roles
    ):
        # Gemini 3.5+ and Claude 4.6+ reject a request ending on a model turn.
        reply = TestAgentUsage._response(1, 1)
        with patch.object(
            litellm_wrapper, "completion", return_value=reply
        ) as completion:
            output = self._agent(
                model_name=model_name, max_loops=3
            ).run("Plan a trip")

        calls = completion.call_args_list
        assert [
            c.kwargs["messages"][-1]["role"] for c in calls
        ] == roles
        assert "Continue" not in output

    def test_a_compressed_history_is_sent_as_its_summary(
        self, monkeypatch
    ):
        agent = self._agent(max_loops=2)
        sent = self._capture(monkeypatch, agent, ["first", "second"])

        class Compressor:
            def maybe_compress(self, agent):
                if len(sent) != 1:
                    return None
                agent.short_memory.compact(
                    summary="SUMMARY", summary_role="user"
                )
                return "SUMMARY"

        agent._context_compressor = Compressor()

        agent.run("task", messages=[{"role": "user", "content": "x"}])

        assert sent[1][1] == [{"role": "user", "content": "SUMMARY"}]

    def test_compression_is_on_by_default_only_for_auto_loops(self):
        cases = [
            ({"max_loops": 1}, False),
            ({"max_loops": 5}, False),
            ({"max_loops": "auto"}, True),
            ({"max_loops": 1, "dynamic_loops": True}, True),
            ({"max_loops": 1, "context_compression": True}, True),
            (
                {"max_loops": "auto", "context_compression": False},
                False,
            ),
        ]

        for kwargs, expected in cases:
            agent = self._agent(**kwargs)

            assert agent.context_compression is expected, kwargs
            assert (
                agent._context_compressor is not None
            ) is expected, kwargs

    def test_dynamic_loops_matches_an_explicit_auto_agent(self):
        class Answer(BaseModel):
            answer: str

        dynamic = self._agent(max_loops=1, dynamic_loops=True)
        explicit = self._agent(max_loops="auto")

        assert dynamic.max_loops == "auto"
        assert dynamic.system_prompt == explicit.system_prompt

        with pytest.raises(
            ValueError, match="output_schema is not supported"
        ):
            self._agent(
                max_loops=1,
                dynamic_loops=True,
                output_schema=Answer,
            )


class TestAgentOutputCleanerRemoval:
    """Tests confirming removal of unused output_cleaner parameter and op (#2719)."""

    def test_agent_has_no_output_cleaner_attribute(self):
        agent = _patched_agent("cleaner-test")
        assert not hasattr(agent, "output_cleaner")
        assert not hasattr(agent, "output_cleaner_op")

    def test_legacy_output_cleaner_kwarg_absorbed(self):
        agent = _patched_agent(
            "legacy-cleaner", output_cleaner=lambda s: "CLEANED"
        )
        assert not hasattr(agent, "output_cleaner")

    def test_direct_post_processing_on_run_return_value(
        self, tmp_path, mocked_llm
    ):
        agent = _flow(
            "post-process-test",
            mocked_llm,
            tmp_path,
            output_type="str",
        )
        result = agent.run("raw output")
        assert isinstance(result, str)
        cleaned = result.upper()
        assert "RAW OUTPUT" in cleaned


class _Report(BaseModel):
    title: str
    score: float


_VALID_REPORT = '{"title": "Plan", "score": 0.8}'
_INVALID_REPORT = '{"title": "Plan"}'


@pytest.mark.parametrize("use_arun", [False, True])
@pytest.mark.parametrize(
    "replies",
    [[_VALID_REPORT], [_INVALID_REPORT]],
    ids=["valid", "invalid"],
)
def test_output_schema_returns_a_validated_model(use_arun, replies):
    sent = []

    def completion(**params):
        sent.append(params)
        message = SimpleNamespace(
            content=replies[len(sent) - 1], tool_calls=None
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )

    async def acompletion(**params):
        return completion(**params)

    agent = Agent(max_loops=1, print_on=False, output_schema=_Report)

    def run(task):
        if use_arun:
            return asyncio.run(agent.arun(task))
        return agent.run(task)

    with (
        patch.object(litellm_wrapper, "completion", completion),
        patch.object(litellm_wrapper, "acompletion", acompletion),
    ):
        if replies[-1] == _INVALID_REPORT:
            with pytest.raises(AgentOutputSchemaError) as raised:
                run("Rate this plan.")
            assert raised.value.raw_output == _INVALID_REPORT
        else:
            assert run("Rate this plan.") == _Report(
                title="Plan", score=0.8
            )

    assert len(sent) == 1
    assert sent[0]["response_format"] is _Report
