"""Choosing between RouteHub and litellm, and what changes with each.

Offline: model calls are stubbed, an installed or missing library is
simulated through importlib.util.find_spec, and backend names are replaced
in the module's namespace so nothing is fetched.
"""

import asyncio
import importlib
import importlib.util
import socket
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseReasoningItem,
)
from pydantic import BaseModel

from swarms import Agent
from swarms.utils import llm_backend
from swarms.utils.litellm_wrapper import LiteLLM

BACKEND_OPTIONS = (
    "set_verbose",
    "ssl_verify",
    "drop_params",
)


def _with_installed(monkeypatch, *names):
    """Make find_spec report only the given backends as installed."""
    real = importlib.util.find_spec

    def find_spec(name, *args):
        if name in llm_backend.BACKENDS:
            return object() if name in names else None
        return real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def _use_backend(monkeypatch, backend, **names):
    """Select a backend and replace names it would otherwise provide."""
    monkeypatch.setattr(llm_backend, "BACKEND", backend)
    if backend == "litellm":
        # LiteLLM() writes litellm's module settings, so they are restored afterwards.
        litellm = importlib.import_module("litellm")
        for name in BACKEND_OPTIONS:
            monkeypatch.setattr(litellm, name, getattr(litellm, name))
        names.setdefault("_module", litellm)
    namespace = vars(llm_backend)
    for name, value in names.items():
        monkeypatch.setitem(namespace, name, value)


def _response():
    message = SimpleNamespace(content="ok", tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=None
    )


class TestSelectBackend:
    def test_routehub_is_chosen_when_installed(self, monkeypatch):
        monkeypatch.delenv("SWARMS_LLM_BACKEND", raising=False)
        _with_installed(monkeypatch, "routehub", "litellm")
        assert llm_backend.select_backend() == "routehub"

    def test_litellm_is_chosen_without_routehub(self, monkeypatch):
        monkeypatch.delenv("SWARMS_LLM_BACKEND", raising=False)
        _with_installed(monkeypatch, "litellm")
        assert llm_backend.select_backend() == "litellm"

    def test_env_var_forces_litellm(self, monkeypatch):
        monkeypatch.setenv("SWARMS_LLM_BACKEND", " LiteLLM ")
        _with_installed(monkeypatch, "routehub", "litellm")
        assert llm_backend.select_backend() == "litellm"

    def test_unknown_backend_is_rejected(self, monkeypatch):
        monkeypatch.setenv("SWARMS_LLM_BACKEND", "openai")
        with pytest.raises(ValueError, match="routehub, litellm"):
            llm_backend.select_backend()

    def test_missing_backend_names_the_install_command(
        self, monkeypatch
    ):
        monkeypatch.setenv("SWARMS_LLM_BACKEND", "routehub")
        _with_installed(monkeypatch, "litellm")
        with pytest.raises(ImportError, match=r"swarms\[fast\]"):
            llm_backend.select_backend()


def test_import_swarms_skips_the_backends_and_requests():
    code = (
        "import sys, swarms; from swarms import Agent; "
        "print(*(m in sys.modules for m in ('litellm', 'routehub', 'requests')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split()[-3:] == ["False"] * 3


def test_litellm_telemetry_is_off_once_loaded(monkeypatch):
    litellm = importlib.import_module("litellm")
    monkeypatch.setattr(litellm, "telemetry", True)
    monkeypatch.setattr(llm_backend, "BACKEND", "litellm")
    monkeypatch.setattr(llm_backend, "_module", None)

    assert llm_backend.backend_module().telemetry is False


class TestOptionsPerCall:
    def _sent(self):
        llm = LiteLLM(
            model_name="gpt-5.4-mini", retries=5, drop_params=True
        )
        with patch(
            "swarms.utils.litellm_wrapper.completion",
            return_value=_response(),
        ) as fake:
            llm.run("hi")
        return fake.call_args.kwargs

    def test_routehub_gets_the_options_with_each_call(
        self, monkeypatch
    ):
        _use_backend(monkeypatch, "routehub")
        sent = self._sent()
        assert {name: sent[name] for name in BACKEND_OPTIONS} == {
            "set_verbose": False,
            "ssl_verify": False,
            "drop_params": True,
        }

    def test_litellm_keeps_them_as_module_settings(self, monkeypatch):
        _use_backend(monkeypatch, "litellm")

        sent = self._sent()

        assert not set(BACKEND_OPTIONS) & set(sent)

    @pytest.mark.parametrize("backend", ["litellm", "routehub"])
    def test_retries_travel_with_every_request(
        self, monkeypatch, backend
    ):
        """litellm clears its module-level count after the first retried call, so each request carries it."""
        _use_backend(monkeypatch, backend)
        assert self._sent()["num_retries"] == 5


class TestVisionCheck:
    def _llm(self, monkeypatch, backend, known_models, model):
        _use_backend(
            monkeypatch,
            backend,
            supports_vision=lambda model: False,
            model_list=known_models,
        )
        return LiteLLM(model_name=model)

    @pytest.mark.parametrize(
        "backend, known_models, model",
        [
            ("routehub", [], "lab/unlisted"),
            ("routehub", ["lab/text-only"], "lab/text-only"),
            ("litellm", [], "openrouter/openai/gpt-5.4-mini"),
        ],
    )
    def test_an_unconfirmed_model_warns_and_still_gets_the_image(
        self, monkeypatch, backend, known_models, model
    ):
        llm = self._llm(monkeypatch, backend, known_models, model)

        with patch("swarms.utils.litellm_wrapper.logger") as log:
            llm.check_if_model_supports_vision(img="photo.png")

        assert (
            "sending the image anyway" in log.warning.call_args[0][0]
        )

    def test_a_no_is_asked_again(self, monkeypatch):
        answers = iter([False, True])
        _use_backend(
            monkeypatch,
            "litellm",
            supports_vision=lambda model: next(answers),
        )
        llm = LiteLLM(model_name="lab/catalog-was-down")

        with patch("swarms.utils.litellm_wrapper.logger") as log:
            llm.check_if_model_supports_vision(img="photo.png")
            llm.check_if_model_supports_vision(img="photo.png")

        assert log.warning.call_count == 1


class TestUnknownModelWarning:
    def _warnings(self, monkeypatch, known_models):
        monkeypatch.setenv("SWARMS_STRICT_MODEL_CHECK", "true")
        _use_backend(
            monkeypatch,
            "routehub",
            model_list=known_models,
            get_max_tokens=lambda model: 1000,
        )
        agent = Agent(
            agent_name="Warn",
            model_name="lab/unlisted",
            max_tokens=100,
            context_length=1000,
            print_on=False,
            persistent_memory=False,
        )
        with patch("swarms.structs.agent.logger") as log:
            agent.reliability_check()
        return " ".join(
            call.args[0] for call in log.warning.call_args_list
        )

    def test_an_unreachable_catalog_is_not_reported(
        self, monkeypatch
    ):
        warnings = self._warnings(monkeypatch, [])
        assert "may not be supported" not in warnings

    def test_a_model_missing_from_the_catalog_is_reported(
        self, monkeypatch
    ):
        warnings = self._warnings(monkeypatch, ["lab/other"])
        assert "may not be supported" in warnings

    def test_building_an_agent_opens_no_connection(self, monkeypatch):
        routehub = pytest.importorskip("routehub")
        monkeypatch.delenv("SWARMS_STRICT_MODEL_CHECK", raising=False)
        _use_backend(monkeypatch, "routehub", _module=routehub)
        routehub.clear_model_cache()
        opened = []

        def guard(address, *args, **kwargs):
            opened.append(address)
            raise OSError("network is off in this test")

        monkeypatch.setattr(socket, "create_connection", guard)
        Agent(
            agent_name="Offline",
            model_name="gpt-5.4-mini",
            max_tokens=4096,
            context_length=128000,
            print_on=False,
            persistent_memory=False,
        )
        assert opened == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "backend, model_name",
    [
        ("litellm", "gpt-6.2-sol"),
        ("routehub", "gpt-6.2-sol"),
        ("routehub", "openai/responses/gpt-6.2-sol"),
    ],
)
def test_sol_tool_calls_reach_the_responses_api(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    model_name: str,
    is_async: bool,
) -> None:
    """Both backends make the call and RouteHub replays the reply."""

    class Answer(BaseModel):
        city: str

    call_id = f"{backend} {model_name} {is_async}"
    call = {"name": "search", "arguments": "{}"}
    said = {
        "type": "message",
        "id": "m",
        "role": "assistant",
        "status": "completed",
        "phase": "commentary",
        "content": [
            {"type": "output_text", "text": "ok", "annotations": []}
        ],
    }
    output = [
        {
            "type": "reasoning",
            "id": "rs",
            "summary": [],
            "encrypted_content": "sealed",
        },
        said,
        {"type": "function_call", "call_id": call_id, **call},
    ]
    reply = Response.model_construct(
        id="r",
        created_at=1,
        model="gpt-6.2-sol",
        output=[
            ResponseReasoningItem(**output[0]),
            ResponseOutputMessage(**said),
            ResponseFunctionToolCall(**output[2]),
        ],
    )
    reply.usage = reply.error = reply.incomplete_details = None
    requests = []

    prefix = "a" if is_async else ""
    chat, responses = f"{prefix}completion", f"{prefix}responses"

    def stub(name: str, result: Any) -> Mock:
        def send(**kwargs: Any) -> Any:
            requests.append({**kwargs, "method": name})
            return result

        kind = AsyncMock if is_async else Mock
        return kind(side_effect=send)

    library = SimpleNamespace(
        **{
            chat: stub(chat, _response()),
            responses: stub(responses, reply),
        }
    )
    _use_backend(monkeypatch, backend, _module=library)
    llm = LiteLLM(
        model_name=model_name,
        response_format=Answer,
        reasoning_effort="low",
        max_tokens=99,
        tools_list_dictionary=[
            {"type": "function", "function": {"name": "search"}}
        ],
    )

    def run(messages: list, **options: Any) -> Any:
        if is_async:
            return asyncio.run(llm.arun(messages=messages, **options))
        return llm.run(messages=messages, **options)

    user = {"role": "user", "content": "hi"}
    out = run([user])
    first = requests[0]
    assert first["tools"][0]["name"] == "search"
    if backend == "litellm":
        assert first["method"] == chat
        assert first["model"] == "openai/responses/gpt-6.2-sol"
        return
    assert first["method"] == responses
    assert first["model"] == "openai/gpt-6.2-sol"
    assert first["input"] == [user]
    assert first["max_output_tokens"] == 99
    assert first["reasoning"] == {"effort": "low"}
    assert first["store"] is False
    assert first["text"]["format"]["name"] == "Answer"
    assert first["tools"] == [
        {"type": "function", "name": "search", "strict": False}
    ]
    assert (out[0].id, out[0].function.name) == (call_id, "search")

    result = {
        "type": "function_call_output",
        "call_id": call_id,
        "output": "none",
    }
    # Agents store a call as a dict, and callers may pass the object.
    stored = {"id": call_id, "type": "function", "function": call}
    for turn in (stored, out[0]):
        history = [
            user,
            {"role": "assistant", "tool_calls": [turn]},
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": "none",
            },
        ]
        run(history)
        assert requests[-1]["input"] == [user, *output, result]

    # Another account gets the call without the kept reply.
    run(history, api_key="other")
    assert requests[-1]["input"] == [user, output[2], result]


@pytest.mark.parametrize(
    "options",
    [
        {"stream": True},
        {"extra_body": {"stream": True}},
        {"extra_body": {"background": True}},
        {"mock_response": ""},
        {"custom_llm_provider": "openai_like"},
        {"functions": [{"name": "search"}]},
        {"tools": [{"type": "custom", "custom": {"name": "c"}}]},
        {"messages": [{"role": "function", "content": "r"}]},
        {"messages": []},
    ],
)
def test_other_calls_stay_on_chat_completions(
    monkeypatch: pytest.MonkeyPatch, options: dict
) -> None:
    """Calls the converter doesn't cover pass through unchanged."""
    library = SimpleNamespace(completion=lambda **sent: sent)
    _use_backend(monkeypatch, "routehub", _module=library)
    call = {
        "model": "openai/responses/gpt-6.2-sol",
        "messages": [{"role": "user", "content": "hi"}],
        **options,
    }
    assert llm_backend.completion(**call) == call


def test_unfinished_responses_reply_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed reply raises instead of reading as an empty answer."""
    reply = Response.model_construct(status="failed", error=None)
    library = SimpleNamespace(
        completion=lambda **_: _response(),
        responses=lambda **_: reply,
    )
    _use_backend(monkeypatch, "routehub", _module=library)
    with pytest.raises(RuntimeError, match="failed"):
        llm_backend.completion(
            model="openai/responses/gpt-6.2-sol",
            messages=[{"role": "user", "content": "hi"}],
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
