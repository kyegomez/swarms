"""Choosing between RouteHub and litellm, and what changes with each.

Offline: model calls are stubbed, an installed or missing library is
simulated through importlib.util.find_spec, and backend names are replaced
in the module's namespace so nothing is fetched.
"""

import importlib
import importlib.util
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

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
        options = {
            name: sent[name]
            for name in BACKEND_OPTIONS
            if name in sent
        }
        assert options == {"set_verbose": False, "drop_params": True}

    def test_litellm_keeps_them_as_module_settings(self, monkeypatch):
        _use_backend(monkeypatch, "litellm")

        sent = self._sent()

        assert not set(BACKEND_OPTIONS) & set(sent)

    def test_litellm_verifies_tls_unless_told_otherwise(
        self, monkeypatch
    ):
        """A default client leaves another agent's CA bundle in place."""
        _use_backend(monkeypatch, "litellm")
        litellm = importlib.import_module("litellm")
        monkeypatch.setattr(litellm, "ssl_verify", True)

        LiteLLM()
        assert litellm.ssl_verify is True

        LiteLLM(ssl_verify="/corp-ca.pem")
        LiteLLM()
        assert litellm.ssl_verify == "/corp-ca.pem"

    def test_tool_summary_uses_the_agent_tls_setting(
        self, monkeypatch
    ):
        _use_backend(monkeypatch, "routehub")
        agent = Agent(
            model_name="gpt-5.4-mini",
            llm_args={"ssl_verify": "/corp-ca.pem"},
            print_on=False,
        )
        summary_llm = (
            agent.tool_manager.temp_llm_instance_for_tool_summary()
        )
        assert summary_llm.ssl_verify == "/corp-ca.pem"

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


def test_responses_calls_use_litellm_under_routehub(monkeypatch):
    routehub = SimpleNamespace(completion=lambda **_: "routehub")
    _use_backend(monkeypatch, "routehub", _module=routehub)
    monkeypatch.setattr("litellm.completion", lambda **_: "litellm")

    for model, library in (
        ("openai/responses/gpt-6.2-astra", "litellm"),
        ("gpt-5.4", "routehub"),
    ):
        assert llm_backend.completion(model=model) == library


def test_streamed_responses_calls_keep_their_tool_names():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator as Iterator,
    )

    llm_backend._fix_responses_stream()
    parse = Iterator(iter([]), sync_stream=True).chunk_parser

    def event(kind, **fields):
        return parse({"type": f"response.{kind}", **fields})

    for index, name in ((1, "read"), (2, "write")):
        item = {"type": "function_call", "call_id": "c", "name": name}
        added = event(
            "output_item.added", output_index=index, item=item
        )
        assert added["tool_use"]["index"] == index
        assert added["tool_use"]["function"]["name"] == name
        done = event(
            "output_item.done", output_index=index, item=item
        )
        assert done["is_finished"] is False

    assert event("completed", response={})["is_finished"] is True
    with pytest.raises(RuntimeError, match="overloaded"):
        event("failed", response={"error": "overloaded"})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
