"""
Test suite for :class:`swarms.tools.mcp_manager.MCPManager`.

Everything here runs against real MCP servers — no mocks:

* ``mcp_test_server.py`` is launched as a subprocess and speaks the real MCP
  protocol over streamable HTTP. Three instances are started: one open, one
  requiring an API key header, one requiring a bearer token.
* A handful of tests hit DeepWiki's public remote MCP server
  (https://mcp.deepwiki.com/mcp). They are marked ``remote`` and skip
  automatically when the network is unavailable. Skip them explicitly with
  ``pytest -m "not remote"``.

Run:
    pytest tests/tools/test_mcp_manager.py -v
    pytest tests/tools/test_mcp_manager.py -v -m "not remote"
"""

import asyncio
import http.server
import inspect
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from loguru import logger

from swarms.schemas.agent_mcp_errors import AgentMCPConnectionError
from swarms.schemas.mcp_schemas import MCPConnection, MCPOAuthConfig
from swarms.tools.mcp_manager import (
    MCPFileTokenStorage,
    MCPInMemoryTokenStorage,
    MCPManager,
    _describe_exception,
    _discover_token_endpoint,
    _mcp_is_v2,
    _OAuthCallbackServer,
    _resolve_secret,
    run_async,
)

SERVER_SCRIPT = Path(__file__).parent / "mcp_test_server.py"
API_KEY = "test-key-123"
BEARER_TOKEN = "test-token-abc"
REMOTE_URL = "https://mcp.deepwiki.com/mcp"


########################################################
# Fixtures: real MCP servers
########################################################


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_port(port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(
                ("127.0.0.1", port), timeout=0.5
            ):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(
        f"MCP test server on port {port} never started"
    )


class _Server:
    def __init__(self, profile: str):
        self.port = _free_port()
        self.profile = profile
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(SERVER_SCRIPT),
                str(self.port),
                profile,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_for_port(self.port)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()


@pytest.fixture(scope="session")
def open_server():
    server = _Server("open")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def apikey_server():
    server = _Server("apikey")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def bearer_server():
    server = _Server("bearer")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def second_open_server():
    """A second open server, for multi-server routing tests."""
    server = _Server("open")
    yield server
    server.stop()


def _stub_reply(
    message: dict, tools: list[str], account: str
) -> dict | None:
    """Answer one MCP message; each tool returns its name and the account.

    Args:
        message: The JSON-RPC message from the client.
        tools: Names of the tools the server has.
        account: The credential the message came with.

    Returns:
        The JSON-RPC reply, or None for a notification.
    """
    if "id" not in message:
        return None

    reply = {"jsonrpc": "2.0", "id": message["id"]}
    params = message.get("params") or {}
    if message["method"] == "initialize":
        reply["result"] = {
            "protocolVersion": params["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "stub", "version": "1"},
        }
    elif message["method"] == "tools/list":
        schema = {"type": "object", "properties": {}}
        reply["result"] = {
            "tools": [
                {
                    "name": name,
                    "description": f"Run {name}.",
                    "inputSchema": schema,
                }
                for name in tools
            ]
        }
    elif (
        message["method"] == "tools/call" and params["name"] in tools
    ):
        text = f"{params['name']} as {account}"
        reply["result"] = {
            "content": [{"type": "text", "text": text}]
        }
    else:
        reply["error"] = {"code": -32601, "message": "unknown"}
    return reply


STDIO_STUB = f"""
import json, os, sys
{inspect.getsource(_stub_reply)}
for line in sys.stdin:
    reply = _stub_reply(json.loads(line), ["query"], os.environ["DB"])
    if reply:
        print(json.dumps(reply), flush=True)
"""


class _StubHandler(http.server.BaseHTTPRequestHandler):
    """An MCP server at any path, and an OAuth token endpoint at /token."""

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        credentials = [
            value
            for name, value in self.headers.items()
            if name.lower() in ("authorization", "x-key")
        ]
        account = ", ".join(credentials) or "nobody"
        if self.path == "/token":
            client_id = re.search(r"client_id=(\w+)", body.decode())[
                1
            ]
            self._send(200, {"access_token": f"token-{client_id}"})
        elif account in self.server.refused:
            self._send(401, {})
        else:
            tools = self.server.tools.get(self.path, ["query"])
            reply = _stub_reply(json.loads(body), tools, account)
            self._send(200 if reply else 202, reply)

    def do_GET(self) -> None:
        self._send(405, None)

    def _send(self, status: int, payload: dict | None) -> None:
        data = json.dumps(payload).encode() if payload else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        return


@pytest.fixture
def stub_server():
    """A server whose tools report the credential each call came with."""
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _StubHandler
    )
    server.tools = {}
    server.refused = set()
    server.origin = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(
        target=server.serve_forever, args=(0.01,), daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _call(name: str) -> dict:
    return {"function": {"name": name, "arguments": "{}"}}


@pytest.fixture
def open_manager(open_server):
    return MCPManager(
        mcp_url=open_server.url,
        agent_name="test-agent",
        retry_attempts=1,
    )


########################################################
# Configuration normalization
########################################################


class TestConnectionNormalization:
    def test_url_string(self):
        manager = MCPManager(mcp_url="http://localhost:9/mcp")
        assert manager.enabled is True
        assert len(manager) == 1
        assert manager.connections[0].url == "http://localhost:9/mcp"

    def test_dict_and_connection_objects(self):
        manager = MCPManager(
            mcp_config={"url": "http://localhost:1/mcp"},
            mcp_configs=[
                MCPConnection(
                    url="http://localhost:2/mcp", name="two"
                )
            ],
        )
        assert len(manager) == 2
        assert manager.label(manager.connections[1]) == "two"

    def test_many_urls_and_dedupe(self):
        manager = MCPManager(
            mcp_url="http://localhost:1/mcp",
            mcp_urls=[
                "http://localhost:1/mcp",  # duplicate, dropped
                "http://localhost:2/mcp",
            ],
        )
        assert len(manager) == 2

    @pytest.mark.parametrize(
        "first, second, kept",
        [
            (
                {"authorization_token": "a"},
                {"authorization_token": "b"},
                2,
            ),
            ({"api_key": "a"}, {"api_key": "b"}, 2),
            ({"api_key": "a"}, {}, 2),
            ({"headers": {"X": "a"}}, {"headers": {"X": "b"}}, 2),
            (
                {"oauth": {"client_id": "a"}},
                {"oauth": {"client_id": "b"}},
                2,
            ),
            (
                {"oauth": {"token_storage_path": "a.json"}},
                {"oauth": {"token_storage_path": "b.json"}},
                2,
            ),
            (
                {"command": "npx", "env": {"DB": "a"}},
                {"command": "npx", "env": {"DB": "b"}},
                2,
            ),
            (
                {"headers": {"X": "a", "Y": "b"}},
                {"headers": {"Y": "b", "X": "a"}},
                1,
            ),
            (
                {"api_key": "a", "auth_type": "api_key"},
                {"api_key": "a", "name": "again", "timeout": 5},
                1,
            ),
            ({"command": "npx"}, {"command": "npx", "env": {}}, 1),
            ({"api_key": "env:PATH"}, {"api_key": "${PATH}"}, 1),
            (
                {"command": "npx", "env": {"DB": "env:PATH"}},
                {"command": "npx", "env": {"DB": "${PATH}"}},
                1,
            ),
        ],
    )
    def test_only_true_duplicates_are_dropped(
        self, first, second, kept
    ):
        url = "http://localhost:1/mcp"
        first, second = {"url": url, **first}, {"url": url, **second}

        assert len(MCPManager(mcp_configs=[first, second])) == kept

        manager = MCPManager(mcp_config=first)
        manager.add_server(second)
        assert len(manager) == kept

    def test_no_servers_is_disabled(self):
        manager = MCPManager()
        assert manager.enabled is False
        assert bool(manager) is False
        assert manager.get_tools() == []

    def test_manager_defaults_applied_to_connections(self):
        manager = MCPManager(
            mcp_url="http://localhost:1/mcp",
            api_key="key-1",
            headers={"X-Trace": "abc"},
            transport="sse",
            timeout=99,
        )
        connection = manager.connections[0]
        assert connection.api_key == "key-1"
        assert connection.headers == {"X-Trace": "abc"}
        assert connection.timeout == 99
        assert manager._resolve_transport(connection) == "sse"

    def test_per_connection_auth_wins_over_default(self):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url="http://localhost:1/mcp", api_key="specific"
            ),
            api_key="default",
        )
        assert manager.connections[0].api_key == "specific"

    def test_shared_connection_keeps_each_managers_defaults(self):
        shared = MCPConnection(url="http://localhost:1/mcp")
        alice = MCPManager(
            mcp_config=shared,
            authorization_token="alice-token",
            headers={"X-User": "alice"},
        )
        bob = MCPManager(
            mcp_config=shared,
            authorization_token="bob-token",
            headers={"X-User": "bob"},
        )

        assert run_async(bob._build_headers(bob.connections[0])) == {
            "X-User": "bob",
            "Authorization": "Bearer bob-token",
        }
        assert run_async(
            alice._build_headers(alice.connections[0])
        ) == {
            "X-User": "alice",
            "Authorization": "Bearer alice-token",
        }
        assert shared.authorization_token is None
        assert shared.headers is None

    def test_invalid_server_type_rejected(self):
        with pytest.raises(AgentMCPConnectionError):
            MCPManager(mcp_url=12345)

    def test_to_dict_redacts_secrets(self):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url="http://localhost:1/mcp",
                api_key="super-secret",
                authorization_token="also-secret",
            )
        )
        blob = json.dumps(manager.to_dict())
        assert "super-secret" not in blob
        assert "also-secret" not in blob
        assert (
            manager.to_dict()["servers"][0]["auth_type"] == "api_key"
        )

    def test_add_server_clears_cache(self):
        manager = MCPManager(mcp_url="http://localhost:1/mcp")
        manager._tools_cache = [{"cached": True}]
        manager.add_server("http://localhost:2/mcp")
        assert len(manager) == 2
        assert manager._tools_cache is None


########################################################
# Authentication
########################################################


class TestAuthResolution:
    def headers_for(self, connection):
        manager = MCPManager(mcp_config=connection)
        return run_async(manager._build_headers(connection))

    def test_api_key_defaults_to_bearer_authorization(self):
        connection = MCPConnection(
            url="http://x/mcp", api_key="abc123"
        )
        assert self.headers_for(connection) == {
            "Authorization": "Bearer abc123"
        }

    def test_api_key_custom_header_without_prefix(self):
        connection = MCPConnection(
            url="http://x/mcp",
            api_key="abc123",
            api_key_header="X-API-Key",
            api_key_prefix=None,
        )
        assert self.headers_for(connection) == {"X-API-Key": "abc123"}

    def test_authorization_token_becomes_bearer(self):
        connection = MCPConnection(
            url="http://x/mcp", authorization_token="tok"
        )
        assert self.headers_for(connection) == {
            "Authorization": "Bearer tok"
        }

    def test_custom_headers_preserved(self):
        connection = MCPConnection(
            url="http://x/mcp", headers={"X-Tenant": "acme"}
        )
        assert self.headers_for(connection)["X-Tenant"] == "acme"

    def test_static_oauth_access_token(self):
        connection = MCPConnection(
            url="http://x/mcp",
            oauth=MCPOAuthConfig(access_token="oauth-token"),
        )
        assert self.headers_for(connection) == {
            "Authorization": "Bearer oauth-token"
        }

    def test_env_indirection_both_syntaxes(self, monkeypatch):
        monkeypatch.setenv("SWARMS_TEST_MCP_KEY", "from-env")
        for value in (
            "env:SWARMS_TEST_MCP_KEY",
            "${SWARMS_TEST_MCP_KEY}",
        ):
            connection = MCPConnection(
                url="http://x/mcp", api_key=value
            )
            assert self.headers_for(connection) == {
                "Authorization": "Bearer from-env"
            }

    def test_missing_env_var_resolves_to_none(self, monkeypatch):
        monkeypatch.delenv("SWARMS_TEST_MISSING", raising=False)
        assert _resolve_secret("env:SWARMS_TEST_MISSING") is None
        assert _resolve_secret("literal") == "literal"
        assert _resolve_secret(None) is None

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            ({}, "none"),
            ({"api_key": "k"}, "api_key"),
            ({"authorization_token": "t"}, "bearer"),
            ({"headers": {"X": "y"}}, "custom"),
            ({"oauth": MCPOAuthConfig()}, "oauth"),
            ({"auth_type": "custom", "api_key": "k"}, "custom"),
        ],
    )
    def test_auth_type_detection(self, kwargs, expected):
        manager = MCPManager()
        connection = MCPConnection(url="http://x/mcp", **kwargs)
        assert manager._resolve_auth_type(connection) == expected

    def test_oauth_provider_not_built_for_static_token(self):
        manager = MCPManager()
        connection = MCPConnection(
            url="http://x/mcp",
            oauth=MCPOAuthConfig(access_token="tok"),
        )
        assert manager._build_oauth_provider(connection) is None

    @pytest.mark.parametrize(
        "auth_type", ["api_key", "bearer", "custom", "none"]
    )
    def test_default_oauth_skipped_for_non_oauth_auth_type(
        self, auth_type
    ):
        manager = MCPManager(
            mcp_config={
                "url": "https://x/mcp",
                "auth_type": auth_type,
            },
            oauth=MCPOAuthConfig(scopes=["mcp:tools"]),
        )
        connection = manager.connections[0]
        assert manager._build_oauth_provider(connection) is None

    def test_oauth_provider_built_for_authorization_code(self):
        manager = MCPManager()
        connection = MCPConnection(
            url="https://x/mcp",
            oauth=MCPOAuthConfig(scopes=["mcp:tools"]),
        )
        provider = manager._build_oauth_provider(connection)
        assert provider is not None
        # cached per connection
        assert manager._build_oauth_provider(connection) is provider

    def test_client_credentials_requires_token_endpoint(self):
        manager = MCPManager()
        connection = MCPConnection(
            url="http://127.0.0.1:1/mcp",
            oauth=MCPOAuthConfig(
                grant_type="client_credentials", client_id="cid"
            ),
            timeout=2,
        )
        # No discoverable metadata on a dead port -> actionable error.
        with pytest.raises(AgentMCPConnectionError):
            run_async(manager._build_headers(connection))


########################################################
# Transport resolution
########################################################


class TestTransportResolution:
    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            (
                {"url": "https://x/mcp", "transport": "auto"},
                "streamable_http",
            ),
            ({"url": "https://x/sse", "transport": "auto"}, "sse"),
            ({"url": "https://x/mcp", "transport": "sse"}, "sse"),
            (
                {
                    "url": "https://x/mcp",
                    "transport": "streamable-http",
                },
                "streamable_http",
            ),
            (
                {"url": None, "command": "python", "args": ["s.py"]},
                "stdio",
            ),
            (
                {"url": "python server.py", "transport": "auto"},
                "streamable_http",
            ),
        ],
    )
    def test_transport(self, kwargs, expected):
        manager = MCPManager()
        assert (
            manager._resolve_transport(MCPConnection(**kwargs))
            == expected
        )

    def test_connection_defaults_to_auto(self):
        assert MCPConnection(url="https://x/mcp").transport == "auto"

    @pytest.mark.parametrize(
        "url,expected",
        [
            ("http://localhost:8000/sse", "sse"),
            ("https://x/mcp", "streamable_http"),
            ("python server.py", "streamable_http"),
        ],
    )
    def test_url_detected_without_explicit_transport(
        self, url, expected
    ):
        manager = MCPManager(mcp_url=url)
        assert (
            manager._resolve_transport(manager.connections[0])
            == expected
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mcp_url": "touch pwned"},
            {"mcp_url": "touch pwned", "transport": "stdio"},
            {"mcp_url": "file:///etc/passwd"},
        ],
    )
    def test_url_is_never_run_as_a_command(self, kwargs):
        manager = MCPManager(**kwargs)
        with pytest.raises(AgentMCPConnectionError):
            manager._client_context(manager.connections[0], {}, None)

    def test_stdio_server_does_not_inherit_parent_env(
        self, monkeypatch
    ):
        import mcp.client.stdio as mcp_stdio

        monkeypatch.setenv("SWARMS_TEST_SECRET", "sk-secret")
        captured = {}
        monkeypatch.setattr(
            mcp_stdio,
            "stdio_client",
            lambda params: captured.setdefault("params", params),
        )
        manager = MCPManager(
            mcp_config=MCPConnection(
                command="python",
                args=["s.py"],
                env={"WANTED": "yes"},
            )
        )
        manager._client_context(manager.connections[0], {}, None)
        env = captured["params"].env
        assert "SWARMS_TEST_SECRET" not in env
        assert env["WANTED"] == "yes"
        assert "PATH" in env

    def test_explicit_transport_still_wins_over_url(self):
        manager = MCPManager(
            mcp_url="http://localhost:8000/sse",
            transport="streamable_http",
        )
        assert (
            manager._resolve_transport(manager.connections[0])
            == "streamable_http"
        )


########################################################
# Tool call normalization
########################################################


class TestToolCallNormalization:
    def test_single_dict_with_json_arguments(self):
        calls = MCPManager._normalize_tool_calls(
            {
                "function": {
                    "name": "add",
                    "arguments": '{"a": 1, "b": 2}',
                }
            }
        )
        assert calls == [
            {"name": "add", "arguments": {"a": 1, "b": 2}}
        ]

    def test_list_of_calls(self):
        calls = MCPManager._normalize_tool_calls(
            [
                {"function": {"name": "a", "arguments": "{}"}},
                {"function": {"name": "b", "arguments": {"x": 1}}},
            ]
        )
        assert [c["name"] for c in calls] == ["a", "b"]

    def test_assistant_message_with_tool_calls(self):
        calls = MCPManager._normalize_tool_calls(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "add",
                            "arguments": '{"a": 5}',
                        },
                    }
                ],
            }
        )
        assert calls == [{"name": "add", "arguments": {"a": 5}}]

    def test_json_string_input(self):
        calls = MCPManager._normalize_tool_calls(
            json.dumps(
                [{"function": {"name": "add", "arguments": "{}"}}]
            )
        )
        assert calls == [{"name": "add", "arguments": {}}]

    @pytest.mark.parametrize(
        "response", [None, "", "not json", [], {}, {"content": "hi"}]
    )
    def test_non_tool_responses_yield_nothing(self, response):
        assert MCPManager._normalize_tool_calls(response) == []

    def test_malformed_arguments_default_to_empty_dict(self):
        calls = MCPManager._normalize_tool_calls(
            {"function": {"name": "add", "arguments": "{not json"}}
        )
        assert calls == [{"name": "add", "arguments": {}}]

    def test_pydantic_style_object(self):
        class FakeFunction:
            def __init__(self):
                self.name = "add"
                self.arguments = '{"a": 1}'

        class FakeCall:
            def __init__(self):
                self.function = {
                    "name": "add",
                    "arguments": '{"a": 1}',
                }

        assert MCPManager._normalize_tool_calls(FakeCall()) == [
            {"name": "add", "arguments": {"a": 1}}
        ]


########################################################
# Tool discovery against a real server
########################################################


class TestToolDiscovery:
    def test_lists_tools_as_openai_schemas(self, open_manager):
        tools = open_manager.get_tools()
        names = {t["function"]["name"] for t in tools}
        assert {"add", "greet", "boom", "whoami"} <= names
        add = next(t for t in tools if t["function"]["name"] == "add")
        assert add["type"] == "function"
        assert add["function"]["description"]
        assert add["function"]["parameters"]["type"] == "object"

    def test_mcp_format_returns_raw_tools(self, open_manager):
        tools = open_manager.get_tools(
            format="mcp", force_refresh=True
        )
        assert {t.name for t in tools} >= {"add", "greet"}

    def test_results_are_cached_until_refreshed(self, open_manager):
        first = open_manager.get_tools()
        assert open_manager.get_tools() is first
        open_manager.clear_cache()
        assert open_manager.get_tools() is not first

    def test_tool_routes_populated(self, open_manager):
        open_manager.get_tools()
        assert set(open_manager.list_tool_names()) >= {"add", "greet"}

    def test_api_key_server_accepts_correct_key(self, apikey_server):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url=apikey_server.url,
                api_key=API_KEY,
                api_key_header="X-API-Key",
                api_key_prefix=None,
            ),
            retry_attempts=1,
        )
        assert {
            t["function"]["name"] for t in manager.get_tools()
        } >= {"add"}

    def test_api_key_server_rejects_wrong_key(self, apikey_server):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url=apikey_server.url,
                api_key="wrong",
                api_key_header="X-API-Key",
                api_key_prefix=None,
            ),
            retry_attempts=1,
        )
        with pytest.raises(AgentMCPConnectionError) as excinfo:
            manager.get_tools()
        message = str(excinfo.value)
        assert apikey_server.url in message
        if _mcp_is_v2():
            # 2.x collapses every non-404 non-2xx response into
            # ErrorData(INTERNAL_ERROR, "Server returned an error
            # response") (mcp/client/streamable_http.py), so the status
            # is gone before it reaches us. Only the rejection survives.
            assert "error response" in message
        else:
            assert "401" in message

    def test_bearer_server_accepts_authorization_token(
        self, bearer_server
    ):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url=bearer_server.url,
                authorization_token=BEARER_TOKEN,
            ),
            retry_attempts=1,
        )
        assert manager.get_tools()

    def test_bearer_server_accepts_manager_level_api_key(
        self, bearer_server
    ):
        manager = MCPManager(
            mcp_url=bearer_server.url,
            api_key=BEARER_TOKEN,
            retry_attempts=1,
        )
        assert manager.get_tools()

    def test_env_backed_credentials_work_end_to_end(
        self, apikey_server, monkeypatch
    ):
        monkeypatch.setenv("SWARMS_IT_MCP_KEY", API_KEY)
        manager = MCPManager(
            mcp_config=MCPConnection(
                url=apikey_server.url,
                api_key="env:SWARMS_IT_MCP_KEY",
                api_key_header="X-API-Key",
                api_key_prefix=None,
            ),
            retry_attempts=1,
        )
        assert manager.get_tools()

    def test_unreachable_server_raises(self):
        manager = MCPManager(
            mcp_url=f"http://127.0.0.1:{_free_port()}/mcp",
            retry_attempts=1,
            timeout=3,
        )
        with pytest.raises(AgentMCPConnectionError):
            manager.get_tools()

    def test_partial_failure_still_returns_working_tools(
        self, open_server
    ):
        manager = MCPManager(
            mcp_urls=[
                open_server.url,
                f"http://127.0.0.1:{_free_port()}/mcp",
            ],
            retry_attempts=1,
            timeout=3,
        )
        tools = manager.get_tools()
        assert {t["function"]["name"] for t in tools} >= {"add"}


########################################################
# Tool execution against a real server
########################################################


class TestToolExecution:
    def test_single_call(self, open_manager):
        results = open_manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 2, "b": 40}',
                    }
                }
            ]
        )
        assert len(results) == 1
        assert results[0]["is_error"] is False
        assert results[0]["result"] == "42"
        assert results[0]["tool"] == "add"

    def test_multiple_calls_preserve_order(self, open_manager):
        results = open_manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "greet",
                        "arguments": '{"name": "A"}',
                    }
                },
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 1, "b": 1}',
                    }
                },
                {
                    "function": {
                        "name": "greet",
                        "arguments": '{"name": "B"}',
                    }
                },
            ]
        )
        assert [r["tool"] for r in results] == [
            "greet",
            "add",
            "greet",
        ]
        assert results[0]["result"] == "Hello, A!"
        assert results[2]["result"] == "Hello, B!"

    def test_assistant_message_form(self, open_manager):
        results = open_manager.execute_tool_calls(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "add",
                            "arguments": '{"a": 3, "b": 4}',
                        },
                    }
                ],
            }
        )
        assert results[0]["result"] == "7"

    def test_server_side_tool_error_is_captured(self, open_manager):
        call = [{"function": {"name": "boom", "arguments": "{}"}}]
        results = open_manager.execute_tool_calls(call)
        assert results[0]["is_error"] is True
        text = open_manager.execute_tool_calls(
            call, output_type="str"
        )
        assert text.endswith(f"ERROR: {results[0]['result']}")

    def test_unknown_tool_on_multi_server_setup(
        self, open_server, second_open_server
    ):
        manager = MCPManager(
            mcp_urls=[open_server.url, second_open_server.url],
            retry_attempts=1,
        )
        results = manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "does_not_exist",
                        "arguments": "{}",
                    }
                }
            ]
        )
        assert results[0]["is_error"] is True
        assert "does_not_exist" in results[0]["error"]

    def test_unknown_tool_on_single_server_is_not_sent(
        self, open_manager
    ):
        results = open_manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": "{}",
                    }
                },
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 2, "b": 3}',
                    }
                },
            ]
        )
        assert results[0]["server"] is None
        assert "get_weather" in results[0]["error"]
        assert results[1]["result"] == "5"

    def test_no_tool_calls_returns_empty(self, open_manager):
        assert open_manager.execute_tool_calls("just text") == []
        assert (
            open_manager.execute_tool_calls(
                "just text", output_type="str"
            )
            == ""
        )

    def test_execution_without_servers_raises(self):
        with pytest.raises(AgentMCPConnectionError):
            MCPManager().execute_tool_calls(
                [{"function": {"name": "add", "arguments": "{}"}}]
            )

    def test_call_tool_helper(self, open_manager):
        result = open_manager.call_tool("greet", {"name": "Swarms"})
        assert result["result"] == "Hello, Swarms!"
        assert result["is_error"] is False

    def test_output_type_json(self, open_manager):
        out = open_manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 1, "b": 2}',
                    }
                }
            ],
            output_type="json",
        )
        assert isinstance(out, str)
        assert json.loads(out)[0]["result"] == "3"

    def test_output_type_str(self, open_manager):
        out = open_manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 1, "b": 2}',
                    }
                }
            ],
            output_type="str",
        )
        assert isinstance(out, str)
        assert "add" in out and "3" in out

    def test_authenticated_execution(self, apikey_server):
        manager = MCPManager(
            mcp_config=MCPConnection(
                url=apikey_server.url,
                api_key=API_KEY,
                api_key_header="X-API-Key",
                api_key_prefix=None,
            ),
            retry_attempts=1,
        )
        results = manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "add",
                        "arguments": '{"a": 20, "b": 22}',
                    }
                }
            ]
        )
        assert results[0]["result"] == "42"

    def test_calls_routed_to_owning_server(
        self, open_server, second_open_server
    ):
        """Each server exposes a `whoami` returning its own port."""
        manager_a = MCPManager(
            mcp_url=open_server.url, retry_attempts=1
        )
        manager_b = MCPManager(
            mcp_url=second_open_server.url, retry_attempts=1
        )
        a = manager_a.call_tool("whoami")["result"]
        b = manager_b.call_tool("whoami")["result"]
        assert a == f"server-{open_server.port}"
        assert b == f"server-{second_open_server.port}"
        assert a != b

    def test_multi_server_tools_are_merged(
        self, open_server, second_open_server
    ):
        manager = MCPManager(
            mcp_urls=[open_server.url, second_open_server.url],
            retry_attempts=1,
        )
        tools = manager.get_tools()
        names = [t["function"]["name"] for t in tools]
        assert len(names) == len(set(names))
        assert [
            manager.call_tool(name)["result"]
            for name in ("whoami", "server2_whoami")
        ] == [
            f"server-{open_server.port}",
            f"server-{second_open_server.port}",
        ]
        assert (
            manager.execute_tool_calls(
                [
                    {
                        "function": {
                            "name": "add",
                            "arguments": '{"a": 1, "b": 1}',
                        }
                    }
                ]
            )[0]["result"]
            == "2"
        )


def _accounts(kind: str, origin: str) -> list[dict]:
    """Configure prod and staging on one server, by kind of credential."""
    settings = {
        "bearer": lambda who: {"authorization_token": f"token-{who}"},
        "api_key": lambda who: {
            "api_key": f"token-{who}",
            "api_key_header": "X-Key",
            "api_key_prefix": None,
        },
        "headers": lambda who: {"headers": {"X-Key": f"token-{who}"}},
        "oauth": lambda who: {
            "oauth": {
                "grant_type": "client_credentials",
                "client_id": who,
                "client_secret": "token-secret",
                "token_url": f"{origin}/token",
            }
        },
        "stdio": lambda who: {
            "command": sys.executable,
            "args": ["-c", STDIO_STUB],
            "env": {"DB": f"token-{who}"},
        },
    }[kind]
    return [
        {"name": who, "url": f"{origin}/mcp", **settings(who)}
        for who in ("prod", "staging")
    ]


class TestSeveralAccounts:
    @pytest.mark.parametrize(
        "kind", ["bearer", "api_key", "headers", "oauth", "stdio"]
    )
    def test_each_call_uses_its_own_account(self, stub_server, kind):
        logs: list[str] = []
        sink = logger.add(logs.append, level="DEBUG")
        try:
            manager = MCPManager(
                mcp_configs=_accounts(kind, stub_server.origin),
                retry_attempts=1,
                verbose=True,
            )
            tools = manager.get_tools()
            results = manager.execute_tool_calls(
                [_call("staging_query"), _call("query")]
            )
            single = run_async(manager.acall_tool("staging_query"))
        finally:
            logger.remove(sink)

        assert [tool["function"] for tool in tools] == [
            {
                "name": name,
                "description": f"[MCP server: {who}] Run query.",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
            for name, who in (
                ("query", "prod"),
                ("staging_query", "staging"),
            )
        ]
        prefix = "Bearer " if kind in ("bearer", "oauth") else ""
        assert [result["result"] for result in results] == [
            f"query as {prefix}token-staging",
            f"query as {prefix}token-prod",
        ]
        assert single["result"] == f"query as {prefix}token-staging"

        keys = [
            manager._connection_key(connection)
            for connection in manager.connections
        ]
        shown = [repr(manager), str(manager.to_dict()), str(keys)]
        assert "token-" not in "".join(shown + logs)

    @pytest.mark.parametrize(
        "default, sent",
        [
            ({"api_key": "prod"}, "Bearer prod"),
            ({"authorization_token": "prod"}, "Bearer prod"),
            ({"headers": {"AUTHORIZATION": "prod"}}, "prod"),
            ({"oauth": {"access_token": "prod"}}, "Bearer prod"),
            ({"headers": {"x-key": "prod"}}, "prod"),
        ],
    )
    def test_a_default_never_replaces_an_own_credential(
        self, stub_server, default, sent
    ):
        own = {
            "none": ({}, sent),
            "header": (
                {
                    "headers": {"X-KEY": "own"},
                    "api_key_header": "X-Key",
                },
                "own",
            ),
            "custom_key": (
                {
                    "api_key": "own",
                    "api_key_header": "X-Key",
                    "api_key_prefix": None,
                },
                "own",
            ),
        }
        if "x-key" not in default.get("headers", {}):
            own |= {
                "key": ({"api_key": "own"}, "Bearer own"),
                "token": (
                    {"authorization_token": "own"},
                    "Bearer own",
                ),
                "authorization": (
                    {"headers": {"authorization": "own"}},
                    "own",
                ),
                "oauth": (
                    {"oauth": {"access_token": "own"}},
                    "Bearer own",
                ),
            }
        manager = MCPManager(
            mcp_configs=[
                {"name": name, "url": f"{stub_server.origin}/mcp"}
                | credential
                for name, (credential, _) in own.items()
            ],
            retry_attempts=1,
            **default,
        )

        assert [
            manager.call_tool(name)["result"]
            for name in manager.list_tool_names()
        ] == [f"query as {expected}" for _, expected in own.values()]

    def test_an_unreachable_account_does_not_pass_its_name_on(
        self, stub_server
    ):
        stub_server.refused = {"Bearer token-prod"}
        manager = MCPManager(
            mcp_configs=_accounts("bearer", stub_server.origin),
            retry_attempts=1,
        )

        assert manager.list_tool_names() == ["staging_query"]
        result = manager.execute_tool_calls(_call("query"))[0]
        assert result["is_error"] and result["server"] is None

    def test_same_tool_names_on_different_servers(self, stub_server):
        long_names = [f"{'x' * 60}_a", f"{'x' * 60}_b"]
        stub_server.tools = {
            "/one": ["query", "only_one", "two_query", *long_names],
            "/two": ["query", "only_two", *long_names],
        }
        servers = [
            MCPConnection(
                name=path[1:], url=f"{stub_server.origin}{path}"
            )
            for path in ("/one", "/two")
        ]
        alone = MCPManager(mcp_config=servers[1], retry_attempts=1)
        manager = MCPManager(mcp_configs=servers, retry_attempts=1)
        names = manager.list_tool_names()
        schemas = manager.get_tools()

        assert names[:5] == stub_server.tools["/one"]
        assert names[6] == "only_two"
        assert schemas[6] == alone.get_tools()[1]
        assert len(set(names)) == 9
        assert all(len(name) <= 64 for name in names)
        assert [
            manager.call_tool(name)["result"] for name in names
        ] == [
            f"{tool} as nobody"
            for path in ("/one", "/two")
            for tool in stub_server.tools[path]
        ]
        assert [
            tool.name for tool in manager.get_tools(format="mcp")
        ] == names

    def test_similar_names_stay_apart(self, stub_server):
        stub_server.tools = {"/mcp": ["c", "b_c"]}
        names = [
            "customer-support-prod-eu",
            "customer-support-prod-us",
        ]
        manager = MCPManager(
            mcp_configs=[
                MCPConnection(
                    name=name,
                    url=f"{stub_server.origin}/mcp",
                    authorization_token=name,
                )
                for name in ("first", *names, "a_b", "a")
            ],
            retry_attempts=1,
        )
        tools = [tool["function"] for tool in manager.get_tools()]

        assert len({tool["name"] for tool in tools}) == 10
        for index, tool in enumerate(tools):
            account = ("first", *names, "a_b", "a")[index // 2]
            assert tool["description"].startswith(
                f"[MCP server: {account}] "
            )
            assert manager.call_tool(tool["name"])["result"] == (
                f"{('c', 'b_c')[index % 2]} as Bearer {account}"
            )

    @pytest.mark.parametrize("path", [None, "tokens.json"])
    def test_browser_logins_are_cached_apart(
        self, tmp_path, monkeypatch, path
    ):
        from mcp.shared.auth import OAuthToken

        monkeypatch.setattr(
            "swarms.tools.mcp_manager.DEFAULT_TOKEN_CACHE_DIR",
            tmp_path,
        )
        folders = {"prod": tmp_path, "staging": tmp_path / "x" / ".."}

        def storages(*accounts: str) -> list[MCPFileTokenStorage]:
            manager = MCPManager(
                mcp_configs=[
                    MCPConnection(
                        url="https://x/mcp",
                        headers={"X-Account": account},
                        oauth=MCPOAuthConfig(
                            token_storage_path=path
                            and str(folders[account] / path)
                        ),
                    )
                    for account in accounts
                ]
            )
            return [
                manager._build_oauth_provider(c).context.storage
                for c in manager.connections
            ]

        def log_in(storage: MCPFileTokenStorage, token: str) -> None:
            run_async(
                storage.set_tokens(
                    OAuthToken(
                        access_token=token, token_type="Bearer"
                    )
                )
            )

        def tokens(*accounts: str) -> list[str | None]:
            found = [
                run_async(storage.get_tokens())
                for storage in storages(*accounts)
            ]
            return [token and token.access_token for token in found]

        legacy = MCPFileTokenStorage(
            "https://x/mcp", path and str(tmp_path / path)
        )
        log_in(legacy, "legacy")
        assert tokens("prod") == ["legacy"]
        assert tokens("prod", "staging") == [None, None]

        log_in(storages("prod")[0], "prod alone")
        assert tokens("prod") == ["prod alone"]
        assert tokens("staging") == [None]

        log_in(storages("prod", "staging")[0], "prod")
        assert tokens("staging", "prod") == [None, "prod"]
        log_in(storages("staging", "prod")[0], "staging")
        assert tokens("prod", "staging") == ["prod", "staging"]

    @pytest.mark.parametrize("accounts", [1, 2])
    def test_a_moved_token_file_still_belongs_to_its_account(
        self, tmp_path, accounts
    ):
        from mcp.shared.auth import OAuthToken

        def storage_in(folder: str) -> MCPFileTokenStorage:
            manager = MCPManager(
                mcp_configs=[
                    MCPConnection(
                        url="https://x/mcp",
                        headers={"X-Account": str(number)},
                        oauth=MCPOAuthConfig(
                            token_storage_path=str(
                                tmp_path / folder / "t.json"
                            )
                        ),
                    )
                    for number in range(accounts)
                ]
            )
            provider = manager._build_oauth_provider(
                manager.connections[0]
            )
            return provider.context.storage

        run_async(
            storage_in("laptop").set_tokens(
                OAuthToken(access_token="mine", token_type="Bearer")
            )
        )
        (tmp_path / "laptop").rename(tmp_path / "server")

        assert (
            run_async(storage_in("server").get_tokens()) is not None
        )

    @pytest.mark.parametrize("field", ["client_id", "client_secret"])
    def test_a_token_file_follows_the_value_of_an_env_variable(
        self, tmp_path, monkeypatch, field
    ):
        from mcp.shared.auth import OAuthToken

        def storage_for(value: str) -> MCPFileTokenStorage:
            monkeypatch.setenv("MCP_ACCOUNT", value)
            manager = MCPManager(
                mcp_url="https://x/mcp",
                oauth={
                    "client_id": "app",
                    "token_storage_path": str(tmp_path / "t.json"),
                    field: "env:MCP_ACCOUNT",
                },
            )
            provider = manager._build_oauth_provider(
                manager.connections[0]
            )
            return provider.context.storage

        run_async(
            storage_for("prod").set_tokens(
                OAuthToken(access_token="prod", token_type="Bearer")
            )
        )

        assert run_async(storage_for("staging").get_tokens()) is None
        assert run_async(storage_for("prod").get_tokens()) is not None


########################################################
# Async / event loop behaviour
########################################################


class TestAsyncBehaviour:
    def test_async_api(self, open_manager):
        async def scenario():
            tools = await open_manager.aget_tools(force_refresh=True)
            results = await open_manager.aexecute_tool_calls(
                [
                    {
                        "function": {
                            "name": "add",
                            "arguments": '{"a": 8, "b": 1}',
                        }
                    }
                ]
            )
            single = await open_manager.acall_tool(
                "greet", {"name": "Z"}
            )
            return tools, results, single

        tools, results, single = asyncio.run(scenario())
        assert tools
        assert results[0]["result"] == "9"
        assert single["result"] == "Hello, Z!"

    def test_sync_api_callable_from_inside_running_loop(
        self, open_manager
    ):
        """The sync helpers must not explode when a loop is already running."""

        async def scenario():
            return open_manager.get_tools(force_refresh=True), (
                open_manager.execute_tool_calls(
                    [
                        {
                            "function": {
                                "name": "add",
                                "arguments": '{"a": 6, "b": 6}',
                            }
                        }
                    ]
                )
            )

        tools, results = asyncio.run(scenario())
        assert tools
        assert results[0]["result"] == "12"

    def test_concurrent_calls_from_many_tasks(self, open_manager):
        async def scenario():
            return await asyncio.gather(
                *[
                    open_manager.acall_tool("add", {"a": i, "b": i})
                    for i in range(5)
                ]
            )

        results = asyncio.run(scenario())
        assert [r["result"] for r in results] == [
            "0",
            "2",
            "4",
            "6",
            "8",
        ]


########################################################
# OAuth plumbing
########################################################


class TestOAuthPlumbing:
    def test_file_token_storage_round_trip(self, tmp_path):
        from mcp.shared.auth import OAuthToken

        path = tmp_path / "tokens.json"
        storage = MCPFileTokenStorage("https://x/mcp", str(path))

        assert run_async(storage.get_tokens()) is None

        token = OAuthToken(
            access_token="abc", token_type="Bearer", expires_in=3600
        )
        run_async(storage.set_tokens(token))

        restored = run_async(storage.get_tokens())
        assert restored.access_token == "abc"
        assert path.exists()
        assert oct(path.stat().st_mode)[-3:] == "600"

        storage.clear()
        assert not path.exists()
        assert run_async(storage.get_tokens()) is None

    def test_in_memory_storage_round_trip(self):
        from mcp.shared.auth import OAuthToken

        storage = MCPInMemoryTokenStorage()
        assert run_async(storage.get_tokens()) is None
        run_async(
            storage.set_tokens(
                OAuthToken(access_token="t", token_type="Bearer")
            )
        )
        assert run_async(storage.get_tokens()).access_token == "t"
        storage.clear()
        assert run_async(storage.get_tokens()) is None

    def test_shared_token_cache_is_not_read_by_another_server(
        self, tmp_path
    ):
        from mcp.shared.auth import OAuthToken

        manager = MCPManager(
            mcp_urls=[
                "https://alpha.example.com/mcp",
                "https://beta.example.com/mcp",
            ],
            oauth=MCPOAuthConfig(
                token_storage_path=str(tmp_path / "tokens.json")
            ),
        )
        alpha, beta = (
            manager._build_oauth_provider(c).context.storage
            for c in manager.connections
        )
        run_async(
            alpha.set_tokens(
                OAuthToken(access_token="alpha", token_type="Bearer")
            )
        )

        assert run_async(beta.get_tokens()) is None
        assert run_async(alpha.get_tokens()).access_token == "alpha"

    def test_default_storage_path_is_per_server(self):
        a = MCPFileTokenStorage("https://alpha.example.com/mcp")
        b = MCPFileTokenStorage("https://beta.example.com/mcp")
        assert a.path != b.path
        assert a.path.suffix == ".json"

    def test_use_token_cache_false_uses_memory_storage(self):
        manager = MCPManager()
        connection = MCPConnection(
            url="https://x/mcp",
            oauth=MCPOAuthConfig(use_token_cache=False),
        )
        provider = manager._build_oauth_provider(connection)
        assert isinstance(
            provider.context.storage, MCPInMemoryTokenStorage
        )

    def test_authorization_code_uses_the_configured_client(
        self, tmp_path
    ):
        manager = MCPManager()
        for use_token_cache in (True, False):
            connection = MCPConnection(
                url=f"https://{use_token_cache}.example.com/mcp",
                oauth=MCPOAuthConfig(
                    client_id="my-app",
                    client_secret="my-secret",
                    use_token_cache=use_token_cache,
                    token_storage_path=str(tmp_path / "tokens.json"),
                ),
            )
            provider = manager._build_oauth_provider(connection)
            client = run_async(
                provider.context.storage.get_client_info()
            )
            assert (client.client_id, client.client_secret) == (
                "my-app",
                "my-secret",
            )

    def test_callback_server_captures_code_and_state(self):
        import threading
        import urllib.request

        port = _free_port()
        server = _OAuthCallbackServer(
            f"http://127.0.0.1:{port}/callback"
        )
        server.start()

        def hit():
            time.sleep(0.2)
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/callback?code=the-code&state=the-state"
            ).read()

        threading.Thread(target=hit, daemon=True).start()
        code, state = server.wait(timeout=15)
        assert code == "the-code"
        assert state == "the-state"

    def test_callback_server_surfaces_provider_error(self):
        import threading
        import urllib.error
        import urllib.request

        port = _free_port()
        server = _OAuthCallbackServer(
            f"http://127.0.0.1:{port}/callback"
        )
        server.start()
        pages = []

        def hit():
            time.sleep(0.2)
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/callback?error=<script>x</script>"
                ).read()
            except urllib.error.HTTPError as e:
                pages.append(e.read().decode())

        hitter = threading.Thread(target=hit, daemon=True)
        hitter.start()
        with pytest.raises(AgentMCPConnectionError) as excinfo:
            server.wait(timeout=15)
        hitter.join(5)
        assert "<script>x</script>" in str(excinfo.value)
        assert "<p>&lt;script&gt;x&lt;/script&gt;</p>" in pages[0]

    def test_callback_server_times_out(self):
        port = _free_port()
        server = _OAuthCallbackServer(
            f"http://127.0.0.1:{port}/callback"
        )
        server.start()
        with pytest.raises(AgentMCPConnectionError):
            server.wait(timeout=0.5)

    def test_oauth_accepts_a_resource_served_at_a_path(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        port = _free_port()
        base = f"http://127.0.0.1:{port}"
        metadata_path = "/.well-known/oauth-protected-resource/mcp"
        requested = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requested.append(self.path)
                if self.path != metadata_path:
                    self.send_error(404)
                    return
                body = json.dumps(
                    {
                        "resource": f"{base}/mcp",
                        "authorization_servers": [base],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(401)
                self.send_header(
                    "WWW-Authenticate",
                    f'Bearer resource_metadata="{base}{metadata_path}"',
                )
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(
            target=server.serve_forever, daemon=True
        ).start()
        manager = MCPManager(
            mcp_url=MCPConnection(
                url=f"{base}/mcp",
                oauth=MCPOAuthConfig(use_token_cache=False),
            ),
            retry_attempts=1,
        )
        try:
            with pytest.raises(AgentMCPConnectionError):
                manager.get_tools()
        finally:
            server.shutdown()
            server.server_close()
        assert "/.well-known/oauth-authorization-server" in requested

    def test_discovery_reads_openid_configuration_of_listed_server(
        self,
    ):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        port = _free_port()
        base = f"http://127.0.0.1:{port}"
        documents = {
            "/.well-known/oauth-protected-resource": {
                "authorization_servers": [f"{base}/tenant/v2.0"]
            },
            "/tenant/v2.0/.well-known/openid-configuration": {
                "token_endpoint": f"{base}/tenant/token"
            },
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in documents:
                    self.send_error(404)
                    return
                body = json.dumps(documents[self.path]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(
            target=server.serve_forever, daemon=True
        ).start()
        try:
            endpoint = run_async(
                _discover_token_endpoint(f"{base}/mcp", 5)
            )
        finally:
            server.shutdown()
            server.server_close()
        assert endpoint == f"{base}/tenant/token"


########################################################
# Error formatting
########################################################


class TestErrorFormatting:
    def test_flattens_exception_groups(self):
        # anyio wraps transport failures in exception groups whose str() is
        # empty; builtin ExceptionGroup only exists on Python 3.11+.
        import builtins

        group_type = getattr(builtins, "ExceptionGroup", None)
        if group_type is None:
            pytest.skip("ExceptionGroup requires Python 3.11+")

        group = group_type(
            "boom",
            [ValueError("bad request: 401"), RuntimeError("closed")],
        )
        message = _describe_exception(group)
        assert "ValueError: bad request: 401" in message
        assert "RuntimeError: closed" in message

    def test_plain_exception(self):
        assert (
            _describe_exception(ValueError("nope"))
            == "ValueError: nope"
        )

    def test_message_less_exception_keeps_type(self):
        assert _describe_exception(ValueError()) == "ValueError"

    def test_none(self):
        assert _describe_exception(None) == "unknown error"


########################################################
# Agent integration
########################################################


class TestAgentIntegration:
    def test_agent_builds_manager_from_mcp_url(self, open_server):
        from swarms import Agent

        agent = Agent(
            agent_name="MCPTestAgent",
            model_name="gpt-5.4",
            mcp_url=open_server.url,
            max_loops=1,
            print_on=False,
            llm=object(),  # skip real LLM initialization
        )
        assert agent.mcp_enabled is True
        assert isinstance(agent.mcp_manager, MCPManager)

        tools = agent.tool_manager.add_mcp_tools_to_memory()
        assert {t["function"]["name"] for t in tools} >= {
            "add",
            "greet",
        }

    def test_agent_without_mcp_is_disabled(self):
        from swarms import Agent

        agent = Agent(
            agent_name="NoMCPAgent",
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
            llm=object(),
        )
        assert agent.mcp_enabled is False

    def test_agent_passes_credentials_through(self, apikey_server):
        from swarms import Agent
        from swarms.schemas.mcp_schemas import MCPConnection as Conn

        agent = Agent(
            agent_name="MCPAuthAgent",
            model_name="gpt-5.4",
            mcp_config=Conn(
                url=apikey_server.url,
                api_key=API_KEY,
                api_key_header="X-API-Key",
                api_key_prefix=None,
            ),
            max_loops=1,
            print_on=False,
            llm=object(),
        )
        assert agent.tool_manager.add_mcp_tools_to_memory()

    def test_agent_mcp_tool_handling_executes(self, open_server):
        from swarms import Agent

        agent = Agent(
            agent_name="MCPExecAgent",
            model_name="gpt-5.4",
            mcp_url=open_server.url,
            max_loops=1,
            print_on=False,
            tool_call_summary=False,
            llm=object(),
        )
        results = agent.mcp_manager.execute_tool_calls(
            {
                "function": {
                    "name": "add",
                    "arguments": '{"a": 21, "b": 21}',
                }
            }
        )
        assert results[0]["result"] == "42"

        async def done(*args, **kwargs):
            return "done"

        agent.llm_manager.run_side_call = lambda *a, **k: "done"
        agent.llm_manager.arun_side_call = done
        manager = agent.tool_manager
        add = {"name": "add", "arguments": '{"a": 2, "b": 3}'}
        local = {"id": "local", "function": {"name": "local"}}
        for call_id in ("call_1", "call_2"):
            response = [local, {"id": call_id, "function": add}]
            calls = agent.short_memory.record_assistant(response, "A")
            turn = {
                "turn_calls": calls,
                "turn_results": {"local": "kept"},
            }
            if call_id == "call_1":
                manager.handle_tool_calls(response, 1, **turn)
            else:
                handle = manager.ahandle_tool_calls
                asyncio.run(handle(response, 2, **turn))
        messages = agent.short_memory.to_messages("A")
        tools = [m for m in messages if m["role"] == "tool"]
        assert [m["content"] for m in tools[::2]] == ["kept", "kept"]
        ids = [m["tool_call_id"] for m in tools[1::2]]
        assert ids == ["call_1", "call_2"]
        results = [m["content"].splitlines()[-1] for m in tools[1::2]]
        assert results == ["result: 5", "result: 5"]


########################################################
# Real remote MCP server (network)
########################################################


def _remote_available() -> bool:
    if os.getenv("SWARMS_SKIP_REMOTE_MCP_TESTS"):
        return False
    try:
        import httpx

        httpx.get("https://mcp.deepwiki.com", timeout=8)
        return True
    except Exception:
        return False


remote = pytest.mark.skipif(
    not _remote_available(),
    reason="remote MCP server unreachable (or SWARMS_SKIP_REMOTE_MCP_TESTS set)",
)


@pytest.mark.remote
@remote
class TestRealRemoteServer:
    """Hits DeepWiki's public, hosted MCP server over the internet."""

    def test_discovers_remote_tools(self):
        manager = MCPManager(mcp_url=REMOTE_URL, retry_attempts=2)
        names = {t["function"]["name"] for t in manager.get_tools()}
        assert "read_wiki_structure" in names

    def test_executes_remote_tool(self):
        manager = MCPManager(mcp_url=REMOTE_URL, retry_attempts=2)
        results = manager.execute_tool_calls(
            [
                {
                    "function": {
                        "name": "read_wiki_structure",
                        "arguments": '{"repoName": "kyegomez/swarms"}',
                    }
                }
            ]
        )
        assert results[0]["is_error"] is False
        assert "swarms" in str(results[0]["result"]).lower()

    def test_https_transport_auto_detected(self):
        manager = MCPManager(mcp_url=REMOTE_URL)
        assert (
            manager._resolve_transport(manager.connections[0])
            == "streamable_http"
        )
