"""Offline regression checks for the CoinGecko price example."""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
import requests


@pytest.fixture
def price_tool(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], str]:
    """Load the example without starting or requiring an MCP server."""

    class FastMCP:
        def __init__(self, name: str) -> None:
            pass

        def tool(self, **kwargs: Any) -> Callable:
            return lambda function: function

    for name in ("mcp", "mcp.server", "mcp.server.fastmcp"):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    module.FastMCP = FastMCP
    path = (
        Path(__file__).resolve().parents[2]
        / "examples/mcp/servers/crypto_price_server.py"
    )
    spec = importlib.util.spec_from_file_location("price_example", path)
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example.get_crypto_price


@pytest.mark.parametrize(
    ("fields", "display"),
    [
        ({"usd_24h_change": None}, "N/A"),
        ({}, "N/A"),
        ({"usd_24h_change": 0}, "0.00%"),
        ({"usd_24h_change": 1.234}, "1.23%"),
        ({"usd_24h_change": -1.234}, "-1.23%"),
    ],
)
def test_price_change(
    price_tool: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, Any],
    display: str,
) -> None:
    """Missing and null changes preserve the price; numbers keep their format."""
    response = Mock()
    response.json.return_value = {"bitcoin": {"usd": 45000, **fields}}
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert price_tool("bitcoin") == (
        f"Current price of Bitcoin: $45,000.00\n24h Change: {display}"
    )


def test_missing_coin(
    price_tool: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent coin retains its existing diagnostic."""
    response = Mock()
    response.json.return_value = {}
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert price_tool("bitcoin").startswith("Could not find data")


def test_empty_coin(
    price_tool: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty input does not trigger an HTTP request."""
    get = Mock()
    monkeypatch.setattr(requests, "get", get)
    assert price_tool("") == "Please provide a valid cryptocurrency ID"
    get.assert_not_called()


def test_http_error(
    price_tool: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request timeout retains its existing diagnostic."""
    get = Mock(side_effect=requests.exceptions.Timeout("fixture"))
    monkeypatch.setattr(requests, "get", get)
    assert price_tool("bitcoin") == "Error fetching crypto data: fixture"
