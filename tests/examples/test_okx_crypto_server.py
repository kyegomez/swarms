"""Offline regression coverage for the OKX ticker example."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import requests


@pytest.fixture
def okx(monkeypatch):
    class FastMCP:
        def __init__(self, name):
            self.settings = SimpleNamespace()

        def tool(self, **kwargs):
            return lambda function: function

    for name in ("mcp", "mcp.server", "mcp.server.fastmcp"):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    module.FastMCP = FastMCP
    path = Path(__file__).resolve().parents[2] / (
        "examples/mcp/servers/okx_crypto_server.py"
    )
    spec = importlib.util.spec_from_file_location("okx_example", path)
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


@pytest.mark.parametrize(
    ("last", "opening", "expected"),
    [
        ("110", "100", "10.00%"),
        ("90", "100", "-10.00%"),
        ("100", "100", "0.00%"),
        ("100", "0", "N/A"),
        ("100", "", "N/A"),
        ("100", None, "N/A"),
    ],
)
def test_change(okx, monkeypatch, last, opening, expected):
    response = Mock()
    response.json.return_value = {
        "code": "0", "data": [{"last": last, "open24h": opening}]
    }
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert okx.get_okx_crypto_price("BTC").endswith(
        "24h Change: " + expected
    )


def test_quote_volume(okx, monkeypatch):
    response = Mock()
    response.json.return_value = {
        "code": "0", "data": [{"vol24h": "3", "volCcy24h": "123456"}]
    }
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert okx.get_okx_crypto_volume("BTC") == (
        "24h Trading Volume for BTC/USDT: 123,456.00 USDT"
    )


@pytest.mark.parametrize("tool", ["get_okx_crypto_price", "get_okx_crypto_volume"])
def test_empty(okx, monkeypatch, tool):
    response = Mock()
    response.json.return_value = {"code": "0", "data": []}
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    assert getattr(okx, tool)("BTC").startswith("Could not find data")
