"""Suite-wide pytest setup: no test sends telemetry off the machine."""

import os

import pytest

# On for this one import only, so tests/telemetry gets instrumented run methods.
os.environ["SWARMS_TELEMETRY_ON"] = "true"

from swarms.telemetry import otel

DEAD_TELEMETRY_URL = "http://127.0.0.1:9/tests-disabled"

otel.TELEMETRY_BASE_URL = DEAD_TELEMETRY_URL
os.environ["SWARMS_TELEMETRY_ON"] = "false"
otel.swarm_telemetry.cache_clear()


@pytest.fixture(autouse=True)
def _telemetry_off(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn telemetry off for every test outside tests/telemetry.

    Args:
        request (pytest.FixtureRequest): The running test, used for its path.
        monkeypatch (pytest.MonkeyPatch): Restores the variable afterwards.
    """
    if "telemetry" in request.node.path.parts:
        return

    monkeypatch.setenv("SWARMS_TELEMETRY_ON", "false")
