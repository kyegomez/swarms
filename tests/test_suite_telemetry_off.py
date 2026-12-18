"""The test suite itself must never send telemetry."""

import os

from swarms.telemetry import otel


def test_suite_runs_with_telemetry_off_and_no_real_receiver() -> None:
    """A test outside tests/telemetry sees telemetry off and a dead receiver."""
    assert os.environ["SWARMS_TELEMETRY_ON"] == "false"
    assert not otel.telemetry_on()
    assert "swarms.world" not in otel.TELEMETRY_BASE_URL
