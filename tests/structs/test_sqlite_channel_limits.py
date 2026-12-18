"""Regression coverage for message limits on a real SQLite connection."""

import pytest

from swarms.structs.sqlite_channel import SqliteChannel


@pytest.mark.parametrize(
    ("limit", "agent", "expected"),
    [
        (None, None, ["first", "second", "third"]),
        (0, None, []),
        (0, "A", []),
        (1, None, ["third"]),
        (2, None, ["second", "third"]),
        (1, "A", ["third"]),
        (10, "A", ["first", "third"]),
    ],
)
def test_fetch_messages_limit(limit, agent, expected):
    channel = SqliteChannel(":memory:")
    try:
        channel.post("A", "first")
        channel.post("B", "second")
        channel.post("A", "third")
        rows = channel.fetch_messages(agent_name=agent, limit=limit)
        assert [row["content"] for row in rows] == expected
    finally:
        channel.close()
