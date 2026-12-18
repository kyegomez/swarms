# SqliteChannel examples

A `SqliteChannel` keeps the conversation as rows in a SQLite table. One
database file can hold many named conversations, and several threads or
processes can post to it at once.

Run from the repository root. Both scripts use `runs/channels.db`, and SQLite
does not create the folder, so make it first:

```bash
mkdir -p runs
python examples/channel_examples/sqlite_channel/sqlite_channel.py
```

| Script | What it shows |
|---|---|
| [`sqlite_channel.py`](sqlite_channel.py) | A fan-out posting into one SQLite table from several threads, then a SQL query over it |
| [`sqlite_channel_example.py`](sqlite_channel_example.py) | Three agents in one named SQLite conversation, read back with `fetch_messages` and `list_conversations` |

## Verify the channel without running a model

Before using the agent examples, test message storage and retrieval directly.
This needs an installed Swarms package but no LLM credentials, network requests
or model inference. Use a temporary database so that clearing the test
conversation cannot delete your real conversation history.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from swarms.structs.sqlite_channel import SqliteChannel

with TemporaryDirectory() as directory:
    path = str(Path(directory) / "channels.db")
    writer = SqliteChannel(path, name="research")
    reader = SqliteChannel(path, name="research")
    other = SqliteChannel(path, name="planning")
    try:
        writer.post("Analyst", "First finding")
        writer.post("Reviewer", "Needs evidence")
        writer.post("Analyst", "Revised finding")
        other.post("Planner", "Separate conversation")

        assert len(reader.messages()) == 3
        latest = reader.fetch_messages(agent_name="Analyst", limit=1)
        assert latest[0]["content"] == "Revised finding"
        assert SqliteChannel.list_conversations(path) == [
            "research", "planning"
        ]
    finally:
        writer.close()
        reader.close()
        other.close()

    reopened = SqliteChannel(path, name="research")
    other = SqliteChannel(path, name="planning")
    try:
        assert len(reopened.messages()) == 3
        reopened.clear()
        assert reopened.messages() == []
        assert len(other.messages()) == 1
    finally:
        reopened.close()
        other.close()

print("SQLite channel smoke test passed")
```

The two clients share the same conversation because both the database path and
the name match. A different name isolates its messages. The latest matching
message can be fetched by speaker without retrieving the full history.
Closing a connection does not delete the rows; reopening the same file and
name recovers them. Clearing one conversation does not clear the others.

Separate `SqliteChannel(":memory:")` instances create independent SQLite
connections and do not share a database, even if their names match. Use a
file-backed database for separate clients that need shared history. In a real
application, choose a persistent path instead of the temporary directory and
close each connection when finished. Do not call `clear()` on a conversation
unless you intend to erase its messages.

Docs: [SqliteChannel](https://docs.swarms.world/api/channels/sqlite-channel)
