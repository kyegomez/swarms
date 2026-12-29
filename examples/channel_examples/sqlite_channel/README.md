# SqliteChannel examples

A `SqliteChannel` keeps the conversation as rows in a SQLite table. One
database file can hold many named conversations, and several threads or
processes can post to it at once.

Run from the repository root:

```bash
python examples/channel_examples/sqlite_channel/sqlite_channel.py
```

Both scripts write to `runs/channels.db`. The channel creates the folder if
it is missing, so a fresh clone works as-is.

| Script | What it shows |
|---|---|
| [`sqlite_channel.py`](sqlite_channel.py) | A fan-out posting into one SQLite table from several threads, then a SQL query over it |
| [`sqlite_channel_example.py`](sqlite_channel_example.py) | Three agents in one named SQLite conversation, read back with `fetch_messages` and `list_conversations` |

Docs: [SqliteChannel](https://docs.swarms.world/api/channels/sqlite-channel)
