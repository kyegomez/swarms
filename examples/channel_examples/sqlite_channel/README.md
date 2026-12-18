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

Docs: [SqliteChannel](https://docs.swarms.world/api/channels/sqlite-channel)

## Catch up after a reader restarts

Suppose you count messages for a dashboard. You poll every minute and
usually see one new message at a time. While the dashboard is down,
three messages arrive. If you read the latest two and remember the
last ID you saw, your count will stay one short, even after the next
poll. How can you keep each read small and still catch up?

Try this in a fresh directory with Python 3.10+ and Swarms installed.
These scripts use the channel directly, so you can run them without
a model or API key. Keep the database on a local disk. The second
script adds one table of its own to the example database.

### 1. Reproduce the missing message

Save this as `seed.py` and run `python seed.py` once. The call to
`touch` fails if `feed.db` already exists.
The two conversations share a writer called `Scout`. Two of its reports
even have identical text.

```python
from contextlib import closing
from pathlib import Path

from swarms import SqliteChannel

path = Path("feed.db")
path.touch(exist_ok=False)
with (
    closing(SqliteChannel(str(path), name="east")) as east,
    closing(SqliteChannel(str(path), name="west")) as west,
):
    east.post("Scout", "Clear")
    west.post("Scout", "Rain")
    east.post("Scout", "Clear")
    east.post("Editor", "Publish")
    print([row["id"] for row in east.fetch_messages(limit=2)])
    print([row["id"] for row in east.fetch_messages()])
```

You see `[3, 4]` and `[1, 3, 4]`. The first call picks the newest
two rows and returns those two in chronological order. That makes
it useful for a preview. A reader starting from the beginning needs
IDs 1 and 3 first. Row 2 belongs to `west`, so the gap in the IDs
is expected. Counting up to the largest ID would include that other
conversation. Deduplicating by content would lose a real report.

### 2. Read one page per process

Save this as `catch_up.py` beside `seed.py`. Each invocation reads at
most two unseen rows for `east`. It uses the [channel schema](https://docs.swarms.world/api/channels/sqlite-channel#schema)
to start just after the last counted ID and walk forward. The existing
index on `(channel, id)` supports both the filter and the ordering.

```python
import sqlite3
import sys
from contextlib import closing

name = "east"
with closing(sqlite3.connect("file:feed.db?mode=rw", uri=True)) as db:
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS dashboard ("
            "channel TEXT PRIMARY KEY, last_id INTEGER, total INTEGER)"
        )
        db.execute(
            "INSERT OR IGNORE INTO dashboard VALUES (?, 0, 0)",
            (name,),
        )
        last, total = db.execute(
            "SELECT last_id, total FROM dashboard WHERE channel = ?",
            (name,),
        ).fetchone()
        rows = db.execute(
            "SELECT id FROM messages WHERE channel = ? AND id > ? "
            "ORDER BY id LIMIT ?",
            (name, last, 2),
        ).fetchall()
        ids = [row[0] for row in rows]
        if ids:
            last = ids[-1]
            total += len(ids)
            db.execute(
                "UPDATE dashboard SET last_id = ?, total = ? "
                "WHERE channel = ?",
                (last, total, name),
            )
            if "--abort" in sys.argv[1:]:
                raise RuntimeError("Interrupted before commit")

    print(ids, last, total)
```

The three fields show the IDs just counted, the saved position and
the running total. The database connection commits the position and
count together on a successful exit from `with db:`. The outer
`closing` releases the connection. A new process can now resume
without any Python state from the previous poll.

### 3. Interrupt a batch and retry it

Run these commands one at a time. The second command deliberately
raises an exception after the update. Continue with the third command
in the same directory.

```console
$ python catch_up.py
[1, 3] 3 2
$ python catch_up.py --abort
Traceback (most recent call last):
...
RuntimeError: Interrupted before commit
$ python catch_up.py
[4] 4 3
$ python catch_up.py
[] 4 3
```

The exception rolls back both changes. If the position alone had
survived, the retry would have skipped row 4. If only the count had
survived, the retry would have counted it twice. The empty final page
means the dashboard is current as of that read. Poll again to pick up
later posts.

Keep these limits in mind when adapting the example.

- `BEGIN IMMEDIATE` reserves the write transaction before reading the
  position. A second poller that acquires the lock sees the committed
  progress. Channel writers may also have to wait. Keep batches small,
  do network work outside the transaction and retry a busy database
  on the next poll.
- The count assumes an append-only history. After `clear()`, SQLite
  can reuse IDs. Start a new conversation with a fresh name for a
  new run, or reset its dashboard row while all writers and readers
  are stopped.
- A rollback only covers local database changes. If you send each
  message to an external service, give the receiver a stable key
  such as the run ID, conversation name and message ID so it can
  recognise a retry.
