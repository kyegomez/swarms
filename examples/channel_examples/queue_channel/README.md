# QueueChannel examples

A `QueueChannel` keeps the conversation in memory and hands each message to a
queue as it is posted, so another thread in the same process can react to it
straight away.

Run from the repository root:

```bash
python examples/channel_examples/queue_channel/queue_channel_example.py
```

| Script | What it shows |
|---|---|
| [`queue_channel_example.py`](queue_channel_example.py) | Three agents through a `QueueChannel` while the main thread prints each message as it lands |

Docs: [QueueChannel](https://docs.swarms.world/api/channels/queue-channel)

## Drain two producers when one fails

Suppose two workers check a packing list. You want to collect results as they
arrive, keep the rows that passed, and report any failed check. How does the
reader know when to stop if one worker fails halfway through its list?

Give one coordinator responsibility for calling `close()`. Each call puts a
single `None` on the queue. The reader stops at the first `None` it takes.
If each worker closes the channel when it finishes, a fast worker can end the
loop while the other worker still has rows to post. Those rows can show up in
`messages()` even though you never saw them in the loop.

With Swarms installed, run this in a Python script. The functions stand in
for two agents so you can exercise the failure path without a model or API
key. The first worker finds a bad quantity after posting one good row.

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from swarms import QueueChannel


def check(channel: QueueChannel, aisle: str, quantities: list[str]) -> None:
    for line, value in enumerate(quantities, start=1):
        if not value.isdecimal():
            raise ValueError(f"{aisle}{line} needs a count")
        channel.post(aisle, f"{line}={int(value)}")


def publish(channel: QueueChannel) -> None:
    with closing(channel):
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(check, channel, "A", ["4", "?"])
            second = workers.submit(check, channel, "B", ["7", "2"])
        first.result()
        second.result()


channel = QueueChannel()
received = []
with ThreadPoolExecutor(max_workers=1) as coordinator:
    run = coordinator.submit(publish, channel)
    for row in channel:
        received.append(row["agent_name"] + row["content"])
    try:
        run.result()
    except ValueError as error:
        print(error)

print(sorted(received))
```

You should see the error followed by all three valid rows.

```text
A2 needs a count
['A1=4', 'B1=7', 'B2=2']
```

Sorting makes the check repeatable. The workers can interleave their posts.
To display live progress, print each row inside the loop and keep the sorted
list for the final report.

### Follow the shutdown order

1. The main thread starts the coordinator and reads the queue. The reader
   can keep working while the coordinator waits for the two checks.
2. Leaving the inner `with` waits for **both** workers. An exception in aisle A
   stays on its future. Aisle B can finish posting both rows.
3. `first.result()` raises the stored error. Leaving `closing(channel)` puts
   the stop marker behind all the posted rows, even on this error path.
4. The main thread drains the rows, consumes the marker and exits the loop.
   `run.result()` then surfaces the failure. If you skip this call, a partial
   report can look like a successful run.

The example reports the first failure in submission order. If you need a
report for each aisle, inspect each worker's `exception()` after the inner
`with` and return the collected errors from `publish`.

### Check your own workflow

Replace `"?"` with `"3"` and rerun the script. You should see four rows,
including `A2=3`, and no error line. When you substitute real agents, make
sure each worker finishes posting before it returns. If a worker starts its
own threads, join them before you close the channel.

For a second check, import `Queue` from `queue` and construct the channel
with `QueueChannel(q=Queue(maxsize=1))`. You should get the same results.
With just one slot, a second post can block until the reader takes the first
row. Moving `run.result()` above the loop would leave the reader waiting
for a producer that needs the reader to make space.

| Symptom | What to check |
|---|---|
| A slow worker's last row is missing | Look for an early `close()` or a second reader taking rows from the same queue. Each queued row goes to one reader. |
| The reader stops during a long task | `wait(timeout=...)` returns `None` on timeout as well as on close. Iteration waits through idle periods. |
| The loop hangs after the last result | Check that the coordinator always closes the channel. Calling `clear()` before the reader exits can drain the stop marker. |
