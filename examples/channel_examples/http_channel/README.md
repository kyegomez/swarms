# HttpChannel examples

An `HttpChannel` keeps the conversation on another server and reaches it over
HTTP, so agents on different machines can share one conversation.

Start the server in one terminal, then run the example in another, both from
the repository root:

```bash
python examples/channel_examples/http_channel/http_channel_server.py
python examples/channel_examples/http_channel/http_channel_example.py
```

The server listens on `http://127.0.0.1:8765` and keeps each conversation in
memory, so stopping it clears them.

| Script | What it shows |
|---|---|
| [`http_channel_server.py`](http_channel_server.py) | A minimal server an `HttpChannel` can talk to, one conversation per URL path |
| [`http_channel_example.py`](http_channel_example.py) | Two agents, each with its own client, sharing the conversation at `/channels/ev-report` |

## Verify the transport without an LLM

Start only the example server in the first terminal, using the command above.
Save the following snippet as a Python file and run it in a second terminal
with Swarms installed. It exercises the HTTP protocol without an LLM API key
or a model request. It uses a fresh conversation path so the cleanup step does
not erase another conversation.

```python
from uuid import uuid4

from swarms.structs.http_channel import HttpChannel

url = f"http://127.0.0.1:8765/channels/smoke-{uuid4().hex}"
writer = HttpChannel(url, timeout=5.0)
reader = HttpChannel(url, timeout=5.0)
try:
    assert reader.messages() == []
    writer.post("Analyst", "Test finding")
    assert reader.messages() == [
        {"agent_name": "Analyst", "content": "Test finding"}
    ]
    reader.post("Reviewer", "Acknowledged")
    assert [row["agent_name"] for row in writer.messages()] == [
        "Analyst", "Reviewer"
    ]
    writer.clear()
    assert reader.messages() == []
finally:
    writer.close()
    reader.close()

print("HTTP channel smoke test passed")
```

A successful run confirms that separate clients see the same messages in
insertion order and that DELETE clears the selected conversation. Closing a
client releases its HTTP connection pool; it does not erase the server's
messages. Stop the example server when you have finished testing.

If the connection is refused, check that the server is running and that the
port matches. A non-successful HTTP response raises an HTTP status error;
a network or timeout failure raises an HTTPX transport exception instead.
The five-second timeout keeps this smoke test from waiting indefinitely.

The included server is a local demonstration: it binds to loopback, stores
data only in memory, and does not authenticate requests. Do not expose it to
other machines or put sensitive conversation data in it. A deployment serving
remote agents needs an authenticated HTTPS service, authorization for each
conversation (including deletion), appropriate input limits and durable storage.
Client headers can carry credentials for such a service, but do not add
authentication to the demo server.

Docs: [HttpChannel](https://docs.swarms.world/api/channels/http-channel)
