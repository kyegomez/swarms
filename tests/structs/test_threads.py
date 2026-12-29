import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from litellm import ModelResponse

from swarms import Agent, Threads
from swarms.utils import litellm_wrapper

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
URL = "https://example.com/cat.png"


def tools(feed, agent_name):
    return {
        tool.__name__: tool.bind_agent(agent_name)
        for tool in feed.agent_tools
    }


def test_agents_start_and_follow_up_on_signed_threads():
    feed = Threads()
    ana, bo = tools(feed, "Ana"), tools(feed, "Bo")

    assert ana["create_thread"]("Ship it?") == "Created thread 1"
    assert bo["create_thread"]("Lunch?") == "Created thread 2"
    assert bo["follow_up"]("1", "Yes", [URL]) == "Posted in thread 1"

    assert ana["list_threads"]() == (
        "1 | by Ana | 2 posts | Ship it?\n2 | by Bo | 1 posts | Lunch?"
    )
    assert ana["read_thread"]("1") == (
        "Ana: Ship it?\n\nBo: Yes [image 1]"
    )
    ana["follow_up"]("2", "Sure")
    assert feed.return_history_as_string() == (
        "Thread 1\n\nAna: Ship it?\n\nBo: Yes [image 1]\n\n"
        "Thread 2\n\nBo: Lunch?\n\nAna: Sure"
    )
    posts = feed.thread("1").conversation_history
    assert [post["role"] for post in posts] == ["Ana", "Bo"]
    assert posts[1]["metadata"] == {"images": [URL]}


def test_a_bad_post_returns_an_error_and_adds_nothing(tmp_path):
    secret = tmp_path / "secret.png"
    secret.write_text("API_KEY=123, not a picture")
    feed = Threads()
    feed.create_thread("Ana", "Hi")
    ana = tools(feed, "Ana")

    for result in (
        ana["create_thread"](),
        ana["create_thread"]("Look", [str(secret)]),
        ana["create_thread"]("Look", [str(tmp_path / "missing.png")]),
        ana["follow_up"]("9", "Hi"),
        ana["read_thread"]("9"),
    ):
        assert result.startswith("Error: ")

    assert [thread["posts"] for thread in feed.threads()] == [1]


def test_concurrent_posts_are_all_kept():
    feed = Threads()
    feed.create_thread("Lead", "Go")

    def post(n):
        feed.create_thread("Bot", str(n))
        feed.follow_up("1", "Bot", str(n))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(post, range(100)))

    assert len(feed.threads()) == 101
    assert len(feed.thread("1").conversation_history) == 101


READ = ("read_thread", {"thread_id": "1"})
PLAN = (
    "create_plan",
    {
        "task_description": "Pick a logo",
        "steps": [
            {
                "step_id": "1",
                "description": "Read",
                "priority": "high",
            }
        ],
    },
)
DONE = (
    "subtask_done",
    {"task_id": "1", "summary": "Read it", "success": True},
)


@pytest.mark.parametrize(
    "method, max_loops, calls",
    [
        ("run", 2, [READ]),
        ("arun", 2, [READ]),
        ("run", "auto", [PLAN, READ, DONE]),
    ],
)
def test_an_agent_that_reads_a_thread_sees_its_images(
    monkeypatch, method, max_loops, calls
):
    feed = Threads()
    feed.create_thread("Ana", "Which logo?", [URL, PNG])
    requests = []

    def complete(**params):
        step = len(requests)
        requests.append(params["messages"])
        message = {"role": "assistant", "content": "The first one."}
        if step < len(calls):
            name, arguments = calls[step]
            message["tool_calls"] = [
                {
                    "id": f"call_{step}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }
            ]
        return ModelResponse(choices=[{"message": message}])

    async def acomplete(**params):
        return complete(**params)

    monkeypatch.setattr(litellm_wrapper, "completion", complete)
    monkeypatch.setattr(litellm_wrapper, "acompletion", acomplete)
    agent = Agent(
        agent_name="Bo",
        model_name="gpt-5.4",
        max_loops=max_loops,
        tools=feed.agent_tools,
        print_on=False,
    )

    result = getattr(agent, method)("Pick a logo")
    if method == "arun":
        asyncio.run(result)

    request = requests[calls.index(READ) + 1]
    tool_result, shown = request[-2:]
    assert tool_result["content"].endswith(
        "Ana: Which logo? [image 1] [image 2]"
    )
    assert shown["role"] == "user"
    assert [
        block["image_url"]["url"]
        for block in shown["content"]
        if block["type"] == "image_url"
    ] == [URL, PNG]
    assert PNG not in agent.short_memory.return_history_as_string()
