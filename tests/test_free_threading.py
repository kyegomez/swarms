import importlib.util
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from swarms import Agent, run_agents_concurrently
from swarms.structs.conversation import Conversation
from swarms.utils import litellm_wrapper
from swarms.utils.litellm_wrapper import add_usage, empty_usage

THREADS = 8
CALL_USAGE = {
    "prompt_tokens": 2,
    "completion_tokens": 1,
    "total_tokens": 3,
}


@pytest.fixture(autouse=True)
def _switch_threads_often() -> Iterator[None]:
    """Switch threads often, so a lost update also shows with the GIL on."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(interval)


def _run_in_threads(work: Callable[[int], None]) -> None:
    """Run work in every thread at once and raise its first error.

    Args:
        work: Called with the thread's number.
    """
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        list(pool.map(work, range(THREADS)))


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="needs a free-threaded Python build, such as 3.14t",
)
@pytest.mark.parametrize(
    "backend",
    [
        "routehub",
        pytest.param(
            "litellm",
            marks=pytest.mark.xfail(
                reason="litellm imports fastuuid, which turns the GIL on",
                strict=True,
            ),
        ),
    ],
)
def test_gil_stays_off_after_loading_swarms(backend: str) -> None:
    """Importing swarms and its model library leaves the GIL off."""
    if importlib.util.find_spec(backend) is None:
        pytest.skip(f"{backend} is not installed")

    # PYTHON_GIL would force the answer.
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = (
        "import sys, swarms\n"
        "from swarms.utils.llm_backend import backend_module\n"
        "name = backend_module().__name__\n"
        "print(name, sys._is_gil_enabled())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**env, "SWARMS_LLM_BACKEND": backend},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.split()[-2:] == [backend, "False"]


@pytest.mark.xfail(
    reason="add_usage has no lock, so threads overwrite each other",
    strict=True,
)
def test_shared_usage_total_counts_every_call() -> None:
    """Threads adding to one total lose no tokens."""
    calls = 20_000
    total = empty_usage()

    def work(number: int) -> None:
        for _ in range(calls):
            add_usage(total, CALL_USAGE)

    _run_in_threads(work)

    assert total["total_tokens"] == THREADS * calls * 3


def test_shared_conversation_keeps_every_message() -> None:
    """Threads writing and reading one conversation lose no messages."""
    conversation = Conversation()

    def work(number: int) -> None:
        for index in range(100):
            conversation.add("user", f"<{number}-{index}>")
            conversation.return_history_as_string()

    _run_in_threads(work)

    history = conversation.return_history_as_string()
    for number in range(THREADS):
        for index in range(100):
            assert history.count(f"<{number}-{index}>") == 1


def test_run_agents_concurrently_keeps_agents_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agents in a thread pool keep their own replies and tokens."""

    def fake_completion(**kwargs) -> SimpleNamespace:
        name = kwargs["messages"][0]["content"].split("|")[1]
        message = SimpleNamespace(
            content=f"reply for {name}", tool_calls=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=SimpleNamespace(**CALL_USAGE),
        )

    monkeypatch.setattr(
        litellm_wrapper, "completion", fake_completion
    )
    names = [f"Worker-{number}" for number in range(THREADS)]
    agents = [
        Agent(
            agent_name=name,
            system_prompt=f"|{name}|",
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
            output_type="final",
        )
        for name in names
    ]

    for _ in range(10):
        replies = run_agents_concurrently(agents, "Say your name.")
        assert replies == [f"reply for {name}" for name in names]

    for agent in agents:
        assert agent.usage["total_tokens"] == 10 * 3
