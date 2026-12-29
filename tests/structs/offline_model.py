"""A local stand-in for the model provider, for tests that run offline."""

import threading
from types import SimpleNamespace
from typing import Any, Callable, List, Optional

import pytest

from swarms.utils import litellm_wrapper


class OfflineModel:
    """Answers completion calls locally and records each request.

    Attributes:
        requests: The keyword arguments of every call, in call order.
    """

    def __init__(
        self, reply: Optional[Callable[[dict], str]] = None
    ) -> None:
        """Set how requests are answered.

        Args:
            reply: Returns the answer text for a request. Defaults to
                numbered answers: answer 1, answer 2 and so on.
        """
        self.requests: List[dict] = []
        self.reply = reply
        self._lock = threading.Lock()

    def completion(self, *args: Any, **kwargs: Any) -> Any:
        """Answer one completion call the way the provider would.

        Args:
            *args: Positional arguments of the completion call.
            **kwargs: Keyword arguments of the completion call.

        Returns:
            A completion response, or a stream of one chunk when the
            call asks for a stream.
        """
        with self._lock:
            self.requests.append(kwargs)
            number = len(self.requests)

        text = (
            self.reply(kwargs) if self.reply else f"answer {number}"
        )

        if kwargs.get("stream"):
            delta = SimpleNamespace(content=text)
            chunk = SimpleNamespace(
                choices=[
                    SimpleNamespace(delta=delta, finish_reason="stop")
                ],
                usage=None,
            )
            return iter([chunk])

        message = SimpleNamespace(
            content=text, tool_calls=None, reasoning_content=None
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=message, finish_reason="stop")
            ],
            usage=None,
        )

    async def acompletion(self, *args: Any, **kwargs: Any) -> Any:
        """Answer one async completion call.

        Args:
            *args: Positional arguments of the acompletion call.
            **kwargs: Keyword arguments of the acompletion call.

        Returns:
            The same response completion gives.
        """
        return self.completion(*args, **kwargs)

    def sent(self) -> List[List[str]]:
        """List what each request carried, in call order.

        Returns:
            The content of every message, one list per request.
        """
        return [
            [message["content"] for message in request["messages"]]
            for request in self.requests
        ]


def offline_model(
    monkeypatch: pytest.MonkeyPatch,
    reply: Optional[Callable[[dict], str]] = None,
) -> OfflineModel:
    """Send every model call of the running test to a local stand-in.

    Args:
        monkeypatch: Restores the real completion calls afterwards.
        reply: Returns the answer text for a request.

    Returns:
        The stand-in, holding the requests it received.
    """
    model = OfflineModel(reply)
    monkeypatch.setattr(
        litellm_wrapper, "completion", model.completion
    )
    monkeypatch.setattr(
        litellm_wrapper, "acompletion", model.acompletion
    )
    return model
