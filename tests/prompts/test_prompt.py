import json
import threading

from swarms.prompts import Prompt


def get_weather(city: str) -> str:
    """
    Get the weather for a city.

    Args:
        city (str): The city name.

    Returns:
        str: The weather.
    """
    return "sunny"


def test_add_tools_appends_schema_as_a_new_version():
    prompt = Prompt(content="You are a weather assistant.")

    content = prompt.add_tools([get_weather])

    base, schema = content.split("\n\n", 1)
    assert base == "You are a weather assistant."
    assert json.loads(schema)["functions"][0]["name"] == "get_weather"
    assert prompt.edit_history[-1] == content
    prompt.rollback(0)
    assert prompt.content == "You are a weather assistant."


def test_concurrent_edits_keep_content_and_history_in_step():
    class PausingList(list):
        entered = threading.Event()
        release = threading.Event()

        def append(self, item):
            super().append(item)
            if not self.entered.is_set():
                self.entered.set()
                self.release.wait(5)

    prompt = Prompt(content="v0")
    prompt.edit_history = PausingList(prompt.edit_history)
    first = threading.Thread(
        target=prompt.edit_prompt, args=("from first",)
    )
    first.start()
    assert PausingList.entered.wait(5)
    second = threading.Thread(
        target=prompt.edit_prompt, args=("from second",)
    )
    second.start()
    second.join(0.5)
    PausingList.release.set()
    first.join()
    second.join()

    assert prompt.edit_history == ["v0", "from first", "from second"]
    assert prompt.content == "from second"
    assert prompt.edit_count == 2
