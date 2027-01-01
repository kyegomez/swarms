from pydantic import BaseModel

from swarms.tools.py_func_to_openai_func_str import (
    load_basemodels_if_needed,
)


class Item(BaseModel):
    name: str
    qty: int = 1


def test_model_arguments_reach_the_function():
    @load_basemodels_if_needed
    def build(order: str, item: Item = None) -> str:
        return f"{order} {item.name} {item.qty}"

    assert build("o1", Item(name="w")) == "o1 w 1"
    assert build("o2", {"name": "w"}) == "o2 w 1"

    @load_basemodels_if_needed
    def run(order: str, item: Item = None) -> str:
        return order

    assert run("o3") == "o3"
