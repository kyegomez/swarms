import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import pytest

from swarms.tools.py_func_to_openai_func_str import (
    get_parameter_json_schema,
)


class Color(Enum):
    RED = "red"
    BLUE = "blue"


def schema_for(k, v, default):
    return get_parameter_json_schema(k, v, {k: default}, {})


@pytest.mark.parametrize(
    "default, expected",
    [
        (Color.RED, "red"),
        (
            datetime(2027, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            "2027-01-02T03:04:05Z",
        ),
        (Path("/tmp/a.json"), "/tmp/a.json"),
        ("plain", "plain"),
        (3, 3),
    ],
)
def test_default_value_is_jsonable(default, expected):
    schema = schema_for("color", Color, default)

    assert schema["default"] == expected
    assert json.dumps(schema)
