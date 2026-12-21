"""Keep requirements.txt and pyproject.toml declaring the same dependencies.

Both files are edited independently, often by dependabot, so an install from
one must still resolve what an install from the other does.

Run:
    pytest tests/test_dependency_declarations.py -v
"""

import re
import sys
from pathlib import Path

import pytest

tomllib = pytest.importorskip(
    "tomllib" if sys.version_info >= (3, 11) else "tomli"
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_requirements() -> dict:
    """Map each requirements.txt package name to the bound it declares."""
    text = (REPO_ROOT / "requirements.txt").read_text()
    bounds = {}

    for line in text.splitlines():
        line = line.strip()

        if line and not line.startswith("#"):
            name = re.split(r"[<>=!~\[]", line, maxsplit=1)[0]
            bounds[name.lower()] = line[len(name) :].strip()

    return bounds


def read_poetry() -> dict:
    """Map main and every group table to its package name to constraint pairs."""
    poetry = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text()
    )["tool"]["poetry"]
    groups = {
        name: settings["dependencies"]
        for name, settings in poetry.get("group", {}).items()
    }

    return {
        table: {
            name.lower(): (
                value["version"] if isinstance(value, dict) else value
            )
            for name, value in packages.items()
        }
        for table, packages in {
            "main": poetry["dependencies"],
            **groups,
        }.items()
    }


def as_requirement(constraint: str) -> str:
    """Render a poetry constraint the way requirements.txt writes it."""
    if constraint == "*":
        return ""

    if constraint[0].isdigit():
        return f"=={constraint}"

    return constraint


def test_requirements_bounds_match_pyproject() -> None:
    main = read_poetry()["main"]

    mismatched = {
        name: (bound, main.get(name))
        for name, bound in read_requirements().items()
        if name not in main or as_requirement(main[name]) != bound
    }

    assert mismatched == {}


def test_requirements_declare_no_test_only_package() -> None:
    tables = read_poetry()
    runtime = set(tables.pop("main"))
    grouped = {name for table in tables.values() for name in table}

    leaked = set(read_requirements()) & (grouped - runtime)

    assert leaked == set()
