"""
Custom docstring parser implementation to replace the docstring_parser package.

This module provides a simple docstring parser that extracts parameter information
and descriptions from Python docstrings in Google/NumPy style format.
"""

import inspect
import re
from typing import List, NamedTuple, Optional

# Headers that end the description and, inside Args, end the parameter list.
_SECTION_HEADERS = (
    "args:",
    "arguments:",
    "parameters:",
    "returns:",
    "yields:",
    "raises:",
    "note:",
    "notes:",
    "example:",
    "examples:",
    "see also:",
    "see_also:",
    "attributes:",
)

_PARAM_HEADERS = ("args:", "arguments:", "parameters:", "attributes:")

_PARAM_RE = re.compile(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)$")


class DocstringParam(NamedTuple):
    """Represents a parameter in a docstring."""

    arg_name: str
    description: str


class DocstringInfo(NamedTuple):
    """Represents parsed docstring information."""

    short_description: Optional[str]
    params: List[DocstringParam]
    description: Optional[str]


def parse(docstring: str) -> DocstringInfo:
    """
    Parse a docstring and extract parameter information and description.

    Args:
        docstring (str): The docstring to parse.

    Returns:
        DocstringInfo: Parsed docstring information containing short description and parameters.
    """
    if not docstring or not docstring.strip():
        return DocstringInfo(
            short_description=None, params=[], description=None
        )

    # cleandoc keeps the relative indentation that separates a wrapped line from the next parameter
    lines = inspect.cleandoc(docstring).split("\n")

    prose = []
    for line in lines:
        if line.strip().lower().startswith(_SECTION_HEADERS):
            break
        prose.append(line)
    description = "\n".join(prose).strip() or None
    short_description = (
        description.split("\n")[0].strip() if description else None
    )

    # Extract parameters
    params: List[DocstringParam] = []
    in_args_section = False
    current_param = None
    param_indent = 0
    section_indent = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        lowered = stripped.lower()

        # Checked before the parameter pattern, which a wrapped line with a colon would match
        if current_param is not None and indent > param_indent:
            current_param = DocstringParam(
                arg_name=current_param.arg_name,
                description=f"{current_param.description} {stripped}",
            )
            continue

        # Inside a parameter section, a line indented past its heading is a
        # parameter even when its name is a heading word, e.g. "note:"
        if lowered.startswith(_SECTION_HEADERS) and (
            not in_args_section or indent <= section_indent
        ):
            if current_param:
                params.append(current_param)
                current_param = None
            in_args_section = lowered.startswith(_PARAM_HEADERS)
            section_indent = indent
            continue

        if not in_args_section:
            continue

        param_match = _PARAM_RE.match(stripped)
        if param_match:
            if current_param:
                params.append(current_param)
            current_param = DocstringParam(
                arg_name=param_match.group(1),
                description=param_match.group(2).strip(),
            )
            param_indent = indent

    if current_param:
        params.append(current_param)

    return DocstringInfo(
        short_description=short_description,
        params=params,
        description=description,
    )
