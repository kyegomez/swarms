"""
Custom docstring parser implementation to replace the docstring_parser package.

This module provides a simple docstring parser that extracts parameter information
and descriptions from Python docstrings in Google/NumPy style format.
"""

import inspect
import re
from itertools import pairwise
from typing import List, Optional, NamedTuple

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

# The text after a NumPy name is its type, so group 2 stays empty.
_NUMPY_PARAM_RE = re.compile(r"^(?!--)([^:(]+?)(?:\s+:.*)?()$")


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

    # NumPy underlines its section headers with dashes.
    numpy_headers = {
        index
        for index, (line, underline) in enumerate(pairwise(lines))
        if re.fullmatch(r"-{3,}", underline.strip())
        and underline.find("-") == len(line) - len(line.lstrip())
        and f"{line.strip().lower().removesuffix(':')}:"
        in _SECTION_HEADERS
    }

    prose = []
    for line in lines[: min(numpy_headers, default=len(lines))]:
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
    numpy_indent = None
    # The deepest indentation at which a bare name can be a header.
    header_limit = len(docstring)
    current_param = None
    param_indent = 0

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        lowered = stripped.lower()
        if index in numpy_headers and indent <= header_limit:
            lowered += ":"

        # Checked before the parameter pattern, which a wrapped line with a colon would match
        if current_param is not None and indent > param_indent:
            current_param = DocstringParam(
                arg_name=current_param.arg_name,
                description=(
                    f"{current_param.description} {stripped}".strip()
                ),
            )
            continue

        if lowered.startswith(_SECTION_HEADERS):
            if current_param:
                params.append(current_param)
                current_param = None
            in_args_section = lowered.startswith(_PARAM_HEADERS)
            numpy_indent = indent if index in numpy_headers else None
            google_args = in_args_section and numpy_indent is None
            header_limit = -1 if google_args else indent
            continue

        if not in_args_section:
            continue

        param_match = (
            indent == numpy_indent and _NUMPY_PARAM_RE.match(stripped)
        ) or _PARAM_RE.match(stripped)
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
        params=[param for param in params if param.description],
        description=description,
    )
