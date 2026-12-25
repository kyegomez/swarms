# Rules

## Code style: Google's Python guide and PEP 8 (required)

All new Python code in a PR must follow [Google's Python style guide](https://google.github.io/styleguide/pyguide.html) and [PEP 8](https://peps.python.org/pep-0008/) together. A PR that does not will be sent back for changes.

- **PEP 8** covers layout and naming: indentation, whitespace, import order, `snake_case` functions, `CapWords` classes and `UPPER_CASE` constants.
- **Google's guide** covers the rest: `Args`, `Returns` and `Raises` docstring sections, type annotations, specific exceptions instead of a bare `except`, and no mutable default arguments.
- **Where they differ**, follow Google's guide.
- **This repo's own rules come first:** 70-character lines with `black`, importing names directly (`from swarms import Agent`), no backticks in docstrings, and no module docstring or license header in library files.
- **New code only.** Do not restyle code your PR does not otherwise change.

`CLAUDE.md` has the full contribution rules.
