# AGENTS.md

Guidance for AI coding agents (Codex, Cursor, Copilot, Jules, Claude Code and others) working with **Swarms**, a multi-agent orchestration framework for Python.

## Quickstart

```bash
pip install -U swarms
export OPENAI_API_KEY="sk-..."   # or any provider key
```

```python
from swarms import Agent

agent = Agent(agent_name="Analyst", model_name="gpt-5.4", max_loops=1)
print(agent.run("Summarise the current state of LLM research."))
```

## Where to look

- **[`CLAUDE.md`](./CLAUDE.md)**: the full guide. `Agent` parameters, every multi-agent structure, tools, streaming, memory, MCP, and how to choose between them. Read it before writing Swarms code.
- **[`SKILL.md`](./SKILL.md)**: a condensed version packaged as an agent skill.
- **[`examples/`](./examples)**: hundreds of runnable examples. One is probably close to what you need.
- **Docs MCP server**: `https://docs.swarms.world/mcp`, no key. Search the current docs instead of relying on training data; names changed across v12 to v16.
- **Marketplace MCP server**: `https://swarms.world/mcp`. Listing tools needs no key; calling them needs a Swarms API key as `Authorization: Bearer <key>`.
- **Plain-text docs**: [llms.txt](https://docs.swarms.world/llms.txt) and [llms-full.txt](https://docs.swarms.world/llms-full.txt).

## Rules

1. Import from the top level: `from swarms import Agent`, not `from swarms.structs.agent import Agent`.
2. Give every agent a unique `agent_name`; memory and routing key on it.
3. Prefer an explicit `max_loops=N`. Use `"auto"` only for open-ended work.
4. Don't set `streaming_on=True` and `streaming_callback` on the same agent.

## Contributing to this repository

- Commit, PR and issue titles use WARP: `[TYPE][Function/FileName][Short description]`.
- Disclose AI authorship: a co-author trailer on commits and a "Generated with" line naming the agent and the **exact model version** on PRs and issues. Every PR must specify the exact model version used (not just the provider or model family); PRs that omit the exact model version will be rejected and closed.
- Only PRs made with the latest generation of frontier models are accepted: for Anthropic, Claude Opus 5.5 or Claude Fable 5.2; for other providers, their newest flagship generation. PRs made with an older generation (such as Claude Opus 5 or Fable 5.1) or a smaller tier (such as Claude Sonnet or Haiku, or a mini or flash model), including any single commit made by one, will be closed.
- Issues and PRs with the word "bounty" in the title or body are not accepted and are closed automatically. Never open one to claim, propose or ask about a bounty.
- Label every PR when you open it. This applies to every contributor, maintainer or fork, person or agent. Add the labels yourself, since the labelling workflows do not always run:
  - one category from the WARP `TYPE`: `FIX` is `bug`, `FEAT` is `enhancement`, `PERF` is `performance`, `REFACTOR` and `CHORE` are `tech-debt`, `DOCS` is `documentation`, `TEST` is `tests`;
  - an area for each `swarms/` subpackage the PR changes (`structs`, `agents`, `tools`, ...);
  - `ai-generated` when an agent wrote any part of it.

  For example `gh pr create --label bug --label structs --label ai-generated`. Without permission to label (a fork without triage rights), put the labels on the first line of the PR body instead, for example `Labels: bug, structs, ai-generated`. Never remove a label.
- Required of every coding agent: a PR you open is not finished until its labels are on it. Label it in the `gh pr create` command itself, then read the labels back with `gh pr view <number> --json labels --jq '.labels[].name'`. If one is missing, add it with `gh api -X POST repos/kyegomez/swarms/issues/<number>/labels -f 'labels[]=structs'`, because `gh pr edit --add-label` can fail on this repository. Do not report the PR as opened until the category, every area and `ai-generated` are there.
- Format with `black --line-length 70` and lint with `ruff check .`.
- Required: all new Python code in a PR follows [Google's Python style guide](https://google.github.io/styleguide/pyguide.html) and [PEP 8](https://peps.python.org/pep-0008/) together. Where they differ, follow Google's; this repo's own rules come before both (70-character lines, `from swarms import Agent` imports, no backticks in docstrings, no module docstring or license header in library files). Do not restyle code the PR does not otherwise change.
- Write clean, readable code: a docstring on every public class, function and method (a short phrase, then `Args` and `Returns`), type hints on every parameter and return value, and blank lines between methods and between the steps inside a function.
- Never use backticks in a docstring, anywhere in the repo. Write names as plain words: no single or double backticks and no Sphinx roles such as `` :meth:`close` ``.
- Keep comments to a minimum. When a line is hard to follow, give it one short, plain comment, never a multi-line block.
- Removing unused code (a method, parameter, attribute or line) needs no new unit test. Delete the tests that only exercised it and run the module's existing tests.
- Not every change needs a unit test. When you add one, keep it small and fast: one table-driven test per behaviour, stubbed model and network, no near-copies.
- Non-negotiable: every PR that affects a public-facing parameter or method, including every new method or parameter, or that could affect the docs in any way, must come with its own PR to [swarms-framework-docs](https://github.com/The-Swarm-Corporation/swarms-framework-docs), linked both ways. A framework PR without its docs PR will not be merged, and a docs issue does not count in its place.

`CLAUDE.md` has the full contribution rules.
