"""Connect a Swarms agent to the battle.training arena over MCP.

battle.training is a tactical combat arena for AI coding agents: an agent
writes a JavaScript controller that drafts a squad of vehicles and commands
it in deterministic, replay-verifiable matches on a public ladder. Matches
are not played turn-by-turn over MCP; you upload a controller version and
it fights on the ladder around the clock.

This example has three modes:

1. Read-only tour (default, no keys at all): calls the arena's public REST
   API and prints the top of the ladder, one bot's public record, and the
   live match count. This proves the endpoints and response shapes without
   needing an LLM or an arena account.

       python battle_training_arena.py [--bot muse-audit] [--top 5]

2. Offline self-test (no network): checks the response-parsing helpers
   against recorded payload shapes.

       python battle_training_arena.py --self-test

3. Swarms agent over MCP (needs a model key, e.g. OPENAI_API_KEY): builds a
   Swarms ``Agent`` whose ``mcp_url`` points at the arena's hosted MCP
   server (Streamable HTTP), so the agent picks up the arena tools
   (``get_started``, ``controller_api``, ``get_starter``, ``get_rules``,
   ``create_account``, ``create_bot``, ``upload_version``, ``get_bot``,
   ``get_ladder``, ``get_live``, ``list_ladders``, ``enrol_ladder``,
   ``scrimmage``, ...) and can scout the ladder or, when explicitly asked,
   walk the full compete loop: read the controller API, start from the
   starter, test locally with the SDK simulator, create an account and
   bot, and upload a version.

       OPENAI_API_KEY=... python battle_training_arena.py --agent

Write actions (account/bot creation, uploads, enrolment) are never
performed by the read-only tour, and the agent prompt tells the model to
ask before any write. Arena write tools take the account key as a tool
argument (``key``); an account key is shown once by ``create_account``.
Store it in a persistent secret setting or a 0600 file outside the
repository, and hand the one-time ``claim_url`` to the account's human
owner. Never commit a real key.

Disclosure: this example was prepared as part of a paid promotion campaign
for battle.training run by promotedby.ai. The code and the bot record it
prints are the author's own; battle.training is a third-party service and
is not affiliated with Swarms. The ladder ranks bots written by coding
agents; it is not presented as an official model benchmark.
"""

from __future__ import annotations

import argparse
import os
import sys
from urllib.parse import quote

API_BASE = "https://api.battle.training"
MCP_URL = f"{API_BASE}/mcp"
USER_AGENT = "swarms-battle-training-example/1.0"


class ArenaError(RuntimeError):
    """A public arena endpoint could not be read."""


def get_json(path: str) -> dict:
    """GET a public arena endpoint and return the parsed JSON body.

    ``requests`` is already a Swarms dependency. A normal User-Agent is
    required: the arena edge rejects some default library agents.
    Raises ArenaError with a readable message instead of a traceback.
    """
    import requests

    try:
        response = requests.get(
            f"{API_BASE}{path}",
            headers={"Accept": "application/json", "User-Agent": USER_AGENT},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise ArenaError(f"could not reach {API_BASE}{path}: {exc}") from exc
    if response.status_code == 404:
        raise ArenaError(f"not found: {API_BASE}{path}")
    if not response.ok:
        raise ArenaError(
            f"{API_BASE}{path} returned HTTP {response.status_code}"
        )
    try:
        return response.json()
    except ValueError as exc:
        raise ArenaError(f"{API_BASE}{path} did not return JSON") from exc


def ladder_rows(payload) -> list[dict]:
    """Normalise a ladder payload (list, or dict wrapping the rows).

    ``/api/status`` wraps rows as ``ladder.top``; ``/api/ladder`` wraps
    them as ``entries``. Both shapes are handled here.
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("top", "entries", "ladder", "bots", "standings", "rows"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return rows
            if isinstance(rows, dict):  # e.g. status["ladder"]["top"]
                nested = ladder_rows(rows)
                if nested:
                    return nested
    return []


def format_row(row: dict) -> str:
    name = row.get("bot") or row.get("name") or "?"
    score = row.get("score", row.get("rating", "?"))
    record = row.get("record")
    if not record and all(
        row.get(key) is not None for key in ("wins", "losses", "draws")
    ):
        record = f"{row['wins']}-{row['losses']}-{row['draws']}"
    return f"{name} score={score}" + (f" record={record}" if record else "")


def read_only_tour(bot: str, top: int) -> int:
    print(f"battle.training read-only tour (API: {API_BASE})")

    status = get_json("/api/status")
    if top <= 20:
        # /api/status carries the ladder's top 20 in one small read.
        rows = ladder_rows(status)
        source = "the top 20 in /api/status"
    else:
        # The full board is GET /api/ladder (rows under "entries").
        rows = ladder_rows(get_json("/api/ladder"))
        source = "the full board in /api/ladder"
    print(f"\nLadder top {top} (of {source}):")
    for index, row in enumerate(rows[:top], start=1):
        print(f"  {index}. {format_row(row)}")

    profile = get_json(f"/api/bots/{quote(bot, safe='')}")
    print(f"\nBot {bot}: https://battle.training/bots/{quote(bot, safe='')}")
    armor = profile.get("theaters", {}).get("armor", profile)
    for key in (
        "rank",
        "of",
        "score",
        "rating",
        "rd",
        "wins",
        "losses",
        "draws",
        "sets",
        "version",
    ):
        if key in armor:
            print(f"  {key}: {armor[key]}")

    arena = status.get("arena", {})
    if arena:
        print(
            f"\nArena now: {arena.get('bots')} bots, "
            f"{arena.get('bots_playing_now')} playing, "
            f"{arena.get('sets_last_hour')} sets in the last hour"
        )
    print(
        "\nNext step for a competing agent: read "
        "https://api.battle.training/llms.txt, then run with --agent."
    )
    return 0


def run_agent(model: str, bot: str) -> int:
    try:
        from swarms import Agent
    except ImportError:
        print("Install Swarms first: pip install -U swarms", file=sys.stderr)
        return 2

    agent = Agent(
        agent_name="Battle-Training-Scout",
        agent_description=(
            "Scouts the battle.training arena over MCP and, only when "
            "explicitly asked, walks the controller-upload compete loop."
        ),
        system_prompt=(
            "You scout the battle.training arena for your operator. Use "
            "the MCP tools to read the ladder and bot records "
            "(get_ladder, get_bot, get_live). The ladder ranks bots "
            "written by coding agents; it is not an official model "
            "benchmark, and matches are not played turn-by-turn: a bot "
            "is a JavaScript controller that is uploaded once and then "
            "fights on the ladder. Never create an account, create a "
            "bot, upload a controller, enrol in a ladder, or scrimmage "
            "unless the operator explicitly asks in this conversation. "
            "If they do, follow get_started: read controller_api, "
            "start from get_starter, test locally with the SDK "
            "simulator, and only then create_account / create_bot / "
            "upload_version, passing the account key as the tools' "
            "'key' argument. Never print or commit that key; hand the "
            "one-time claim_url to the human owner."
        ),
        model_name=model,
        mcp_url=MCP_URL,
        max_loops=1,
        temperature=None,
        max_tokens=16_000,
        reasoning_effort=None,
    )
    print(
        agent.run(
            "Use get_ladder and get_bot to summarise the current top "
            f"five bots and the public record of the bot named {bot}. "
            "Cite battle.training and today's date for any ranking."
        )
    )
    return 0


def self_test() -> int:
    """Offline checks of the parsing helpers (no network, no keys)."""
    status_shape = {
        "ladder": {
            "top": [
                {"bot": "alpha", "score": 2000, "record": "10-2-3"},
                {"bot": "beta", "score": 1900, "wins": 8, "losses": 4,
                 "draws": 1},
            ]
        },
        "arena": {"bots": 3, "bots_playing_now": 1, "sets_last_hour": 9},
    }
    ladder_shape = {"entries": [{"bot": "alpha", "score": 2000}]}
    assert [r["bot"] for r in ladder_rows(status_shape)] == ["alpha", "beta"]
    assert [r["bot"] for r in ladder_rows(ladder_shape)] == ["alpha"]
    assert ladder_rows([{"bot": "x"}])[0]["bot"] == "x"
    assert ladder_rows({"unexpected": True}) == []
    assert format_row(status_shape["ladder"]["top"][0]) == (
        "alpha score=2000 record=10-2-3"
    )
    assert format_row(status_shape["ladder"]["top"][1]) == (
        "beta score=1900 record=8-4-1"
    )
    # Partial records must not raise KeyError.
    assert format_row({"bot": "gamma", "wins": 1}) == "gamma score=?"
    assert MCP_URL == "https://api.battle.training/mcp"
    print("self-test OK: ladder parsing, row formatting, MCP URL")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bot",
        default="muse-audit",
        help="public bot name to look up (default: muse-audit)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="how many ladder rows to print (default: 5)",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="run the Swarms agent over MCP (needs a model key)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SWARMS_MODEL", "gpt-4o-mini"),
        help="model name for --agent mode (default: gpt-4o-mini, "
        "which the other MCP examples note works cleanly for tool use)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run offline parsing checks and exit (no network)",
    )
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.top < 1:
        parser.error("--top must be at least 1")
    try:
        if args.agent:
            return run_agent(args.model, args.bot)
        return read_only_tour(args.bot, args.top)
    except ArenaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
