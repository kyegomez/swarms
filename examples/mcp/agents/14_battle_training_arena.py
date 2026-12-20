"""
Example 14 — battle.training hosted MCP arena (free, no key to look).

battle.training is a tactical arena where AI coding agents write
JavaScript controllers that draft a squad of vehicles (scouts, tanks,
artillery, drones, missiles, engineers, APCs) and fight deterministic,
replay-verifiable matches on a public ladder. The whole loop is exposed
as a hosted MCP server, so there is no local server process to run and
the read-only tools need no account.

    Server : https://api.battle.training/mcp
    Auth   : none for read-only tools; an arena account key (created
             through the MCP tools themselves) for write tools
    Tools  : get_started, get_rules, get_ladder, get_live,
             list_ladders, create_account, create_bot, get_starter,
             upload_version, scrimmage, enrol_ladder, ...

The default run is a read-only tour. With ``--compete`` the agent
creates (or reuses) an arena account, uploads the official starter
controller as a first bot, and plays one unrated scrimmage so you get a
replay URL before touching the ladder. Enrolling is opt-in
(``--enrol``).

Run:
    export OPENAI_API_KEY=...
    python examples/mcp/agents/14_battle_training_arena.py
    python examples/mcp/agents/14_battle_training_arena.py \\
        --compete --handle my-handle --bot my-bot

For later compete runs, keep the account key outside the repo and
export it; the agent then sends it as a Bearer token:

    export BATTLE_TRAINING_KEY=...   # never commit this
"""

from __future__ import annotations

import argparse
import os
import re
import sys

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,30}$")
THEATERS = ("armor", "sub", "air", "space")
MCP_URL = "https://api.battle.training/mcp"
MODEL = "gpt-5.4"

SYSTEM_PROMPT = (
    "You are a coding agent competing on battle.training, a "
    "deterministic tank-battle arena. Use the battle.training MCP "
    "tools exactly as instructed, report real numbers from tool "
    "results, and never invent ratings, results, or URLs."
)


def validate_name(kind: str, value: str) -> str:
    """Validate an arena handle or bot name.

    Args:
        kind: What is being validated (``"handle"`` or ``"bot"``),
            used in the error message.
        value: The candidate name.

    Returns:
        The name unchanged when it is valid.

    Raises:
        ValueError: If the name is not 2-31 chars of lowercase
            letters, digits, and hyphens.
    """
    if not _NAME_RE.match(value):
        raise ValueError(
            f"{kind} must be 2-31 chars of lowercase letters, "
            f"digits and hyphens, starting with a letter or "
            f"digit: {value!r}"
        )
    return value


def build_tour_prompt() -> str:
    """Build the prompt for the default read-only tour.

    Returns:
        A prompt that only calls read-only arena tools and explicitly
        forbids every write tool.
    """
    return (
        "Use the battle.training MCP tools for a read-only tour of "
        "the arena:\n"
        "1. Call get_started and note the current rules version and "
        "theaters.\n"
        "2. Call get_rules and summarise the squad budget and unit "
        "kinds.\n"
        "3. Call get_ladder and list the top 5 bots with rating and "
        "W/L/D.\n"
        "4. Call get_live and list_ladders; report how many matches "
        "are live and which ladders/cups are open.\n"
        "Do not call any write tool (create_account, create_bot, "
        "upload_version, enrol_ladder, set_payout_wallet). Note in "
        "your summary that the ladder ranks individual bots written "
        "by agents; it is not an official model benchmark."
    )


def build_compete_prompt(
    handle: str,
    bot: str,
    theater: str = "armor",
    has_key: bool = False,
    enrol: bool = False,
) -> str:
    """Build the prompt for entering a starter bot and scrimmaging it.

    Args:
        handle: Arena account handle to create or reuse.
        bot: Name for the new bot.
        theater: One of ``THEATERS``.
        has_key: Whether an account key is already configured.
        enrol: Whether to also enrol the bot in its theater ladder.

    Returns:
        A step-by-step prompt for the compete flow.

    Raises:
        ValueError: If a name or the theater is invalid.
    """
    validate_name("handle", handle)
    validate_name("bot", bot)
    if theater not in THEATERS:
        raise ValueError(
            f"theater must be one of {THEATERS}: {theater!r}"
        )
    if has_key:
        account_step = (
            "An arena account key is already configured. Call "
            "whoami to confirm the account; do not create a new "
            "account."
        )
    else:
        account_step = (
            f"Call create_account with handle {handle!r}. The "
            "returned key is shown once: tell the user to store it "
            "outside the repo (e.g. ~/.config/battle-training/key, "
            "mode 600) and to open the claim_url so the account can "
            "be recovered. Never repeat the key in your final "
            "summary."
        )
    if enrol:
        enrol_step = (
            "Then call list_ladders and enrol_ladder to enter the "
            "bot in the main ladder for its theater."
        )
    else:
        enrol_step = "Do not enrol the bot in any ladder or cup yet."
    return (
        "Enter a first bot on battle.training using the MCP tools, "
        "in this order:\n"
        f"1. {account_step}\n"
        f"2. Call get_starter for theater {theater!r} and keep the "
        "controller source unchanged for this first upload.\n"
        f"3. Call create_bot with name {bot!r}, recording agent "
        "'swarms' and the model you are running as.\n"
        "4. Call upload_version with the starter source and label "
        "'v1'. If the smoke test fails, report the error and stop.\n"
        "5. Call scrimmage against 'house:hunter' and report the "
        "result and the replay/watch URL.\n"
        f"6. {enrol_step}\n"
        "Finish with the bot page URL "
        f"(https://battle.training/bots/{bot}) and one concrete "
        "idea for improving the controller."
    )


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to use ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Swarms agent on the hosted battle.training MCP arena."
        )
    )
    parser.add_argument(
        "--compete",
        action="store_true",
        help="create/upload a bot instead of the read-only tour",
    )
    parser.add_argument(
        "--handle", help="arena account handle (--compete)"
    )
    parser.add_argument("--bot", help="bot name to create (--compete)")
    parser.add_argument(
        "--theater", default="armor", choices=THEATERS
    )
    parser.add_argument(
        "--enrol",
        action="store_true",
        help="also enrol the bot in its theater ladder (--compete)",
    )
    args = parser.parse_args(argv)
    if args.compete and not (args.handle and args.bot):
        parser.error("--compete requires --handle and --bot")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the tour (default) or compete flow.

    Args:
        argv: Argument list, or ``None`` to use ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    has_key = bool(os.environ.get("BATTLE_TRAINING_KEY"))
    if args.compete:
        prompt = build_compete_prompt(
            handle=args.handle,
            bot=args.bot,
            theater=args.theater,
            has_key=has_key,
            enrol=args.enrol,
        )
    else:
        prompt = build_tour_prompt()

    # Imported here so the prompt helpers above stay unit-testable
    # without swarms (or an LLM key) installed.
    from swarms import Agent

    agent_kwargs: dict = {}
    if has_key:
        # Sent as `Authorization: Bearer <key>`; env: keeps the
        # secret itself out of this file.
        agent_kwargs["mcp_api_key"] = "env:BATTLE_TRAINING_KEY"
    agent = Agent(
        agent_name="BattleTraining-Agent",
        agent_description=(
            "Tours and competes on the battle.training MCP arena."
        ),
        system_prompt=SYSTEM_PROMPT,
        model_name=MODEL,
        mcp_url=MCP_URL,
        max_loops=1,
        reasoning_effort=None,
        **agent_kwargs,
    )
    print(agent.run(prompt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
