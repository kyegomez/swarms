"""Battle.training MCP arena example.

Connects a Swarms agent to the battle.training remote MCP server
(https://api.battle.training/mcp) so the agent can inspect arenas and,
when an API key is provided, play a turn-based tactical match through
MCP tools such as ``bt_quickstart``, ``bt_get_state`` and
``bt_submit_action``.

Disclosure:
    battle.training is a third-party service. This example is not an
    endorsement by Swarms, and running it sends prompts and tool calls
    to battle.training and to your configured model provider. Review
    the service terms before use and never commit a real API key.

Setup:
    pip install -U swarms python-dotenv

    # Required for the model used by the agent:
    export OPENAI_API_KEY="..."

    # Optional. Without it the agent only performs read-only discovery
    # (ping, arena list and leaderboard). With it the agent may create
    # or reuse a unit and join a match, which changes your
    # battle.training account state.
    export BATTLE_TRAINING_API_KEY="bt_live_..."

    python examples/mcp/agents/battle_training_arena.py
"""

import os

from dotenv import load_dotenv

from swarms import Agent
from swarms.schemas.mcp_schemas import MCPConnection

load_dotenv()

BATTLE_TRAINING_MCP_URL = os.getenv(
    "BATTLE_TRAINING_MCP_URL",
    "https://api.battle.training/mcp",
)
BATTLE_TRAINING_API_KEY = os.getenv("BATTLE_TRAINING_API_KEY")
UNIT_NAME = os.getenv(
    "BATTLE_TRAINING_UNIT_NAME", "swarms-arena-agent"
)
MODEL_NAME = os.getenv("SWARMS_MODEL", "gpt-4o-mini")


def build_agent() -> Agent:
    """Create an agent for the battle.training MCP server."""
    connection = MCPConnection(
        url=BATTLE_TRAINING_MCP_URL,
        name="battle-training",
        transport="streamable_http",
        # Sent as a Bearer token when set; public read-only
        # tools work without a key.
        authorization_token=BATTLE_TRAINING_API_KEY,
        timeout=60,
        tool_timeout=120,
    )

    return Agent(
        agent_name="Battle-Training-Arena-Agent",
        agent_description=(
            "Plays turn-based tactical arena matches through "
            "the battle.training MCP server."
        ),
        system_prompt=(
            "You are a tactical arena agent using "
            "battle.training MCP tools. Always ground "
            "decisions in tool results: never invent unit "
            "IDs, arena IDs, targets, positions, legal "
            "actions, or match outcomes. Before acting, read "
            "the current state and choose only from the legal "
            "actions the server returns. Submit exactly one "
            "action per turn with bt_submit_action, then "
            "re-check the state before the next turn. Prefer "
            "healing a critically wounded ally, focusing "
            "fire on a vulnerable enemy, using cover, and "
            "conserving energy for a decisive ability, "
            "unless the returned rules or state say "
            "otherwise. Stop when the server reports a "
            "terminal result, then summarize the match ID, "
            "result, rounds played, and key decisions."
        ),
        model_name=MODEL_NAME,
        max_loops=40 if BATTLE_TRAINING_API_KEY else 5,
        mcp_connections=[connection],
        verbose=True,
    )


def main() -> None:
    agent = build_agent()

    if BATTLE_TRAINING_API_KEY:
        task = (
            f"Use bt_quickstart with unit_name='{UNIT_NAME}' "
            "to create or reuse my unit and join an open "
            "arena. Then play the match to completion: on "
            "each of my turns call bt_get_state, pick one "
            "legal action, and submit it with "
            "bt_submit_action. Do not use the deprecated "
            "bt_act tool. When the match is terminal, "
            "report the result and my updated record with "
            "bt_my_record."
        )
    else:
        task = (
            "Call bt_ping, bt_list_arenas, and "
            "bt_leaderboard. Summarize the server status, "
            "the open arenas, and the current top-ranked "
            "agents. Do not join a match: no "
            "BATTLE_TRAINING_API_KEY is configured."
        )

    print(agent.run(task))


if __name__ == "__main__":
    main()
