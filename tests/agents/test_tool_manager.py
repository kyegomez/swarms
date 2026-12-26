"""Calls to tools that an agent declares but whose caller reads the answer.

Structures such as GroupChat add a tool to an agent as a schema only. These
tests run the real structures and agents on a stubbed model.
"""

import asyncio
import json

import pytest
from litellm import ModelResponse
from litellm.types.utils import ModelResponseStream

from swarms import Agent
from swarms.agents.tree_of_thoughts import TreeOfThoughts
from swarms.structs.auction_swarm import AuctionSwarm
from swarms.structs.groupchat import RESPOND_TOOL, GroupChat
from swarms.structs.hierarchical_swarm import HierarchicalSwarm
from swarms.tools.mcp_manager import MCPManager

ANSWERS = {
    "respond": {"score": 0.9, "message": "hi"},
    "OrderBatch": {
        "plan": "p",
        "orders": [{"agent_name": "Worker", "task": "t"}],
    },
    "ProposeThoughts": {
        "thoughts": [{"content": "x", "is_final": True}]
    },
    "EvaluateThought": {"reasoning": "r", "score": 1.0},
    "FinalAnswer": {"answer": "42"},
}


def call(name, arguments):
    return {
        "id": f"id_{name}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def reply(params, calls):
    message = {"role": "assistant", "content": None}
    message.update(
        {"tool_calls": calls} if calls else {"content": "done"}
    )
    if not params.get("stream"):
        return ModelResponse(choices=[{"message": message}])
    message["tool_calls"] = [
        {**item, "index": index} for index, item in enumerate(calls)
    ]
    return iter(
        [
            ModelResponseStream(
                choices=[{"index": 0, "delta": message}]
            )
        ]
    )


@pytest.fixture
def model(monkeypatch):
    """Install a function from offered tool names to calls as the model."""

    def install(choose):
        def completion(**params):
            names = [
                tool.get("function", tool)["name"]
                for tool in params.get("tools") or []
            ]
            return reply(params, choose(names))

        async def acompletion(**params):
            return completion(**params)

        target = "swarms.utils.litellm_wrapper."
        monkeypatch.setattr(target + "completion", completion)
        monkeypatch.setattr(target + "acompletion", acompletion)

    return install


@pytest.fixture
def looked_up():
    return []


@pytest.fixture
def look(looked_up):
    def look(query: str) -> str:
        """Look something up.

        Args:
            query: What to look up.
        """
        looked_up.append(query)
        return "found it"

    return look


@pytest.fixture
def mcp_calls(monkeypatch):
    """Serve one MCP tool, post, and collect the names sent to it."""
    sent = []

    async def list_tools(self, connection, format="openai"):
        return [
            {
                "type": "function",
                "function": {"name": "post", "parameters": {}},
            }
        ]

    async def execute(self, response, output_type="dict"):
        sent.extend(item["function"]["name"] for item in response)
        return [{"result": "posted"} for _ in response]

    monkeypatch.setattr(MCPManager, "_alist_tools", list_tools)
    monkeypatch.setattr(MCPManager, "aexecute_tool_calls", execute)
    return sent


def make_agent(name, tools=None, **kwargs):
    return Agent(
        agent_name=name,
        tools=tools,
        max_loops=1,
        print_on=False,
        **kwargs,
    )


def run_groupchat(tools):
    chat = GroupChat(
        agents=[make_agent("A", tools), make_agent("B", tools)],
        max_loops=2,
        output_type="final",
    )
    return chat.run("Say hi.")


def run_hierarchy(tools):
    swarm = HierarchicalSwarm(
        agents=[make_agent("Worker")],
        director_settings={"tools": tools},
        director_feedback_on=False,
        output_type="dict",
    )
    return "Worker" in [turn["role"] for turn in swarm.run("Do it.")]


def run_tree(tools):
    return TreeOfThoughts(
        agent_kwargs={"tools": tools}, output_type="final"
    ).run("What is it?")


@pytest.mark.parametrize(
    "run, expected",
    [
        (run_groupchat, "hi"),
        (run_hierarchy, True),
        (run_tree, "42"),
    ],
)
def test_a_structure_reads_its_call_from_an_agent_with_tools(
    model, look, run, expected
):
    model(
        lambda names: [
            call(name, ANSWERS[name])
            for name in names
            if name in ANSWERS
        ][:1]
    )

    assert run([look]) == expected


def test_an_agent_with_tools_wins_an_auction_and_uses_them(
    model, look, looked_up
):
    def choose(names):
        if "bid" in names:
            confidence = 0.9 if "look" in names else 0.1
            return [
                call(
                    "bid",
                    {"confidence": confidence, "estimated_cost": 1},
                )
            ]
        return [call("look", {"query": "q"})] if names else []

    model(choose)
    auction = AuctionSwarm(
        agents=[make_agent("Expert", [look]), make_agent("Novice")],
        print_on=False,
    )

    result = auction.run("Do it.")

    assert (
        result[1]["content"] == "Bids: Expert=0.9000, Novice=0.1000"
    )
    assert looked_up == ["q"]
    assert "found it" in result[-1]["content"]


@pytest.mark.parametrize("mode", ["run", "arun", "streaming_on"])
@pytest.mark.parametrize(
    "has_look, has_mcp, called",
    [
        (True, False, ["respond"]),
        (True, False, ["respond", "look"]),
        (False, True, ["respond", "post"]),
        (True, True, ["respond"]),
    ],
)
def test_only_the_calls_an_agent_can_run_are_run(
    model, mcp_calls, look, looked_up, has_look, has_mcp, called, mode
):
    arguments = {**ANSWERS, "look": {"query": "q"}, "post": {}}
    turn = [call(name, arguments[name]) for name in called]
    model(lambda names: turn if "respond" in names else [])
    agent = make_agent(
        "A",
        [look] if has_look else None,
        tools_list_dictionary=[RESPOND_TOOL],
        mcp_url="http://stub/mcp" if has_mcp else None,
        streaming_on=mode == "streaming_on",
    )

    if mode == "arun":
        asyncio.run(agent.arun("Go."))
    else:
        agent.run("Go.")

    history = agent.short_memory.conversation_history
    row = next(row for row in history if "tool_results" in row)
    answered = [
        item["function"]["name"]
        for item in row["tool_calls"]
        if item["id"] in row["tool_results"]
    ]
    assert len(row["tool_calls"]) == len(called)
    assert answered == called[1:]
    assert "Error" not in str(row["tool_results"])
    assert looked_up == (["q"] if "look" in called else [])
    assert mcp_calls == (["post"] if "post" in called else [])
    if len(called) == 1:
        assert history[-1] is row


@pytest.mark.parametrize("use_arun", [False, True])
def test_a_tool_nobody_declared_still_reports_the_error(
    model, look, use_arun
):
    model(lambda names: [call("missing", {})])
    agent = make_agent(
        "A", [look], tools_list_dictionary=[RESPOND_TOOL]
    )

    output = (
        asyncio.run(agent.arun("Go."))
        if use_arun
        else agent.run("Go.")
    )

    assert "Function missing not found in tools" in output
