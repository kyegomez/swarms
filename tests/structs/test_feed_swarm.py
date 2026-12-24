"""Offline tests for FeedSwarm."""

import time

import pytest

from swarms.structs.feed_swarm import FeedSwarm
from swarms.structs.feed_swarm_utils import (
    FeedItem,
    PersonalFeed,
    is_substantive_edit,
    keyword_score,
)


class FakeMemory:
    """Stand-in for an agent's short memory."""

    def __init__(self):
        self.entries = []
        self.final = None

    def add(self, role=None, content=None, **kwargs):
        self.entries.append({"role": role, "content": content})

    def get_final_message_content(self):
        return self.final


class FakeAgent:
    """Scripted agent: each step is a text reply, a tool call or a callable."""

    scripts: dict = {}
    built: dict = {}

    def __init__(
        self,
        agent_name="agent",
        agent_description="",
        system_prompt="",
        tools=None,
        tools_list_dictionary=None,
        stopping_func=None,
        max_loops=1,
        output_type="final",
        reasoning_prompt_on=True,
        tool_retry_attempts=3,
    ):
        self.agent_name = agent_name
        self.agent_description = agent_description
        self.system_prompt = system_prompt
        self.tools = tools
        self.tools_list_dictionary = tools_list_dictionary
        self.stopping_func = stopping_func
        self.max_loops = max_loops
        self.short_memory = FakeMemory()
        self.turns = []
        self.results = []
        self.script = list(FakeAgent.scripts.get(agent_name, []))
        FakeAgent.built[agent_name] = self

    def run(self, task=None, img=None):
        self.turns.append(task)

        while True:
            step = self.script.pop(0) if self.script else "done"

            if callable(step):
                step()
                continue

            if isinstance(step, tuple):
                name, arguments = step
                tool = next(
                    t for t in self.tools if t.__name__ == name
                )
                self.results.append(tool(**arguments))
                response = [
                    {
                        "function": {
                            "name": name,
                            "arguments": arguments,
                        }
                    }
                ]
            else:
                response = self.short_memory.final = step

            if self.stopping_func(response):
                return response


@pytest.fixture(autouse=True)
def fake_agents(monkeypatch):
    """Replace Agent with FakeAgent."""
    FakeAgent.scripts, FakeAgent.built = {}, {}
    monkeypatch.setattr("swarms.structs.feed_swarm.Agent", FakeAgent)


def make_swarm(scripts, scorer=None, roles=None, **kwargs):
    """Build a swarm of scripted agents, scored by keywords unless a scorer is given."""
    FakeAgent.scripts = scripts
    kwargs.setdefault("timeout", 5.0)
    return FeedSwarm(
        agents=[
            FakeAgent(
                agent_name=name,
                agent_description=(roles or {}).get(name, ""),
            )
            for name in scripts
        ],
        scorer=scorer,
        scorer_model_name=None,
        **kwargs,
    )


def wait_for(condition):
    """Build a script step that blocks until the condition holds."""

    def step():
        deadline = time.monotonic() + 3
        while not condition():
            assert time.monotonic() < deadline, "condition never held"
            time.sleep(0.005)

    return step


def unread(swarm, name):
    """Build a step that waits for a post to reach an agent's feed."""
    return wait_for(lambda: swarm._episode.members[name].feed.items)


def item(post_id, score, urgent=False, reason="scored", at=0.0):
    return FeedItem(post_id, score, urgent, reason, at)


def test_personal_feed_orders_dedupes_and_caps():
    feed = PersonalFeed(capacity=3)

    assert feed.add(item("p1", 0.8))
    assert feed.add(item("p2", 1.2))
    assert not feed.add(item("p2", 1.9)), "already queued"
    assert feed.add(item("p3", 1.9, urgent=True))
    assert feed.add(
        item("p4", 1.0)
    ), "p1 is dropped as least relevant"
    assert [entry.post_id for entry in feed.pop(2)] == ["p3", "p2"]
    assert not feed.add(item("p3", 1.9, urgent=True)), "already read"
    assert feed.add(item("p3", 1.9, urgent=True), resurface=True)
    assert [entry.post_id for entry in feed.pop(5)] == ["p3", "p4"]


def test_personal_feed_interrupts_only_when_due():
    feed = PersonalFeed()
    assert feed.due(now=0, loops_since_board=9) is None

    feed.add(item("p1", 1.0, at=0))
    assert (
        feed.due(now=0, loops_since_board=1) is None
    ), "still in flow"
    assert feed.due(now=0, loops_since_board=3) == "nudge"

    feed.last_nudge_at, feed.new_arrivals = 0, 0
    feed.add(item("p2", 1.0, at=10))
    assert (
        feed.due(now=10, loops_since_board=9) is None
    ), "nudged a moment ago"
    assert feed.due(now=61, loops_since_board=9) == "nudge"

    feed.add(item("p3", 1.9, urgent=True, at=61))
    assert feed.due(now=61, loops_since_board=0) == "urgent"

    feed.pop(1, urgent_only=True)
    feed.last_urgent_at = 61
    feed.add(item("p4", 1.9, urgent=True, at=62))
    assert feed.due(now=62, loops_since_board=0) is None, "urgent gap"
    feed.add(item("p5", 2.0, urgent=True, reason="mention", at=62))
    assert (
        feed.due(now=62, loops_since_board=0) == "urgent"
    ), "a mention never waits"


def test_personal_feed_asks_for_a_bigger_batch_when_busy():
    feed = PersonalFeed()

    for index in range(10):
        feed.add(item(f"p{index}", 1.0, at=index))

    assert feed.batch_threshold(now=10) == 5
    assert (
        feed.batch_threshold(now=400) == 1
    ), "old arrivals no longer count"


@pytest.mark.parametrize(
    "post, profile, low, high",
    [
        (
            "The lexer drops unary minus tokens",
            "- A | role: lexer and tokens",
            0.65,
            2.0,
        ),
        (
            "The lexer drops unary minus tokens",
            "- B | role: billing invoices",
            0.0,
            0.0,
        ),
        ("", "- C | role: anything", 0.0, 0.0),
    ],
)
def test_keyword_score(post, profile, low, high):
    assert low <= keyword_score(post, profile) <= high


@pytest.mark.parametrize(
    "before, after, substantive",
    [
        (
            "The parser passes all the grammar tests now",
            "The parser passes all the grammar tests now.",
            False,
        ),
        (
            "The parser passes all the grammar tests now",
            "The parser fails every grammar test and blocks the release",
            True,
        ),
    ],
)
def test_is_substantive_edit(before, after, substantive):
    assert is_substantive_edit(before, after) is substantive


def test_post_reaches_only_the_agent_it_matters_to():
    def scorer(post, profiles):
        return {name: 2.0 * (name == "Parser") for name in profiles}

    swarm = make_swarm(
        {
            "Writer": [
                ("post_to_board", {"content": "Grammar changed"})
            ],
            "Parser": ["waiting", "adapted"],
            "Other": ["waiting"],
        },
        scorer=scorer,
    )

    out = swarm.run("Build it")
    parser, other = (
        FakeAgent.built["Parser"],
        FakeAgent.built["Other"],
    )

    assert (
        "[p1] Writer | urgent: scored\nGrammar changed"
        in parser.turns[1]
    )
    assert other.turns == ["Build it"]
    assert (
        swarm.stats["filtered"] == 1
        and swarm.stats["filter_rate"] == 0.5
    )
    assert swarm.stats["wakes"] == 1 and swarm.stats["urgent"] == 1
    assert swarm.posts[0]["id"] == "p1"
    assert swarm.results == {
        "Writer": "done",
        "Parser": "adapted",
        "Other": "waiting",
    }
    assert [m["role"] for m in out] == [
        "Writer",
        "Writer",
        "Parser",
        "Other",
    ]


def test_mention_and_reply_are_urgent_without_scoring():
    asked = []

    def scorer(post, profiles):
        asked.append(sorted(profiles))
        return dict.fromkeys(profiles, 0.0)

    swarm = make_swarm(
        {
            "Writer": [
                ("post_to_board", {"content": "@Parser check this"}),
                "posted",
                "thanks",
            ],
            "Parser": [],
            "Other": ["waiting"],
        },
        scorer=scorer,
    )
    FakeAgent.scripts["Parser"] = [
        "waiting",
        wait_for(
            lambda: swarm._episode.members["Writer"].status == "idle"
        ),
        ("post_to_board", {"content": "Checked", "reply_to": "p1"}),
    ]

    swarm.run("Build it")

    assert "urgent: mention" in FakeAgent.built["Parser"].turns[1]
    assert (
        "[p2] Parser, replying to p1 | urgent: reply"
        in FakeAgent.built["Writer"].turns[1]
    )
    assert asked == [
        ["Other"],
        ["Other"],
    ], "the scorer never saw the mentioned agent or the parent's author"
    assert FakeAgent.built["Other"].turns == ["Build it"]


def test_routine_post_waits_for_check_feed_and_is_shown_once():
    swarm = make_swarm(
        {
            "Writer": [("post_to_board", {"content": "FYI"})],
            "Reader": [],
        },
        scorer=lambda post, profiles: dict.fromkeys(profiles, 1.0),
    )
    FakeAgent.scripts["Reader"] = [
        unread(swarm, "Reader"),
        ("check_feed", {}),
        ("check_feed", {}),
    ]

    swarm.run("Build it")
    reader = FakeAgent.built["Reader"]

    assert reader.turns == [
        "Build it"
    ], "a routine post does not wake or interrupt"
    assert reader.results == ["[p1] Writer\nFYI", "No unread posts."]
    assert (
        swarm.stats["feed_reads"] == 2
        and swarm.stats["nonempty_feed_reads"] == 1
    )


def test_working_agent_gets_one_nudge_between_calls():
    swarm = make_swarm(
        {
            "Writer": [("post_to_board", {"content": "FYI"})],
            "Reader": [],
        },
        scorer=lambda post, profiles: dict.fromkeys(profiles, 1.0),
    )
    FakeAgent.scripts["Reader"] = (
        [unread(swarm, "Reader")]
        + [("search_board", {"query": "zzz"})] * 5
        + [("check_feed", {})]
    )
    swarm.agents[1].tools = None

    swarm.run("Build it")
    notices = FakeAgent.built["Reader"].short_memory.entries

    assert (
        notices == []
    ), "a search resets the flow counter, so no nudge yet"

    def noop() -> str:
        return "ok"

    swarm.agents[1].tools = [noop]
    FakeAgent.scripts["Reader"] = (
        [unread(swarm, "Reader")]
        + [("noop", {})] * 5
        + [("check_feed", {})]
    )
    swarm.run("Build it")
    notices = FakeAgent.built["Reader"].short_memory.entries

    assert notices == [
        {
            "role": "FeedSwarm",
            "content": "You have 1 unread post in your feed. Call check_feed to read it.",
        }
    ]
    assert swarm.stats["nudges"] == 1
    assert (
        FakeAgent.built["Reader"]
        .results[-1]
        .startswith("[p1] Writer")
    )


def test_scorer_failure_falls_back_to_keywords():
    def scorer(post, profiles):
        raise RuntimeError("scorer down")

    swarm = make_swarm(
        {
            "Writer": [
                (
                    "post_to_board",
                    {"content": "lexer tokens unary minus broken"},
                )
            ],
            "Lexer": [],
            "Billing": ["waiting"],
        },
        scorer=scorer,
        roles={
            "Lexer": "lexer tokens unary minus",
            "Billing": "invoices",
        },
    )
    FakeAgent.scripts["Lexer"] = [
        unread(swarm, "Lexer"),
        ("check_feed", {}),
    ]

    swarm.run("Build it")

    assert (
        FakeAgent.built["Lexer"].results[0].startswith("[p1] Writer")
    )
    assert (
        swarm.stats["scorer_fallbacks"] == 1
        and swarm.stats["filtered"] == 1
    )


def test_agent_added_during_a_run_catches_up_on_earlier_posts():
    swarm = make_swarm({"Writer": []})
    late = FakeAgent(
        agent_name="Late",
        agent_description="lexer tokens unary minus",
    )
    FakeAgent.scripts = {
        "Writer": [
            (
                "post_to_board",
                {"content": "lexer tokens unary minus broken"},
            ),
            lambda: swarm.add_agent(late),
        ],
        "Late": [unread(swarm, "Late"), ("check_feed", {})],
    }

    swarm.run("Build it")

    assert (
        FakeAgent.built["Late"].results[0].startswith("[p1] Writer")
    )
    assert swarm.stats["seeded"] == 1 and swarm.stats["agents"] == 2

    with pytest.raises(ValueError, match="unique name"):
        swarm.add_agent(FakeAgent(agent_name="Late"))


@pytest.mark.parametrize(
    "feed_mode, reader_turns, has_check_feed",
    [("broadcast", 2, False), ("pull", 1, False), ("feed", 1, True)],
)
def test_feed_modes(feed_mode, reader_turns, has_check_feed):
    swarm = make_swarm(
        {
            "Writer": [("post_to_board", {"content": "FYI"})],
            "Reader": ["waiting"],
        },
        feed_mode=feed_mode,
    )

    swarm.run("Build it")
    reader = FakeAgent.built["Reader"]

    assert len(reader.turns) == reader_turns
    assert (
        "check_feed" in [t.__name__ for t in reader.tools]
    ) is has_check_feed
    assert swarm.stats["evaluated"] == (
        1 if feed_mode == "feed" else 0
    )


def test_edit_resurfaces_only_a_real_change():
    swarm = make_swarm(
        {
            "Writer": [
                (
                    "post_to_board",
                    {
                        "content": "The parser passes all the grammar tests now"
                    },
                ),
                (
                    "edit_post",
                    {
                        "post_id": "p1",
                        "content": "The parser passes all the grammar tests now.",
                    },
                ),
                (
                    "edit_post",
                    {
                        "post_id": "p1",
                        "content": "The parser fails every grammar test",
                    },
                ),
                ("edit_post", {"post_id": "p9", "content": "x"}),
            ],
            "Reader": [
                (
                    "edit_post",
                    {"post_id": "p1", "content": "mine now"},
                )
            ],
        },
        scorer=lambda post, profiles: dict.fromkeys(profiles, 0.0),
    )
    FakeAgent.scripts["Reader"].insert(
        0, wait_for(lambda: swarm._episode.posts)
    )

    swarm.run("Build it")
    results = FakeAgent.built["Writer"].results

    assert "minor" in results[1] and "new text" in results[2]
    assert results[3] == "No post 'p9'."
    assert FakeAgent.built["Reader"].results == [
        "You can only edit your own posts."
    ]
    assert swarm.posts[0]["edited"] and swarm.stats["evaluated"] == 2


def test_run_leaves_the_callers_agents_unchanged_and_caps_model_calls():
    swarm = make_swarm(
        {"Looper": [("search_board", {})] * 50}, max_loops=4
    )
    source = swarm.agents[0]

    swarm.run("Build it")

    assert source.tools is None and source.stopping_func is None
    assert source.turns == []
    assert (
        FakeAgent.built["Looper"]
        .turns[1]
        .startswith("The run is ending")
    )
    assert swarm.stats["model_calls"] == {
        "Looper": 5
    }, "four, then one to give its result"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"agents": []}, "cannot be None or empty"),
        ({"agents": [object()]}, "must be an Agent instance"),
        ({"feed_mode": "push"}, "feed_mode must be one of"),
        ({"max_loops": 0}, "max_loops"),
        ({"queue_threshold": 1.8}, "Thresholds"),
    ],
)
def test_bad_settings_are_rejected(kwargs, message):
    config = {
        "agents": [FakeAgent(agent_name="A")],
        "scorer_model_name": None,
    }
    config.update(kwargs)

    with pytest.raises(ValueError, match=message):
        FeedSwarm(**config)

    with pytest.raises(ValueError, match="unique name"):
        FeedSwarm(
            agents=[
                FakeAgent(agent_name="A"),
                FakeAgent(agent_name="A"),
            ],
            scorer_model_name=None,
        )


def test_missing_decision_model_key_says_how_to_run_without_one(
    monkeypatch,
):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="scorer_model_name=None"):
        FeedSwarm(agents=[FakeAgent(agent_name="A")])
