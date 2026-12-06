"""
Offline pytest suite for the turn-based, self-selecting GroupChat.

The previous file was a live-LLM script converted to ``test_*.py``
naming: every test took a ``report`` parameter that exists nowhere as a
fixture, so all five errored at collection and GroupChat had zero
working coverage (#2059). These tests drive the real GroupChat
scheduling loop with scripted agents instead — no model, no API key, no
network.

A scripted agent returns a canned ``respond(score, message)`` tool call
in either shape the provider path produces: the tool-call list, or its
repr — the string form an agent with the default ``output_type`` hands
back, which is exactly the case that previously went silent.
"""

import json
import threading
from unittest.mock import MagicMock

import litellm
import pytest

from swarms import Agent
from swarms.structs.groupchat import (
    GroupChat,
    RESPOND_CHOICE,
    RESPOND_TOOL,
    _extract_args,
)
from swarms.utils.litellm_wrapper import LiteLLM

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def respond_call(score, message):
    """A ``respond()`` tool call shaped like parsed provider output."""
    return [
        {
            "function": {
                "name": "respond",
                "arguments": json.dumps(
                    {"score": score, "message": message}
                ),
            }
        }
    ]


class ScriptedAgent:
    """Stands in for ``Agent``: bids are canned, not model-driven.

    Carries ``RESPOND_TOOL`` so ``auto_equip`` leaves it untouched, and
    accepts the ``run(task=..., messages=...)`` contract the chat uses.
    Once its scripted bids run out it bids ``(0.0, "")`` — a silent
    agent — so every test ends on a natural lull instead of hanging.
    """

    def __init__(self, name, bids=(), as_string=False):
        self.agent_name = name
        self.tools_list_dictionary = [RESPOND_TOOL]
        self._bids = list(bids)
        self._as_string = as_string
        self.calls = 0

    def run(self, task=None, *args, **kwargs):
        self.calls += 1
        if self._bids:
            score, message = self._bids.pop(0)
        else:
            score, message = 0.0, ""
        output = respond_call(score, message)
        return repr(output) if self._as_string else output


class BareAgent(ScriptedAgent):
    """A scripted agent that does NOT yet carry the respond tool."""

    def __init__(self, name, bids=()):
        super().__init__(name, bids)
        self.tools_list_dictionary = []
        self.llm = None

    def llm_handling(self):
        return self.llm


def make_chat(agents, **kwargs):
    kwargs.setdefault("max_loops", 10)
    return GroupChat(agents=agents, **kwargs)


def roles(chat):
    return [
        message["role"]
        for message in chat.conversation.conversation_history
    ]


def contents(chat):
    return [
        message["content"]
        for message in chat.conversation.conversation_history
    ]


# --------------------------------------------------------------------------
# _extract_args — the bid-parsing path that silently ended chats when
# it could not handle a provider's output shape
# --------------------------------------------------------------------------


class TestExtractArgs:
    def test_parses_the_tool_call_list_form(self):
        score, message = _extract_args(respond_call(0.8, "hello"))
        assert score == pytest.approx(0.8)
        assert message == "hello"

    def test_parses_a_single_dict(self):
        score, message = _extract_args(respond_call(0.6, "hi")[0])
        assert score == pytest.approx(0.6)
        assert message == "hi"

    def test_parses_the_string_repr_form(self):
        """An agent with the default output_type hands back the repr of
        the tool-call list. Treating it as unparseable made every bid
        (0.0, "") and ended the chat on turn one.
        """
        raw = repr(respond_call(0.84, "a real message"))
        score, message = _extract_args(raw)
        assert score == pytest.approx(0.84)
        assert message == "a real message"

    def test_arguments_already_a_dict(self):
        call = {
            "function": {
                "name": "respond",
                "arguments": {"score": 0.5, "message": "m"},
            }
        }
        assert _extract_args([call]) == (0.5, "m")

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            [],
            {},
            "not a tool call",
            "[unbalanced",
            {"function": {}},
            {"no_function": True},
            [{"function": {"name": "respond", "arguments": "{bad"}}],
        ],
    )
    def test_invalid_output_is_a_silent_decision(self, bad):
        assert _extract_args(bad) == (0.0, "")

    def test_score_is_clamped_into_range(self):
        assert _extract_args(respond_call(1.7, "m"))[0] == 1.0
        assert _extract_args(respond_call(-0.5, "m"))[0] == 0.0
        for score in (float("nan"), float("inf"), float("-inf")):
            assert _extract_args(respond_call(score, "m"))[0] == 0.0

    def test_non_numeric_score_defaults_to_zero(self):
        call = {
            "function": {
                "name": "respond",
                "arguments": json.dumps(
                    {"score": "loud", "message": "m"}
                ),
            }
        }
        assert _extract_args([call])[0] == 0.0

    def test_message_is_stripped(self):
        _, message = _extract_args(respond_call(0.5, "  padded  "))
        assert message == "padded"


# --------------------------------------------------------------------------
# constructor validation
# --------------------------------------------------------------------------


class TestConstructorValidation:
    def test_empty_agent_list_is_rejected(self):
        with pytest.raises(ValueError, match="at least 2"):
            GroupChat(agents=[])

    def test_a_single_agent_is_rejected(self):
        with pytest.raises(ValueError, match="at least 2"):
            GroupChat(agents=[ScriptedAgent("Solo")])

    def test_none_agents_raise_value_error_not_type_error(self):
        """`agents` defaults to None; the documented contract is
        ValueError, not a TypeError from len(None)."""
        with pytest.raises(ValueError, match="at least 2"):
            GroupChat(agents=None)

    def test_auto_equip_injects_the_respond_tool(self):
        bare_a, bare_b = BareAgent("A"), BareAgent("B")
        make_chat([bare_a, bare_b])

        for agent in (bare_a, bare_b):
            names = [
                tool["function"]["name"]
                for tool in agent.tools_list_dictionary
            ]
            assert "respond" in names

    def test_auto_equip_false_leaves_agents_alone(self):
        bare_a, bare_b = BareAgent("A"), BareAgent("B")
        make_chat([bare_a, bare_b], auto_equip=False)

        assert bare_a.tools_list_dictionary == []
        assert bare_b.tools_list_dictionary == []

    def test_agents_already_equipped_are_not_double_equipped(self):
        agent_a = ScriptedAgent("A")
        make_chat([agent_a, ScriptedAgent("B")])

        assert agent_a.tools_list_dictionary == [RESPOND_TOOL]


# --------------------------------------------------------------------------
# scheduling — one speaker per turn, lull, cap, recency
# --------------------------------------------------------------------------


class HistoryAgent(ScriptedAgent):
    """Prefixes the history to its reply unless output_type is final."""

    def __init__(self, name, bids=()):
        super().__init__(name, bids)
        self.output_type = "str-all-except-first"

    def run(self, task=None, *args, **kwargs):
        output = super().run(task, *args, **kwargs)
        if self.output_type == "final":
            return output
        return f"User: {task}\n\n{self.agent_name}: {output!r}"


class TestBidOutputType:
    def test_bids_parse_whatever_the_agents_output_type(self):
        speaker = HistoryAgent("A", [(0.9, "a real reply")])
        chat = make_chat([speaker, HistoryAgent("B")])
        chat.run("topic")

        assert roles(chat)[:2] == ["User", "A"]
        assert speaker.output_type == "str-all-except-first"


class TestPostHooks:
    def test_before_post_edits_the_posted_reply(self):
        eager = ScriptedAgent("Eager", [(0.9, "raw reply")])
        shy = ScriptedAgent("Shy", [(0.6, "shy")])

        chat = make_chat(
            [eager, shy],
            before_post=lambda sender, reply: reply.upper(),
        )
        chat.run("topic")

        assert "RAW REPLY" in contents(chat)

    def test_a_dropped_reply_passes_the_floor_to_the_next_best_bid(
        self,
    ):
        eager = ScriptedAgent("Eager", [(0.9, "eager speaks")])
        shy = ScriptedAgent("Shy", [(0.6, "shy speaks")])

        chat = make_chat(
            [eager, shy],
            before_post=lambda sender, reply: (
                None if sender == "Eager" else reply
            ),
        )
        chat.run("topic")

        assert "eager speaks" not in contents(chat)
        assert "shy speaks" in contents(chat)

    def test_after_post_sees_each_posted_reply(self):
        seen = []
        chat = make_chat(
            [
                ScriptedAgent("Eager", [(0.9, "eager speaks")]),
                ScriptedAgent("Shy", [(0.6, "shy")]),
            ],
            after_post=lambda sender, reply: seen.append(
                (sender, reply)
            ),
        )
        chat.run("topic")

        assert seen == [("Eager", "eager speaks")]


class TestScheduling:
    def test_the_highest_bidder_takes_the_floor(self):
        eager = ScriptedAgent("Eager", [(0.9, "eager speaks")])
        shy = ScriptedAgent("Shy", [(0.6, "shy speaks")])

        make_chat_ = make_chat([eager, shy])
        make_chat_.run("topic")

        assert roles(make_chat_)[:2] == ["User", "Eager"]
        assert "eager speaks" in contents(make_chat_)
        assert "shy speaks" not in contents(make_chat_)

    def test_every_agent_is_asked_each_turn(self):
        agents = [
            ScriptedAgent("A", [(0.9, "a")]),
            ScriptedAgent("B", [(0.6, "b")]),
            ScriptedAgent("C", [(0.6, "c")]),
        ]
        make_chat(agents).run("topic")

        # Turn 1: everyone bids. Turn 2: everyone bids again and the
        # exhausted scripts fall silent, ending the chat on a lull.
        assert all(agent.calls >= 1 for agent in agents)

    def test_every_bid_runs_at_once(self):
        roster_size = 64
        barrier = threading.Barrier(roster_size, timeout=5)

        class BarrierAgent(ScriptedAgent):
            def run(self, task=None, *args, **kwargs):
                barrier.wait()
                return super().run(task, *args, **kwargs)

        agents = [BarrierAgent(f"A{i}") for i in range(roster_size)]
        make_chat(agents).run("topic")

        assert not barrier.broken
        assert all(agent.calls == 1 for agent in agents)

    def test_a_lull_ends_the_chat(self):
        quiet = [
            ScriptedAgent("A", [(0.2, "murmur")]),
            ScriptedAgent("B", [(0.1, "whisper")]),
        ]
        chat = make_chat(quiet, threshold=0.5)
        chat.run("anything to add?")

        assert roles(chat) == ["User"]

    def test_an_empty_message_never_posts(self):
        chat = make_chat(
            [
                ScriptedAgent("A", [(0.99, "")]),
                ScriptedAgent("B", [(0.98, "")]),
            ]
        )
        chat.run("topic")

        assert roles(chat) == ["User"]

    def test_max_loops_caps_total_messages(self):
        chatty = [
            ScriptedAgent("A", [(0.9, f"a{i}") for i in range(9)]),
            ScriptedAgent("B", [(0.6, f"b{i}") for i in range(9)]),
        ]
        chat = make_chat(chatty, max_loops=4, recency_penalty=0.0)
        chat.run("go")

        # The user task counts as the first message.
        assert len(roles(chat)) == 4

    def test_recency_penalty_passes_the_floor_around(self):
        # Window 1 hands turn 2 to B; window 0 adds no penalty, so A keeps it.
        for window, expected in [(1, "ABA"), (0, "AAA")]:
            agent_a = ScriptedAgent(
                "A", [(0.8, f"a{i}") for i in range(3)]
            )
            agent_b = ScriptedAgent(
                "B", [(0.7, f"b{i}") for i in range(3)]
            )
            chat = make_chat(
                [agent_a, agent_b],
                max_loops=4,
                threshold=0.5,
                recency_penalty=0.3,
                recency_window=window,
            )
            chat.run("debate")
            assert roles(chat) == ["User", *expected]

        with pytest.raises(ValueError):
            make_chat([agent_a, agent_b], recency_window=-1)

    def test_string_form_bids_still_speak(self):
        """End to end over the repr path: the exact configuration that
        used to leave every agent silent must post a message."""
        eager = ScriptedAgent(
            "Eager", [(0.9, "parsed from repr")], as_string=True
        )
        shy = ScriptedAgent("Shy", as_string=True)

        chat = make_chat([eager, shy])
        chat.run("topic")

        assert "parsed from repr" in contents(chat)

    def test_a_failing_agent_is_treated_as_silent(self):
        class ExplodingAgent(ScriptedAgent):
            def run(self, task=None, *args, **kwargs):
                raise RuntimeError("provider outage")

        eager = ScriptedAgent("Eager", [(0.9, "still works")])
        chat = make_chat([ExplodingAgent("Broken"), eager])
        chat.run("topic")

        assert "still works" in contents(chat)

    @pytest.mark.parametrize(
        "agent_kwargs, sent_choice",
        [({}, RESPOND_CHOICE), ({"reasoning_effort": "low"}, "auto")],
    )
    def test_bids_force_respond_and_log_each_reply_when_verbose(
        self, monkeypatch, agent_kwargs, sent_choice
    ):
        sent = []

        def completion(**params):
            sent.append(params["tool_choice"])
            return litellm.completion(
                **params, mock_response="Just text."
            )

        log = MagicMock()
        monkeypatch.setattr(
            "swarms.utils.litellm_wrapper.completion", completion
        )
        monkeypatch.setattr(
            "swarms.structs.serialization.logger", log
        )
        agents = [
            Agent(
                agent_name=name,
                model_name="gpt-4o-mini",
                max_loops=1,
                print_on=False,
                **agent_kwargs,
            )
            for name in ("A", "B")
        ]
        GroupChat(agents=agents, verbose=True).run("topic")
        agents[0].run("again")

        assert sent[:2] == [sent_choice, sent_choice]
        assert sent[-1] == "auto"
        assert "A bid 0.00, returned: 'Just text.'" in str(
            log.mock_calls
        )
        assert "B bid 0.00, returned: 'Just text.'" in str(
            log.mock_calls
        )

    def test_score_only_bids_ask_only_the_winner_for_a_reply(self):
        class ToolAgent(ScriptedAgent):
            def __init__(self, name, bids):
                super().__init__(name, bids)
                self.llm = LiteLLM(
                    model_name="gpt-4o-mini",
                    tools_list_dictionary=[RESPOND_TOOL],
                )
                self.asked = []

            def run(self, task=None, *args, **kwargs):
                tool = self.llm.tools_list_dictionary[0]["function"]
                self.asked.append(tool["parameters"]["required"])
                return super().run(task, *args, **kwargs)

        winner = ToolAgent("A", [(0.9, ""), (0.0, "full reply")])
        other = ToolAgent("B", [(0.6, "")])
        chat = make_chat([winner, other], score_only_bids=True)
        chat.run("topic")

        bid, floor = ["score"], ["score", "message"]
        assert contents(chat) == ["topic", "full reply"]
        assert winner.asked == [bid, floor, bid]
        assert winner.llm.tools_list_dictionary == [RESPOND_TOOL]


# --------------------------------------------------------------------------
# run() surface — return value, batching, streaming
# --------------------------------------------------------------------------


class TestRunSurface:
    def test_run_returns_formatted_history(self):
        chat = make_chat(
            [
                ScriptedAgent(
                    "A", [(0.9, "hello"), (0.8, "hello again")]
                ),
                ScriptedAgent("B"),
            ],
            recency_penalty=0.0,
        )
        result = chat.run("topic")

        # Default output_type renders the history to a string. The
        # second reply is asserted because the string formatter's
        # "all except first" currently drops one more message than its
        # dict twin (conversation.py slices [2:] vs [1:]); this holds
        # under either slicing.
        assert isinstance(result, str)
        assert "hello again" in result
        assert "hello" in contents(chat)

    def test_run_batch_returns_one_result_per_task(self):
        chat = make_chat([ScriptedAgent("A"), ScriptedAgent("B")])
        results = chat.run_batch(["first", "second"])

        assert len(results) == 2

    def test_streaming_callback_replays_each_posted_message(self):
        events = []

        def on_chunk(sender, chunk, is_final):
            events.append((sender, chunk, is_final))

        chat = make_chat(
            [
                ScriptedAgent("A", [(0.9, "two words")]),
                ScriptedAgent("B"),
            ]
        )
        chat.run("hello there", streaming_callback=on_chunk)

        senders = {sender for sender, _, _ in events}
        assert senders == {"User", "A"}
        # Every message ends with the is_final sentinel.
        assert ("User", "", True) in events
        assert ("A", "", True) in events
        # The speaker's reply is chunked over time, not sent whole.
        a_chunks = [
            chunk
            for sender, chunk, final in events
            if sender == "A" and not final
        ]
        assert "".join(a_chunks) == "two words"
        assert len(a_chunks) == 2


# --------------------------------------------------------------------------
# Issue #2060 — decision prompt silence bias and second-turn behavior
# --------------------------------------------------------------------------


class TestGroupChatSilenceBias:
    def test_prompt_formatting_and_placeholders(self):
        from swarms.prompts.groupchat_prompt import (
            GROUPCHAT_DECIDE_PROMPT,
        )

        formatted = GROUPCHAT_DECIDE_PROMPT.format(
            agent_name="AgentA",
            other_agents="AgentB, AgentC",
            sender="User",
            message="Initial question",
        )
        assert "AgentA" in formatted
        assert "AgentB, AgentC" in formatted

    def test_each_bid_carries_the_latest_message_once(self):
        """The latest message is already the last turn, so the prompt does not quote it."""
        requests = []

        class RecordingAgent(ScriptedAgent):
            def run(self, task=None, *args, **kwargs):
                requests.append(task + json.dumps(kwargs["messages"]))
                return super().run(task, *args, **kwargs)

        chat = make_chat(
            [
                RecordingAgent("A", [(0.9, "first-reply-9c2e")]),
                RecordingAgent("B"),
            ],
            max_loops=3,
        )
        chat.run("task-marker-7f3a")

        task_counts = [r.count("task-marker-7f3a") for r in requests]
        reply_counts = [r.count("first-reply-9c2e") for r in requests]

        assert task_counts == [1, 1, 1, 1]
        assert reply_counts == [0, 0, 1, 1]

    def test_prompt_does_not_contain_hardcoded_silence_threshold(
        self,
    ):
        from swarms.prompts.groupchat_prompt import (
            GROUPCHAT_DECIDE_PROMPT,
        )

        # The old prompt instructed: "If score < 0.5, return an empty message."
        # This overrode configured thresholds < 0.5 (e.g. 0.15).
        assert "If score < 0.5" not in GROUPCHAT_DECIDE_PROMPT
        assert "Silence is the default" not in GROUPCHAT_DECIDE_PROMPT

    def test_second_turn_rebuttal_or_new_contribution_can_continue_chat(
        self,
    ):
        """Issue #2060: Room must be able to continue on turn 2 when an agent has a valid rebuttal/contribution."""
        agent_a = ScriptedAgent(
            "AgentA",
            [(0.8, "Multi-agent systems improve parallelism.")],
        )
        agent_b = ScriptedAgent(
            "AgentB",
            [
                (0.0, ""),  # turn 1: silent
                (
                    0.6,
                    "Small teams should avoid multi-agent systems due to overhead.",
                ),  # turn 2: rebuttal
            ],
        )
        chat = make_chat(
            [agent_a, agent_b], threshold=0.15, max_loops=6
        )
        chat.run(
            "Should small engineering teams adopt multi-agent AI systems?"
        )

        chat_roles = roles(chat)
        assert len(chat_roles) >= 3
        assert chat_roles[:3] == ["User", "AgentA", "AgentB"]
        assert "overhead" in contents(chat)[2]

    def test_threshold_below_half_is_respected(self):
        """Bids with moderate scores (e.g. 0.3) above a low threshold (0.15) take the floor."""
        agent_a = ScriptedAgent("AgentA", [(0.8, "First claim.")])
        agent_b = ScriptedAgent(
            "AgentB",
            [(0.0, ""), (0.3, "Moderate score contribution.")],
        )
        chat = make_chat([agent_a, agent_b], threshold=0.15)
        chat.run("Discuss.")

        assert roles(chat) == ["User", "AgentA", "AgentB"]

    def test_true_silence_still_terminates_on_lull(self):
        """When all agents genuinely return silent bids, chat still stops on a lull."""
        agent_a = ScriptedAgent("AgentA", [(0.8, "Single reply.")])
        agent_b = ScriptedAgent("AgentB", [(0.0, "")])

        chat = make_chat([agent_a, agent_b], threshold=0.5)
        chat.run("Task")

        assert roles(chat) == ["User", "AgentA"]


class TestRunsAreIndependent:
    @staticmethod
    def _chat():
        speaker = ScriptedAgent(
            "AgentA", [(0.8, "about cats"), (0.8, "about dogs")]
        )
        silent = ScriptedAgent("AgentB", [(0.0, ""), (0.0, "")])
        return make_chat(
            [speaker, silent], threshold=0.5, max_loops=2
        )

    def test_a_second_run_does_not_inherit_the_first(self):
        """The shared Conversation used to grow across runs."""
        chat = self._chat()

        chat.run("talk about cats")
        chat.run("talk about dogs")

        assert contents(chat) == ["talk about dogs", "about dogs"]

    def test_run_batch_returns_one_transcript_per_task(self):
        chat = self._chat()

        outputs = chat.run_batch(
            ["talk about cats", "talk about dogs"]
        )

        assert "cats" not in str(outputs[1])


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
