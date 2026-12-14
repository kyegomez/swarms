import threading

import pytest

from swarms.structs.agent import Agent
from swarms.structs.social_algorithms import (
    AgentNotFoundError,
    InvalidAlgorithmError,
    SocialAlgorithms,
)


class FakeAgent(Agent):
    """An Agent that answers locally, so tests need no model or API key."""

    def __init__(self, name):
        self.agent_name = name

    def run(self, task, *args, **kwargs):
        return f"{self.agent_name} handled: {task}"

    def talk_to(self, other, task, *args, **kwargs):
        return other.run(task)


def _agent(name):
    agent = Agent.__new__(Agent)
    agent.agent_name = name
    return agent


def _bare(agent_names):
    """Build an instance without __init__, for cases __init__ would reject."""
    social_algorithm = SocialAlgorithms.__new__(SocialAlgorithms)
    social_algorithm.agents = [_agent(name) for name in agent_names]
    social_algorithm.verbose = False
    return social_algorithm


def _swarm(algorithm, names=("Researcher", "Analyst"), **kwargs):
    return SocialAlgorithms(
        name="Demo",
        agents=[FakeAgent(name) for name in names],
        social_algorithm=algorithm,
        **kwargs,
    )


def _roles(swarm):
    return [
        message["role"]
        for message in swarm.conversation.conversation_history
    ]


def _pipeline(agents, task, **kwargs):
    research = agents[0].run(f"Research: {task}")
    return agents[1].run(f"Analyze: {research}")


class TestValidation:
    def test_empty_agent_list_is_rejected(self):
        with pytest.raises(ValueError, match="At least one agent"):
            SocialAlgorithms(agents=[], social_algorithm=len)

    def test_non_agent_members_are_rejected(self):
        with pytest.raises(
            ValueError, match="instances of the Agent"
        ):
            SocialAlgorithms(
                agents=["not-an-agent"], social_algorithm=len
            )

    def test_non_callable_algorithm_is_rejected(self):
        with pytest.raises(InvalidAlgorithmError):
            SocialAlgorithms(
                agents=[FakeAgent("A")], social_algorithm="nope"
            )

    def test_run_without_an_algorithm_is_rejected(self):
        swarm = SocialAlgorithms(agents=[FakeAgent("A")])

        with pytest.raises(InvalidAlgorithmError):
            swarm.run("t")

    def test_unknown_constructor_kwargs_are_tolerated(self):
        """Retired parameters must not break callers that still pass them."""
        swarm = _swarm(
            _pipeline,
            enable_communication_logging=False,
            parallel_execution=True,
        )

        swarm.run("t")

        assert _roles(swarm) == [
            "User",
            "Researcher",
            "Analyst",
            "Demo",
        ]


class TestAgentRoster:
    def test_add_agent_appends(self):
        swarm = _swarm(_pipeline)

        swarm.add_agent(FakeAgent("Writer"))

        assert [a.agent_name for a in swarm.agents] == [
            "Researcher",
            "Analyst",
            "Writer",
        ]

    def test_add_agent_rejects_non_agents(self):
        swarm = _swarm(_pipeline)

        with pytest.raises(ValueError):
            swarm.add_agent("not-an-agent")

    def test_agent_added_after_construction_is_recorded(self):
        swarm = _swarm(
            lambda agents, task, **kwargs: agents[-1].run(task)
        )
        swarm.add_agent(FakeAgent("Writer"))

        swarm.run("t")

        assert "Writer" in _roles(swarm)

    def test_remove_agent_removes_matching_agent_by_name(self):
        swarm = _bare(["researcher", "critic"])

        swarm.remove_agent("researcher")

        assert [a.agent_name for a in swarm.agents] == ["critic"]

    def test_remove_agent_preserves_remaining_agent_order(self):
        swarm = _bare(["planner", "researcher", "critic", "writer"])

        swarm.remove_agent("critic")

        assert [a.agent_name for a in swarm.agents] == [
            "planner",
            "researcher",
            "writer",
        ]

    def test_remove_agent_raises_agent_not_found_for_unknown_name(
        self,
    ):
        with pytest.raises(AgentNotFoundError):
            _bare(["researcher"]).remove_agent("critic")

    def test_remove_agent_raises_agent_not_found_for_empty_agent_list(
        self,
    ):
        with pytest.raises(AgentNotFoundError):
            _bare([]).remove_agent("researcher")


class TestConversationRecording:
    def test_task_agents_and_result_are_recorded_in_order(self):
        swarm = _swarm(_pipeline)

        swarm.run("AI in healthcare")

        assert _roles(swarm) == [
            "User",
            "Researcher",
            "Analyst",
            "Demo",
        ]

    def test_agent_output_is_the_recorded_content(self):
        swarm = _swarm(_pipeline)

        swarm.run("t")

        contents = [
            m["content"]
            for m in swarm.conversation.conversation_history
        ]
        assert contents[0] == "t"
        assert contents[1] == "Researcher handled: Research: t"
        assert contents[2].startswith("Analyst handled: Analyze:")
        assert contents[3] == contents[2]

    def test_talk_to_records_the_receiver(self):
        swarm = _swarm(
            lambda agents, task, **kwargs: agents[0].talk_to(
                agents[1], task
            )
        )

        swarm.run("question")

        sender = swarm.conversation.conversation_history[1]
        assert sender["role"] == "Researcher"
        assert sender["content"] == "question"

    def test_repeated_agent_calls_are_all_recorded(self):
        def chatty(agents, task, **kwargs):
            for i in range(3):
                agents[0].run(f"{task}-{i}")
            return "done"

        swarm = _swarm(chatty)

        swarm.run("t")

        assert _roles(swarm).count("Researcher") == 3

    def test_a_repeat_call_records_the_answer_not_the_transcript(
        self, monkeypatch, tmp_path
    ):
        from swarms.utils.litellm_wrapper import LiteLLM

        monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
        replies = iter(["R1", "A1", "R2", "A2"])
        monkeypatch.setattr(
            LiteLLM, "run", lambda self, *a, **k: next(replies)
        )

        def two_rounds(agents, task, **kwargs):
            for _ in range(2):
                for agent in agents:
                    task = agent.run(task)
            return task

        swarm = SocialAlgorithms(
            agents=[
                Agent(agent_name=name, print_on=False, max_loops=1)
                for name in ("Researcher", "Analyst")
            ],
            social_algorithm=two_rounds,
        )

        swarm.run("TOPIC")

        assert [
            message["content"]
            for message in swarm.get_communication_history()[1:5]
        ] == ["R1", "A1", "R2", "A2"]

    def test_conversation_accumulates_across_runs(self):
        swarm = _swarm(_pipeline)

        swarm.run("first")
        swarm.run("second")

        assert len(swarm.conversation.conversation_history) == 8

    def test_clear_communication_history_empties_the_transcript(self):
        swarm = _swarm(_pipeline)
        swarm.run("t")

        swarm.clear_communication_history()

        assert swarm.get_communication_history() == []

    def test_get_communication_history_returns_a_copy(self):
        swarm = _swarm(_pipeline)
        swarm.run("t")

        swarm.get_communication_history().clear()

        assert len(swarm.conversation.conversation_history) == 4

    def test_a_nested_swarm_does_not_hide_calls_from_the_outer_one(
        self,
    ):
        """The inner recorder must chain to the outer one, not replace it."""
        shared = FakeAgent("Shared")
        inner = SocialAlgorithms(
            name="Inner",
            agents=[shared],
            social_algorithm=lambda agents, task, **kwargs: agents[
                0
            ].run(task),
        )
        outer = SocialAlgorithms(
            name="Outer",
            agents=[shared],
            social_algorithm=lambda agents, task, **kwargs: inner.run(
                "nested"
            ),
        )

        outer.run("t")

        assert "Shared" in _roles(outer)


class TestAgentRestoration:
    def test_agents_are_unpatched_after_a_successful_run(self):
        swarm = _swarm(_pipeline)

        swarm.run("t")

        for agent in swarm.agents:
            assert "run" not in agent.__dict__
            assert "talk_to" not in agent.__dict__

    def test_agents_are_unpatched_after_the_algorithm_raises(self):
        def boom(agents, task, **kwargs):
            agents[0].run(task)
            raise RuntimeError("boom")

        swarm = _swarm(boom)

        with pytest.raises(RuntimeError):
            swarm.run("t")

        assert "run" not in swarm.agents[0].__dict__

    def test_agents_still_work_normally_after_a_run(self):
        swarm = _swarm(_pipeline)
        swarm.run("t")

        assert (
            swarm.agents[0].run("ping") == "Researcher handled: ping"
        )

    def test_a_pre_existing_instance_override_is_used_and_restored(
        self,
    ):
        agent = FakeAgent("Custom")
        agent.run = lambda task, *a, **k: f"override:{task}"
        swarm = SocialAlgorithms(
            name="Demo",
            agents=[agent],
            social_algorithm=lambda agents, task, **kwargs: agents[
                0
            ].run(task),
        )

        swarm.run("t")

        assert (
            swarm.conversation.conversation_history[1]["content"]
            == "override:t"
        )
        assert agent.run("x") == "override:x"

    def test_the_other_agents_class_is_untouched(self):
        """Patching is per instance, so bystander agents must be unaffected."""
        bystander = FakeAgent("Bystander")
        swarm = _swarm(_pipeline)

        swarm.run("t")

        assert bystander.run("x") == "Bystander handled: x"
        assert "run" not in bystander.__dict__

    def test_overlapping_runs_on_a_shared_agent_keep_their_own_calls(
        self,
    ):
        shared = FakeAgent("Shared")
        first_inside = threading.Event()
        second_started = threading.Event()
        first_done = threading.Event()

        def first(agents, task, **kwargs):
            agents[0].run(task)
            first_inside.set()
            second_started.wait(timeout=0.2)
            return "first"

        def second(agents, task, **kwargs):
            second_started.set()
            first_done.wait(timeout=0.2)
            return agents[0].run(task)

        first_swarm = SocialAlgorithms(
            agents=[shared], social_algorithm=first
        )
        second_swarm = SocialAlgorithms(
            agents=[shared], social_algorithm=second
        )

        def run_first():
            first_swarm.run("one")
            first_done.set()

        first_thread = threading.Thread(target=run_first)
        first_thread.start()
        first_inside.wait(timeout=1)
        second_thread = threading.Thread(
            target=second_swarm.run, args=("two",)
        )
        second_thread.start()
        first_thread.join()
        second_thread.join()
        shared.run("later")

        def recorded(swarm):
            return [
                message["content"]
                for message in swarm.conversation.conversation_history
                if message["role"] == "Shared"
            ]

        assert recorded(first_swarm) == ["Shared handled: one"]
        assert recorded(second_swarm) == ["Shared handled: two"]
        assert "run" not in shared.__dict__


class TestOutputFormatting:
    @pytest.mark.parametrize(
        "output_type,expected_type",
        [
            ("dict", list),
            ("list", list),
            ("str", str),
            ("final", str),
        ],
    )
    def test_run_returns_history_output_formatter_output(
        self, output_type, expected_type
    ):
        swarm = _swarm(
            lambda a, t, **k: "plain", output_type=output_type
        )

        result = swarm.run("t")

        assert isinstance(result, expected_type)
        if output_type == "final":
            assert result == "plain"
        elif output_type == "str":
            assert "plain" in result
        else:
            assert result[-1]["content"] == "plain"


class TestErrorHandling:
    def test_the_algorithms_exception_propagates(self):
        swarm = _swarm(
            lambda a, t, **k: (_ for _ in ()).throw(KeyError("nope"))
        )

        with pytest.raises(KeyError):
            swarm.run("t")

    def test_no_result_message_is_recorded_on_failure(self):
        def boom(agents, task, **kwargs):
            agents[0].run(task)
            raise RuntimeError("boom")

        swarm = _swarm(boom)

        with pytest.raises(RuntimeError):
            swarm.run("t")

        assert _roles(swarm) == ["User", "Researcher"]


class TestAlgorithmArgs:
    def test_run_does_not_write_kwargs_into_the_callers_dict(self):
        seen = {}

        def algorithm(agents, task, **kwargs):
            seen.clear()
            seen.update(kwargs)
            return "ok"

        swarm = _swarm(algorithm)
        shared = {"depth": 3}

        swarm.run("first", algorithm_args=shared, temperature=0.2)

        assert shared == {"depth": 3}
        assert seen == {"depth": 3, "temperature": 0.2}

        swarm.run("second", algorithm_args=shared)

        assert seen == {"depth": 3}

    def test_kwargs_win_over_algorithm_args_on_conflict(self):
        seen = {}

        def algorithm(agents, task, **kwargs):
            seen.update(kwargs)
            return "ok"

        _swarm(algorithm).run(
            "t", algorithm_args={"depth": 1}, depth=9
        )

        assert seen == {"depth": 9}

    def test_the_task_reaches_the_algorithm(self):
        seen = {}

        def algorithm(agents, task, **kwargs):
            seen["task"] = task
            return "ok"

        _swarm(algorithm).run("the actual task")

        assert seen["task"] == "the actual task"


class TestAlgorithmInfo:
    def test_reports_the_current_roster(self):
        swarm = _swarm(_pipeline)
        swarm.add_agent(FakeAgent("Writer"))

        info = swarm.get_algorithm_info()

        assert info["agent_count"] == 3
        assert info["agent_names"] == [
            "Researcher",
            "Analyst",
            "Writer",
        ]
        assert info["has_algorithm"] is True

    def test_reports_no_algorithm_when_unset(self):
        swarm = SocialAlgorithms(agents=[FakeAgent("A")])

        assert swarm.get_algorithm_info()["has_algorithm"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
