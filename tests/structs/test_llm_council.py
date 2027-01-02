"""
Test file for LLM Council functionality.

Tests core functionalities of the LLM Council including:
- Initialization (default and custom)
- Running queries
- Batch processing
- Output formatting
"""

import pytest
from loguru import logger
from dotenv import load_dotenv
from swarms.structs.llm_council import (
    DEFAULT_COUNCIL_MODELS,
    LLMCouncil,
)
from swarms.structs.agent import Agent
from swarms.utils.litellm_wrapper import add_usage

load_dotenv()


def test_llm_council_default_initialization():
    """Test LLM Council initialization with default council members."""
    try:
        logger.info("Testing LLM Council default initialization...")

        council = LLMCouncil(
            verbose=False, output_type="dict-all-except-first"
        )

        assert council is not None, "Council should be initialized"
        assert (
            council.name == "LLM Council"
        ), "Default name should be 'LLM Council'"
        assert (
            len(council.council_members) > 0
        ), "Should have council members"
        assert (
            council.chairman is not None
        ), "Chairman should be initialized"
        assert (
            council.conversation is not None
        ), "Conversation should be initialized"

        logger.info(
            f"✓ Council initialized with {len(council.council_members)} members"
        )
        logger.info("✓ Default initialization test passed")

    except Exception as e:
        logger.error(f"✗ Default initialization test failed: {e}")
        raise


def test_llm_council_custom_initialization():
    """Test LLM Council initialization with custom council members."""
    try:
        logger.info("Testing LLM Council custom initialization...")

        # Create custom council members with simpler models
        custom_members = [
            Agent(
                agent_name="TestAgent1",
                agent_description="First test agent",
                system_prompt="You are a helpful test agent.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
            Agent(
                agent_name="TestAgent2",
                agent_description="Second test agent",
                system_prompt="You are a helpful test agent.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
        ]

        council = LLMCouncil(
            name="Custom Council",
            council_members=custom_members,
            chairman_model="gpt-5.4",
            verbose=False,
            output_type="string",
        )

        assert council is not None, "Council should be initialized"
        assert (
            council.name == "Custom Council"
        ), "Name should match custom value"
        assert (
            len(council.council_members) == 2
        ), "Should have 2 custom members"
        assert (
            council.council_members[0].agent_name == "TestAgent1"
        ), "First member should match"
        assert (
            council.council_members[1].agent_name == "TestAgent2"
        ), "Second member should match"
        assert (
            council.output_type == "string"
        ), "Output type should be 'string'"

        logger.info("✓ Custom initialization test passed")

    except Exception as e:
        logger.error(f"✗ Custom initialization test failed: {e}")
        raise


def test_llm_council_run():
    """Test LLM Council run method with a simple query."""
    try:
        logger.info("Testing LLM Council run method...")

        # Use simpler models for testing
        custom_members = [
            Agent(
                agent_name="TestAgent1",
                agent_description="First test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
            Agent(
                agent_name="TestAgent2",
                agent_description="Second test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
        ]

        council = LLMCouncil(
            council_members=custom_members,
            chairman_model="gpt-5.4",
            verbose=False,
            output_type="dict-all-except-first",
        )

        query = "What is 2 + 2? Provide a brief answer."
        result = council.run(query)

        # Basic assertions
        assert result is not None, "Result should not be None"
        assert (
            council.conversation is not None
        ), "Conversation should exist"
        assert (
            len(council.conversation.conversation_history) > 0
        ), "Conversation should have messages"

        # Enhanced assertions to verify workflow steps
        messages = council.conversation.conversation_history

        # Step 1: Verify User query was added
        user_messages = [
            msg for msg in messages if msg.get("role") == "User"
        ]
        assert (
            len(user_messages) > 0
        ), "User query should be in conversation"

        # Step 2: Verify all council members responded
        member_responses = [
            msg
            for msg in messages
            if msg.get("role") in ["TestAgent1", "TestAgent2"]
        ]
        assert len(member_responses) == len(
            custom_members
        ), f"All {len(custom_members)} council members should have responded"

        # Step 3: Verify evaluations were performed
        evaluation_messages = [
            msg
            for msg in messages
            if "-Evaluation" in msg.get("role", "")
        ]
        assert len(evaluation_messages) == len(
            custom_members
        ), f"All {len(custom_members)} members should have evaluated"

        # Step 4: Verify Chairman synthesis occurred
        chairman_messages = [
            msg for msg in messages if msg.get("role") == "Chairman"
        ]
        assert (
            len(chairman_messages) > 0
        ), "Chairman should have synthesized final response"

        logger.info("✓ Run method test passed")
        logger.info(
            f"✓ Verified {len(member_responses)} member responses, {len(evaluation_messages)} evaluations, and {len(chairman_messages)} chairman synthesis"
        )

    except Exception as e:
        logger.error(f"✗ Run method test failed: {e}")
        raise


def test_llm_council_batched_run():
    """Test LLM Council batched_run method with multiple tasks."""
    try:
        logger.info("Testing LLM Council batched_run method...")

        # Use simpler models for testing
        custom_members = [
            Agent(
                agent_name="TestAgent1",
                agent_description="First test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
            Agent(
                agent_name="TestAgent2",
                agent_description="Second test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
        ]

        council = LLMCouncil(
            council_members=custom_members,
            chairman_model="gpt-5.4",
            verbose=False,
            output_type="dict-all-except-first",
        )

        tasks = [
            "What is 1 + 1?",
            "What is 3 + 3?",
        ]

        results = council.batched_run(tasks)

        assert results is not None, "Results should not be None"
        assert len(results) == len(
            tasks
        ), f"Should have {len(tasks)} results"
        assert all(
            result is not None for result in results
        ), "All results should not be None"

        logger.info(
            f"✓ Batched run test passed with {len(results)} results"
        )

    except Exception as e:
        logger.error(f"✗ Batched run test failed: {e}")
        raise


def test_llm_council_output_types():
    """Test LLM Council with different output types."""
    try:
        logger.info(
            "Testing LLM Council with different output types..."
        )

        # Use simpler models for testing
        custom_members = [
            Agent(
                agent_name="TestAgent1",
                agent_description="First test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
            Agent(
                agent_name="TestAgent2",
                agent_description="Second test agent",
                system_prompt="You are a helpful test agent. Provide concise answers.",
                model_name="gpt-5.4",
                max_loops=1,
                verbose=False,
            ),
        ]

        output_types = ["string", "dict-all-except-first", "final"]

        for output_type in output_types:
            logger.info(f"Testing output type: {output_type}")

            council = LLMCouncil(
                council_members=custom_members,
                chairman_model="gpt-5.4",
                verbose=False,
                output_type=output_type,
            )

            query = "What is 5 + 5? Provide a brief answer."
            result = council.run(query)

            assert (
                result is not None
            ), f"Result should not be None for output type {output_type}"
            assert (
                council.output_type == output_type
            ), f"Output type should be {output_type}"

            logger.info(f"✓ Output type '{output_type}' test passed")

        logger.info("✓ All output types test passed")

    except Exception as e:
        logger.error(f"✗ Output types test failed: {e}")
        raise


def test_llm_council_usage_sums_members_and_chairman():
    """Usage adds up every member's and the chairman's provider tokens."""

    def stub_run(agent, input_tokens, output_tokens):
        def run(task=None, *args, **kwargs):
            add_usage(
                agent._usage,
                {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            )
            return "ok"

        agent.run = run

    members = [
        Agent(agent_name=f"Member-{i}", max_loops=1, print_on=False)
        for i in range(2)
    ]
    council = LLMCouncil(council_members=members, verbose=False)
    for agent, tokens in zip(
        [*members, council.chairman], [(100, 10), (50, 5), (7, 3)]
    ):
        stub_run(agent, *tokens)

    council.run("Pick a database.")

    # Each member answers and ranks, so it is called twice.
    assert council.usage == {
        "input_tokens": 307,
        "output_tokens": 33,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 340,
    }


def test_second_run_does_not_resend_the_first(monkeypatch):
    from swarms.utils.litellm_wrapper import LiteLLM

    requests = []

    def fake_run(self, task=None, *args, messages=None, **kwargs):
        requests.append(str(messages) + str(task))
        return "Use Postgres."

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    members = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("Member-A", "Member-B")
    ]
    council = LLMCouncil(council_members=members, verbose=False)

    council.run("FIRSTTASK")
    requests.clear()
    council.run("SECONDTASK")

    assert len(requests) == 5
    assert not any("FIRSTTASK" in r for r in requests)
    assert requests[-1].count("SECONDTASK") == 1


def test_chairman_gets_each_council_message_as_its_own_turn(
    monkeypatch,
):
    from swarms.utils.litellm_wrapper import LiteLLM

    requests = []

    def fake_run(self, task=None, *args, messages=None, **kwargs):
        requests.append(messages)
        ranking = "You are evaluating responses" in str(messages)
        return "A ranks first." if ranking else "Use Postgres."

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    members = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("Member-A", "Member-B")
    ]
    council = LLMCouncil(council_members=members, verbose=False)

    council.run("Pick a database.")

    *turns, instructions = [
        turn["content"]
        for turn in requests[-1]
        if turn["role"] != "system"
    ]
    assert turns == [
        "Pick a database.",
        "Member-A: Use Postgres.",
        "Member-B: Use Postgres.",
        "Member-A-Evaluation: A ranks first.",
        "Member-B-Evaluation: A ranks first.",
    ]
    assert "= Member-A" in instructions
    assert "Use Postgres." not in instructions


def test_members_rank_without_their_own_answer(monkeypatch):
    from swarms.utils.litellm_wrapper import LiteLLM

    ranking_histories = []

    def fake_run(self, task=None, *args, messages=None, **kwargs):
        request = str(messages) + str(task)
        if "You are evaluating responses" in request:
            ranking_histories.append(messages or [])
        return "Use Postgres."

    monkeypatch.setattr(LiteLLM, "run", fake_run)
    members = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("Member-A", "Member-B")
    ]
    council = LLMCouncil(council_members=members, verbose=False)

    council.run("Pick a database.")

    assert len(ranking_histories) == 2
    for history in ranking_histories:
        assert [m for m in history if m["role"] == "assistant"] == []


def test_default_members_reach_their_own_providers_api():
    import litellm

    council = LLMCouncil(verbose=False)

    providers = {
        member.agent_name: litellm.get_llm_provider(
            member.model_name
        )[1]
        for member in council.council_members
    }

    assert providers == {
        "GPT-Councilor": "openai",
        "Gemini-Councilor": "gemini",
        "Claude-Councilor": "anthropic",
        "Grok-Councilor": "xai",
    }


def test_default_agents_send_no_temperature():
    council = LLMCouncil(verbose=False)
    agents = [*council.council_members, council.chairman]

    for agent in agents:
        params = agent.llm._build_completion_params(
            "Pick a database."
        )
        assert "temperature" not in params

    models = {
        member.agent_name: member.model_name
        for member in council.council_members
    }
    assert models["Claude-Councilor"] == "anthropic/claude-haiku-5-5"


@pytest.mark.parametrize(
    "failing_call", [1, 2], ids=["answer", "ranking"]
)
def test_member_failure_raises_before_the_chairman(failing_call):
    calls, chairman_tasks = [], []

    def answer(task=None, *args, **kwargs):
        return "Use Postgres."

    def flaky(task=None, *args, **kwargs):
        calls.append(task)
        if len(calls) == failing_call:
            raise RuntimeError("rate limited")
        return "Use Postgres."

    members = [
        Agent(agent_name=name, model_name="gpt-5.4", print_on=False)
        for name in ("Member-A", "Member-B", "Member-C")
    ]
    members[0].run = members[2].run = answer
    members[1].run = flaky
    council = LLMCouncil(council_members=members, verbose=False)
    council.chairman.run = (
        lambda task=None, **kw: chairman_tasks.append(task)
    )

    with pytest.raises(RuntimeError, match="rate limited"):
        council.run("Pick a database.")
    assert len(calls) == failing_call
    assert chairman_tasks == []


@pytest.mark.parametrize(
    "council_models,expected",
    [
        (None, DEFAULT_COUNCIL_MODELS),
        (
            [
                "gpt-5.4",
                "gemini/gemini-2.5-pro",
                "anthropic/claude-sonnet-4-6",
                "xai/grok-4",
            ],
            [
                "gpt-5.4",
                "gemini/gemini-2.5-pro",
                "anthropic/claude-sonnet-4-6",
                "xai/grok-4",
            ],
        ),
    ],
    ids=["default", "custom"],
)
def test_council_models_sets_preset_agent_models(
    council_models, expected
):
    council = LLMCouncil(council_models=council_models, verbose=False)

    assert [
        member.model_name for member in council.council_members
    ] == expected


@pytest.mark.parametrize("bad_models", [[], ["gpt-5.4"], ["a"] * 5])
def test_council_models_rejects_wrong_length(bad_models):
    with pytest.raises(ValueError, match="council_models"):
        LLMCouncil(council_models=bad_models, verbose=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
