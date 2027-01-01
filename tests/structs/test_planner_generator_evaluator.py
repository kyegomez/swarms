import pytest

from swarms.structs.planner_generator_evaluator import (
    PlannerGeneratorEvaluator,
)


@pytest.mark.parametrize(
    "review, approved",
    [
        ("### Status: APPROVED", True),
        ("**Status:** **APPROVED**\nNo amendments required.", True),
        ("Approved. Do not skip the tests.", True),
        ("This contract is NOT APPROVED. Add a test.", False),
        ("This contract is **not** yet approved.", False),
        ("The contract can't be approved as written.", False),
        ("### Status: AMENDMENTS REQUIRED", False),
        ("### Status: REJECTED\nIt was approved before.", False),
        ("Looks fine to me.", False),
    ],
)
def test_contract_records_the_evaluator_verdict(
    tmp_path, review, approved
):
    harness = PlannerGeneratorEvaluator(
        model_name="gpt-5.4", working_directory=str(tmp_path)
    )
    harness.generator_agent.run = lambda task: "Contract text"
    harness.evaluator_agent.run = lambda task: review

    contract = harness._negotiate_contract(1)

    assert contract.approved is approved
    assert contract.amendments == ("" if approved else review)
