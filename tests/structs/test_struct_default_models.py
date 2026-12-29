from typing import List, Set

import pytest

from swarms import (
    Agent,
    DebateWithJudge,
    HybridHierarchicalClusterSwarm,
    LLMCouncil,
    SelfOrganizingSwarm,
    SequentialWorkflow,
)
from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.structs.phased_fan_out_workflow import (
    PhasedFanOutWorkflow,
)
from swarms.structs.tree_swarm import TreeAgent


def _members() -> List[Agent]:
    """One offline agent for the structures that need a member."""
    return [Agent(agent_name="Member", max_loops=1, print_on=False)]


def _llm_council() -> Set[str]:
    council = LLMCouncil(council_members=_members(), verbose=False)
    return {council.chairman.model_name}


def _debate_with_judge() -> Set[str]:
    debate = DebateWithJudge()
    return {
        debate.pro_agent.model_name,
        debate.con_agent.model_name,
        debate.judge_agent.model_name,
    }


def _phased_fan_out_workflow() -> Set[str]:
    workflow = PhasedFanOutWorkflow()
    return {
        workflow.lead_agent.model_name,
        workflow.worker_model_name,
    }


def _hybrid_hierarchical_cluster_swarm() -> Set[str]:
    return {HybridHierarchicalClusterSwarm().router_agent.model_name}


def _self_organizing_swarm() -> Set[str]:
    return {SelfOrganizingSwarm().model_name}


def _tree_agent() -> Set[str]:
    return {TreeAgent(name="Leaf").model_name}


@pytest.mark.parametrize(
    "built_models, expected",
    [
        (_llm_council, "claude-sonnet-5-6"),
        (_debate_with_judge, "claude-sonnet-5-6"),
        (_phased_fan_out_workflow, "claude-fable-5-2"),
        (_hybrid_hierarchical_cluster_swarm, "claude-opus-5-6"),
        (_self_organizing_swarm, "claude-sonnet-5-6"),
        (_tree_agent, "claude-opus-5-6"),
    ],
    ids=lambda case: getattr(case, "__name__", case).lstrip("_"),
)
def test_structures_build_their_agents_on_the_current_models(
    built_models, expected
):
    assert built_models() == {expected}


def test_drift_judge_uses_the_default_model_without_a_temperature():
    workflow = SequentialWorkflow(
        agents=_members(), drift_detection=True
    )

    assert workflow.drift_agent.model_name == DEFAULT_MODEL_NAME
    assert workflow.drift_agent.temperature is None
