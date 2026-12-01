"""
LongAgentSwarm: a leader questions members that each read one chunk.

After LongAgent: Scaling Language Models to 128k Context through
Multi-Agent Collaboration (arXiv:2402.11550).
"""

from typing import Any, Callable, List, Literal, Optional

from pydantic import BaseModel, Field

from swarms.agents.tree_of_thoughts import parse_tool_call
from swarms.prompts.long_agent_swarm_prompts import (
    CONFLICT_PROMPT,
    LEADER_PROMPT,
    MEMBER_SYSTEM_PROMPT,
)
from swarms.structs.agent import Agent
from swarms.structs.context_utils import agent_answer, messages_for
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.multi_agent_exec import run_agents_concurrently
from swarms.structs.usage_utils import total_usage
from swarms.tools.base_tool import BaseTool
from swarms.tools.tool_choice import forced_tool_choice
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import empty_usage
from swarms.utils.output_types import OutputType


class LeaderDecision(BaseModel):
    """The leader's verdict on one round of member answers."""

    state: Literal["NEW_STATE", "CONFLICT", "ANSWER"] = Field(
        description="What the team does next."
    )
    question: str = Field(
        "",
        description="NEW_STATE: the next question for every member.",
    )
    conflicting_members: List[str] = Field(
        default_factory=list,
        description="CONFLICT: names of the members whose answers disagree.",
    )
    answer: str = Field(
        "", description="ANSWER: the final answer to the task."
    )


LEADER_TOOL = BaseTool().base_model_to_dict(LeaderDecision)


def _chunk_text(
    text: str, chunk_size: int, chunk_overlap: int
) -> List[str]:
    """Split text into chunk_size pieces that overlap by chunk_overlap."""
    step = chunk_size - chunk_overlap
    last_start = max(len(text) - chunk_overlap, 1)

    return [
        text[start : start + chunk_size]
        for start in range(0, last_start, step)
    ]


class LongAgentSwarm:
    """Answer a task about a context too long for one agent.

    The context is split into overlapping chunks, one member agent per
    chunk. Each round the leader puts a question to every member at once,
    then either asks a follow-up, has the members that disagree check each
    other's quoted text, or gives the final answer.

    Args:
        leader_agent: Asks the questions and decides each round's state.
            It is given the decision tool as its only tool, forced to
            call it, and set to one loop.
        id: Unique identifier for this swarm instance.
        name: Human-readable name.
        description: Description of the swarm's purpose.
        member_model_name: Model for the members the swarm builds.
        member_agent_factory: Builds a member from its number, from 1, and
            its chunk, in place of the default member.
        chunk_size: Characters of context in each chunk.
        chunk_overlap: Characters each chunk shares with the one before it.
        max_rounds: Most rounds of questions before the run stops. The
            leader is told to answer on the last one.
        max_conflict_rounds: Most times per round that disagreeing members
            check each other.
        output_type: Format for conversation history output.

    Examples:
        >>> leader = Agent(agent_name="Leader", model_name="gpt-5.4")
        >>> swarm = LongAgentSwarm(leader_agent=leader)
        >>> result = swarm.run("Who signed the lease?", context=document)
    """

    def __init__(
        self,
        leader_agent: Agent,
        id: Optional[str] = None,
        name: str = "LongAgentSwarm",
        description: str = "A leader questions chunk-reading members and settles their conflicts",
        member_model_name: str = "gpt-5.4-mini",
        member_agent_factory: Optional[
            Callable[[int, str], Agent]
        ] = None,
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        max_rounds: int = 5,
        max_conflict_rounds: int = 2,
        output_type: OutputType = "str-all-except-first",
    ) -> None:
        self.leader_agent = leader_agent
        self.id = id or generate_id("long-agent-swarm")
        self.name = name
        self.description = description
        self.member_model_name = member_model_name
        self.member_agent_factory = (
            member_agent_factory or self._create_member
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_rounds = max_rounds
        self.max_conflict_rounds = max_conflict_rounds
        self.output_type = output_type

        self.reliability_check()

        self.members: List[Agent] = []
        self._past_member_usage = empty_usage()
        self.conversation = Conversation()

        self._equip_leader()

    def reliability_check(self) -> None:
        """Validate the swarm's settings.

        Raises:
            ValueError: If a setting is out of range.
        """
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and < chunk_size, got "
                f"{self.chunk_overlap} and {self.chunk_size}"
            )

        if self.max_rounds < 1:
            raise ValueError(
                f"max_rounds must be >= 1, got {self.max_rounds}"
            )

    def _equip_leader(self) -> None:
        """Make the leader reply with a forced decision tool call."""
        leader = self.leader_agent

        leader.tools = None
        leader.tools_list_dictionary = [LEADER_TOOL]
        leader.llm_args = {
            **(leader.llm_args or {}),
            "tool_choice": forced_tool_choice(
                LEADER_TOOL,
                leader.reasoning_effort,
                leader.reasoning_enabled,
            ),
        }
        leader.output_type = "final"
        leader.max_loops = 1

        leader.llm_handling()

    def _create_member(self, index: int, chunk: str) -> Agent:
        """Build the member that answers from one chunk."""
        return Agent(
            agent_name=f"Member-{index}",
            agent_description="Answers questions from one chunk of a long document",
            system_prompt=MEMBER_SYSTEM_PROMPT + chunk,
            model_name=self.member_model_name,
            max_loops=1,
            output_type="final",
        )

    def _ask(self, members: List[Agent], question: str) -> None:
        """Ask the members one question at once and record each answer."""
        outputs = run_agents_concurrently(members, task=question)

        for member, output in zip(members, outputs):
            self.conversation.add(
                role=member.agent_name,
                content=agent_answer(member, output),
            )

    def _decide(self, round_number: int) -> LeaderDecision:
        """Have the leader read the conversation and pick the next state."""
        leader = self.leader_agent

        output = leader.run(
            task=LEADER_PROMPT.format(
                round=round_number, max_rounds=self.max_rounds
            ),
            messages=messages_for(
                leader.agent_name, self.conversation
            ),
        )
        decision = parse_tool_call(output, LeaderDecision)

        if decision is None or (
            decision.state == "ANSWER" and not decision.answer.strip()
        ):
            raise ValueError(
                f"Leader model {leader.model_name} returned no "
                f"valid decision: {str(output)[:200]}"
            )

        turn = decision.answer
        if decision.state == "NEW_STATE":
            turn = f"Next question: {decision.question}"
        elif decision.state == "CONFLICT":
            turn = "Conflict between " + ", ".join(
                decision.conflicting_members
            )
        self.conversation.add(role=leader.agent_name, content=turn)

        return decision

    def run(self, task: str, context: str) -> Any:
        """Answer the task from the context.

        Args:
            task: The question to answer.
            context: The long text that holds the answer.

        Returns:
            The conversation, formatted per output_type. It ends with the
            answer, or with the leader's last decision when max_rounds
            runs out first.

        Raises:
            ValueError: If the task or the context is empty, or the
                leader's reply holds no valid decision.
        """
        if not task or not context:
            raise ValueError("A task and a context are required")

        # Members are rebuilt per run, so their usage so far is kept here.
        self._past_member_usage = total_usage(
            self._past_member_usage, self.members
        )
        chunks = _chunk_text(
            context, self.chunk_size, self.chunk_overlap
        )
        self.members = [
            self.member_agent_factory(index, chunk)
            for index, chunk in enumerate(chunks, 1)
        ]

        self.conversation = Conversation()
        self.conversation.add(role="User", content=task)
        question = task

        for round_number in range(1, self.max_rounds + 1):
            self._ask(self.members, question)
            decision = self._decide(round_number)

            for _ in range(self.max_conflict_rounds):
                disputing = [
                    member
                    for member in self.members
                    if member.agent_name
                    in decision.conflicting_members
                ]
                if decision.state != "CONFLICT" or len(disputing) < 2:
                    break

                answers = "\n\n".join(
                    f"{member.agent_name}: {agent_answer(member)}"
                    for member in disputing
                )
                self._ask(
                    disputing, CONFLICT_PROMPT.format(answers=answers)
                )
                decision = self._decide(round_number)

            if decision.state == "ANSWER":
                break
            question = decision.question or task

        return history_output_formatter(
            conversation=self.conversation,
            type=self.output_type,
        )

    def batch_run(self, tasks: List[str], context: str) -> List[Any]:
        """Answer several tasks from one context, one after another.

        Args:
            tasks: The questions to answer.
            context: The long text that holds the answers.

        Returns:
            One result per task, in order.
        """
        return batched_run(self.run, tasks, context=context)

    @property
    def usage(self) -> dict:
        """Provider token usage summed over the leader and every member.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens and total_tokens, totalled across every run.
        """
        return total_usage(self)
