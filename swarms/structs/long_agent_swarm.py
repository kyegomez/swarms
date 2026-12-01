"""
LongAgentSwarm: a leader questions members that each read one chunk.

After LongAgent: Scaling Language Models to 128k Context through
Multi-Agent Collaboration (arXiv:2402.11550).
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, Field

from swarms.agents.tree_of_thoughts import parse_tool_call
from swarms.prompts.long_agent_swarm_prompts import (
    EXPERT_PROMPTS,
    FIRST_INSTRUCTION_PROMPT,
    LEADER_PROMPT,
    MEMBER_SYSTEM_PROMPT,
    SELECT_PROMPT,
)
from swarms.structs.agent import Agent, reset_agents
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


class MemberSelection(BaseModel):
    """The expert the leader recruits its members from."""

    member: str = Field(description="Name of the chosen member.")


class LeaderDecision(BaseModel):
    """The leader's verdict on one round of member answers."""

    state: Literal["NEW_STATE", "CONFLICT", "ANSWER"] = Field(
        description="What the team does next."
    )
    question: str = Field(
        "",
        description="NEW_STATE: the next instruction for every member.",
    )
    conflicting_members: List[str] = Field(
        default_factory=list,
        description="CONFLICT: one member name for each distinct answer.",
    )
    answer: str = Field(
        "", description="ANSWER: the final answer to the task."
    )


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

    Follows the four steps of LongAgent. The leader picks the expert its
    members are built from, and the context is split into chunks, one
    member per chunk. Each round the leader sends every member an
    instruction, then asks a follow-up, has the members that disagree
    share their chunks in pairs and answer again, or gives the answer.

    Args:
        leader_agent: Picks the expert, writes the instructions and decides
            each round's state. It is given one tool at a time, forced to
            call it, and set to one loop.
        id: Unique identifier for this swarm instance.
        name: Human-readable name.
        description: Description of the swarm's purpose.
        member_model_name: Model for the members the swarm builds.
        member_agent_factory: Builds a member from its number, from 1, and
            its document, in place of the default member. With a factory
            the leader picks no expert.
        member_experts: Expert name to the prompt that opens a member's
            system prompt. The leader picks one per run when there are
            several. Defaults to a QA, a Retrieval and a Math expert.
        chunk_size: Characters of context in each chunk.
        chunk_overlap: Characters each chunk shares with the one before it.
        max_rounds: Most rounds of instructions before the run stops. The
            leader is told to answer on the last one.
        max_conflict_rounds: Most times per round that disagreeing members
            share chunks.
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
        member_experts: Optional[Dict[str, str]] = None,
        chunk_size: int = 4000,
        chunk_overlap: int = 0,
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
        self.member_experts = member_experts or EXPERT_PROMPTS
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_rounds = max_rounds
        self.max_conflict_rounds = max_conflict_rounds
        self.output_type = output_type

        self.reliability_check()

        self.expert = next(iter(self.member_experts))
        self._selects_expert = (
            member_agent_factory is None
            and len(self.member_experts) > 1
        )
        self.members: List[Agent] = []
        self._chunks: List[str] = []
        self._past_member_usage = empty_usage()
        self.conversation = Conversation()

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

    def _call_leader(
        self, schema: Type[BaseModel], prompt: str
    ) -> tuple:
        """Have the leader answer a prompt with one forced tool call.

        Args:
            schema: The model whose tool the leader must call.
            prompt: The leader's instruction for this call.

        Returns:
            The validated call, or None, and the leader's raw output.
        """
        leader = self.leader_agent
        tool = BaseTool().base_model_to_dict(schema)

        if leader.tools_list_dictionary != [tool]:
            leader.tools = None
            leader.tools_list_dictionary = [tool]
            leader.llm_args = {
                **(leader.llm_args or {}),
                "tool_choice": forced_tool_choice(
                    tool,
                    leader.reasoning_effort,
                    leader.reasoning_enabled,
                ),
            }
            leader.output_type = "final"
            leader.max_loops = 1
            leader.llm_handling()

        output = leader.run(
            task=prompt,
            messages=messages_for(
                leader.agent_name, self.conversation
            ),
        )

        return parse_tool_call(output, schema), output

    def _select_expert(self) -> str:
        """Have the leader pick the expert that fits the task."""
        experts = "\n".join(
            f"{name} member: {prompt}"
            for name, prompt in self.member_experts.items()
        )
        choice, _ = self._call_leader(
            MemberSelection, SELECT_PROMPT.format(experts=experts)
        )

        name = self.expert
        if (
            choice is not None
            and choice.member in self.member_experts
        ):
            name = choice.member
        self.conversation.add(
            role=self.leader_agent.agent_name,
            content=f"Selected member: {name}",
        )

        return name

    def _create_member(self, index: int, document: str) -> Agent:
        """Build the member that answers from one document."""
        return Agent(
            agent_name=f"Member-{index}",
            agent_description="Answers questions from one chunk of a long document",
            system_prompt=MEMBER_SYSTEM_PROMPT.format(
                expert=self.member_experts[self.expert]
            )
            + document,
            model_name=self.member_model_name,
            max_loops=1,
            output_type="final",
        )

    def _ask(self, members: List[Agent], question: str) -> None:
        """Give the members one instruction at once and record each answer."""
        # A member sees its document and the instruction, not earlier rounds.
        reset_agents(members)
        outputs = run_agents_concurrently(members, task=question)

        for member, output in zip(members, outputs):
            self.conversation.add(
                role=member.agent_name,
                content=agent_answer(member, output),
            )

    def _share_chunks(
        self, positions: List[int], question: str
    ) -> None:
        """Have disagreeing members answer again on each other's chunks.

        Args:
            positions: Positions in members of the ones that disagree.
            question: The instruction they gave different answers to.
        """
        merged = []

        for slot, position in enumerate(positions):
            # Neighbours pair up; an odd one out pairs with the first.
            partner = positions[
                slot ^ 1 if slot ^ 1 < len(positions) else 0
            ]
            merged.append(
                self.member_agent_factory(
                    position + 1,
                    self._chunks[position]
                    + "\n\n"
                    + self._chunks[partner],
                )
            )

        self._ask(merged, question)
        self._past_member_usage = total_usage(
            self._past_member_usage, merged
        )

    def _decide(self, prompt: str) -> LeaderDecision:
        """Have the leader read the conversation and pick the next state."""
        leader = self.leader_agent
        decision, output = self._call_leader(LeaderDecision, prompt)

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
        self.conversation = Conversation()
        self.conversation.add(role="User", content=task)

        if self._selects_expert:
            self.expert = self._select_expert()

        self._chunks = _chunk_text(
            context, self.chunk_size, self.chunk_overlap
        )
        self.members = [
            self.member_agent_factory(index, chunk)
            for index, chunk in enumerate(self._chunks, 1)
        ]

        first = self._decide(
            FIRST_INSTRUCTION_PROMPT.format(members=len(self.members))
        )
        question = first.question or task

        for round_number in range(1, self.max_rounds + 1):
            self._ask(self.members, question)
            prompt = LEADER_PROMPT.format(
                round=round_number, max_rounds=self.max_rounds
            )
            decision = self._decide(prompt)

            for _ in range(self.max_conflict_rounds):
                disputing = [
                    position
                    for position, member in enumerate(self.members)
                    if member.agent_name
                    in decision.conflicting_members
                ]
                if decision.state != "CONFLICT" or len(disputing) < 2:
                    break

                self._share_chunks(disputing, question)
                decision = self._decide(prompt)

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
