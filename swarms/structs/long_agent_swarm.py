from typing import Any, List, Optional

from swarms.structs.agent import Agent
from swarms.structs.context_utils import agent_answer, messages_for
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.multi_agent_exec import run_agents_concurrently
from swarms.structs.usage_utils import total_usage
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import empty_usage
from swarms.utils.output_types import OutputType

MEMBER_PROMPT = """You are one of several members reading a document too long for one reader. You hold only the part below.

Summarize what your part says about the task you are given, and quote the lines you rely on. If it says nothing about the task, say so. Never guess at what the other parts hold.

# Your part of the document:
"""

LEADER_PROMPT = "Each member above read a different part of one long document and summarized what it says about the task. Answer the task from their summaries. If they contradict each other or do not hold the answer, say so."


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
    """Answer a task about a document too long for one agent.

    The document is split into chunks, one member per chunk. Every member
    summarizes what its chunk says about the task, all at once, and the
    leader writes the answer from the summaries.

    The leader keeps its own tools and reads text taken from the document,
    so give it no tools when the document is untrusted. A leader with
    max_loops="auto" also has built-in file and web tools unless its
    selected_tools is an empty list.

    A leader that uses transforms or context compression can also read its
    earlier runs. With max_loops="auto", compression is on by default and
    the leader's todo list carries over between runs.

    Args:
        leader_agent: Writes the final answer from the members' summaries.
        id: Unique identifier for this swarm instance.
        name: Human-readable name.
        description: Description of the swarm's purpose.
        member_model_name: Model for the members.
        chunk_size: Characters of the document in each chunk.
        chunk_overlap: Characters each chunk shares with the one before it.
        output_type: Format for conversation history output.

    Raises:
        ValueError: If chunk_overlap is negative or not below chunk_size.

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
        description: str = "Members summarize the chunks of a long document and a leader answers from them",
        member_model_name: str = "gpt-5.4-mini",
        chunk_size: int = 40000,
        chunk_overlap: int = 200,
        output_type: OutputType = "str-all-except-first",
    ) -> None:
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and < chunk_size, got "
                f"{chunk_overlap} and {chunk_size}"
            )

        self.leader_agent = leader_agent
        self.id = id or generate_id("long-agent-swarm")
        self.name = name
        self.description = description
        self.member_model_name = member_model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.output_type = output_type
        self.conversation = Conversation()
        self._member_usage = empty_usage()

    def run(self, task: str, context: str) -> Any:
        """Answer the task from the document.

        Args:
            task: The question to answer.
            context: The text of the document.

        Returns:
            The conversation, formatted per output_type. It ends with the
            leader's answer.

        Raises:
            ValueError: If the task or the context is empty.
            RuntimeError: If a member fails or returns nothing, since an
                answer without its chunk could be wrong.
        """
        if not task or not context:
            raise ValueError("A task and a context are required")

        self.conversation.clear()
        self.conversation.add(role="User", content=task)

        chunks = _chunk_text(
            context, self.chunk_size, self.chunk_overlap
        )
        members = [
            Agent(
                agent_name=f"Member-{index}",
                system_prompt=MEMBER_PROMPT + chunk,
                model_name=self.member_model_name,
                max_loops=1,
                output_type="final",
            )
            for index, chunk in enumerate(chunks, 1)
        ]
        outputs = run_agents_concurrently(members, task=task)
        # Members are rebuilt per run, so their usage is kept here.
        self._member_usage = total_usage(self._member_usage, members)

        for member, output in zip(members, outputs):
            if isinstance(output, Exception):
                raise RuntimeError(
                    f"{member.agent_name} failed: {output}"
                ) from output

            summary = agent_answer(member, output)
            if not summary or not summary.strip():
                raise RuntimeError(
                    f"{member.agent_name} failed: empty summary"
                )

            self.conversation.add(
                role=member.agent_name, content=summary
            )

        leader = self.leader_agent
        answer = leader.run(
            task=LEADER_PROMPT,
            messages=messages_for(
                leader.agent_name, self.conversation
            ),
        )
        self.conversation.add(
            role=leader.agent_name,
            content=agent_answer(leader, answer),
        )

        return history_output_formatter(
            conversation=self.conversation, type=self.output_type
        )

    def batch_run(self, tasks: List[str], context: str) -> List[Any]:
        """Answer several tasks from one document, one after another.

        Args:
            tasks: The questions to answer.
            context: The text of the document.

        Returns:
            One result per task, in order.
        """
        return batched_run(self.run, tasks, context=context)

    usage = property(total_usage)
