from typing import List

from pydantic import BaseModel, Field


class SolverOutput(BaseModel):
    """One independent solution with its final answer.

    Returned by an agent in the solving phase, when the market reads
    the answer directly instead of parsing a FINAL ANSWER line.
    """

    solution: str = Field(
        ...,
        description=(
            "Short written solution: key steps only, no preamble, "
            "enough for another expert to check it in a minute."
        ),
    )
    final_answer: str = Field(
        ...,
        description="The answer as a short value, exactly as it should be traded.",
    )


class Belief(BaseModel):
    """One trader's confidence in one listed answer."""

    answer_number: int = Field(
        ...,
        ge=1,
        description=(
            "The number shown next to the answer, starting at one. "
            "Use the numbers from the prompt, not the order of your buys."
        ),
    )
    belief: float = Field(
        ...,
        ge=0,
        le=100,
        description="Confidence that this answer is correct, from 0 to 100.",
    )


class Buy(BaseModel):
    """One purchase of shares in one listed answer."""

    answer_number: int = Field(
        ...,
        ge=1,
        description=(
            "The number shown next to the answer, starting at one. "
            "Use the numbers from the prompt."
        ),
    )
    chips: float = Field(
        ...,
        gt=0,
        description="Chips to spend on this answer in this round.",
    )


class TraderOutput(BaseModel):
    """One trader's beliefs and purchases for one round.

    Beliefs cover every listed answer; buys may be empty when the
    trader wants to keep its position without betting.
    """

    beliefs: List[Belief] = Field(
        ...,
        description="One entry per listed answer, in any order.",
    )
    buys: List[Buy] = Field(
        default_factory=list,
        description="Zero or more purchases, spending at most the chips given.",
    )
