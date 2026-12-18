"""Data models and structured outputs for the multi-agent prediction market.

Based on Betting Against the Majority: Multi-Agent Prediction Market
Reduces Conformity by Justin Chih-Yao Chen, Zaid Khan, Joykirat Singh,
Runchu Tian, Hyunji Lee, Elias Stengel-Eskin and Mohit Bansal (2026).

Blog: https://dinobby.github.io/blogs/multi-agent-prediction-market
"""

from dataclasses import dataclass, field
from typing import Dict, List

from pydantic import BaseModel, Field


@dataclass
class Attempt:
    """One independent solution produced by an agent.

    Attributes:
        agent_name: Name of the agent that wrote the solution.
        solution: The full text the agent returned.
        answer: The answer exactly as the agent wrote it.
        key: The normalized answer used to group equal answers.
    """

    agent_name: str
    solution: str
    answer: str
    key: str


@dataclass
class Trade:
    """One purchase of shares in the market.

    Attributes:
        agent_name: Name of the trading agent.
        round_number: The trading round, starting at 1.
        answer: The answer the shares are for.
        chips: Chips spent.
        shares: Shares received for the chips.
    """

    agent_name: str
    round_number: int
    answer: str
    chips: float
    shares: float


@dataclass
class MarketResult:
    """The outcome of one prediction market run.

    Attributes:
        winner: The answer with the highest closing price.
        market_opened: False when a single answer was returned directly.
        attempt_counts: Attempts behind each listed answer.
        opening_prices: Each listed answer's price when trading opened.
        closing_prices: Each listed answer's price when trading closed.
        trades: Every trade, in the order it was executed.
        beliefs: Each trader's last stated belief per answer, 0 to 100.
    """

    winner: str
    market_opened: bool
    attempt_counts: Dict[str, int]
    opening_prices: Dict[str, float]
    closing_prices: Dict[str, float]
    trades: List[Trade] = field(default_factory=list)
    beliefs: Dict[str, Dict[str, float]] = field(default_factory=dict)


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
        description=(
            "The answer as a short value, exactly as it should be traded."
        ),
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
        description=(
            "Zero or more purchases, spending at most the chips given."
        ),
    )
