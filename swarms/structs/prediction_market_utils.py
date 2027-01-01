"""LMSR market maker and answer/trade parsers for PredictionMarket."""

import math
import re
from typing import Dict, Iterable, List, Optional, Tuple

_FINAL_ANSWER_RE = re.compile(
    r"final\s+answer\s*[:：]\s*(.+)", re.IGNORECASE
)
_FINAL_ANSWER_HEADING_RE = re.compile(
    r"^final\s+answer\s*[:：]?$", re.IGNORECASE
)
_LEADING_MARKDOWN_RE = re.compile(r"^[\s#>*+\-]+")
_EMPHASIS_RE = re.compile(r"\*\*|__|`")
_BOXED_RE = re.compile(r"\\boxed\{(.*)\}")
_WHITESPACE_RE = re.compile(r"\s+")
_BUY_RE = re.compile(
    r"^\s*BUY\s+(?:answer\s+)?(\d+)\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE | re.MULTILINE,
)
_BELIEF_RE = re.compile(
    r"^\s*BELIEF\s+(?:answer\s+)?(\d+)\s*[:=]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE | re.MULTILINE,
)


class LMSRMarketMaker:
    """A logarithmic market scoring rule market maker over several answers.

    Tracks the shares q sold for each answer and quotes the price of
    answer j as exp(q_j / b) divided by the sum of exp(q_k / b) over
    all answers.
    """

    def __init__(
        self, priors: List[float], liquidity: float = 10.0
    ) -> None:
        """Open a market whose first prices equal the priors.

        Args:
            priors: Positive starting probability for each answer.
            liquidity: The liquidity parameter b. Larger values move
                prices less per chip.

        Raises:
            ValueError: If priors is empty or non-positive, or if
                liquidity is not positive.
        """
        if not priors or min(priors) <= 0:
            raise ValueError("priors must be positive and non-empty")

        if liquidity <= 0:
            raise ValueError("liquidity must be greater than 0")

        total = sum(priors)
        self.liquidity = liquidity
        self.shares: List[float] = [
            liquidity * math.log(prior / total) for prior in priors
        ]

    def prices(self) -> List[float]:
        """Return the current price of every answer.

        Returns:
            Prices between 0 and 1 that sum to 1.
        """
        return [math.exp(value) for value in self._log_prices()]

    def _log_prices(self) -> List[float]:
        """Return the natural log of every answer's current price.

        Stays finite when a price is too small to hold as a float.

        Returns:
            Log prices, each at most 0.
        """
        scaled = [share / self.liquidity for share in self.shares]
        top = max(scaled)
        total = sum(math.exp(value - top) for value in scaled)

        return [value - top - math.log(total) for value in scaled]

    def quote(
        self,
        index: int,
        chips: float,
        price: Optional[float] = None,
    ) -> float:
        """Return how many shares the chips would buy right now.

        Args:
            index: Position of the answer.
            chips: Chips to spend.
            price: Precomputed price for index, if available.

        Returns:
            The number of shares, without changing the market.
        """
        log_price = (
            math.log(price) if price else self._log_prices()[index]
        )
        scaled = chips / self.liquidity
        growth = math.log1p(math.expm1(log_price) * math.exp(-scaled))

        return self.liquidity * (scaled - log_price + growth)

    def buy(self, index: int, chips: float) -> float:
        """Spend chips on an answer and move the market.

        Args:
            index: Position of the answer.
            chips: Chips to spend.

        Returns:
            The number of shares received.
        """
        shares = self.quote(index, chips)
        self.shares[index] += shares

        return shares


def _plain_lines(text: str) -> List[str]:
    """Lines of text with Markdown headings, bullets, bold and code marks removed.

    Args:
        text: The reply text.

    Returns:
        The cleaned lines, in order.
    """
    return [
        _LEADING_MARKDOWN_RE.sub("", _EMPHASIS_RE.sub("", line)).strip()
        for line in (text or "").splitlines()
    ]


def extract_final_answer(text: str) -> Optional[str]:
    """Read the answer from the last FINAL ANSWER line of a solution.

    Markdown around the line is ignored (``**FINAL ANSWER:** 42``), and a
    ``Final Answer`` heading takes the answer from the next line.

    Args:
        text: The solution text.

    Returns:
        The answer as written, or None when there is no such line.
    """
    answer = None
    lines = _plain_lines(text)

    for i, line in enumerate(lines):
        match = _FINAL_ANSWER_RE.search(line)
        if match:
            answer = match.group(1)
        elif _FINAL_ANSWER_HEADING_RE.match(line):
            # "### Final Answer" with the answer on the next line
            following = next((l for l in lines[i + 1 :] if l), None)
            if following is not None:
                answer = following

    if answer is None:
        return None

    answer = answer.strip().strip("*`").strip()

    return answer or None


def normalize_answer(answer: str) -> str:
    """Reduce an answer to a form that equal answers share.

    Args:
        answer: The answer as written.

    Returns:
        The normalized answer.
    """
    cleaned = _BOXED_RE.sub(r"\1", answer.strip())
    cleaned = cleaned.strip("*`$ ").rstrip(".").strip()

    return _WHITESPACE_RE.sub(" ", cleaned).lower()


def clamp_trades(
    pairs: Iterable[Tuple[int, float]],
    num_answers: int,
    budget: float,
) -> List[Tuple[int, float]]:
    """Filter out-of-range trade indexes and clamp total chips to budget.

    Args:
        pairs: Zero-based answer index and chip amount pairs.
        num_answers: Number of listed answers.
        budget: Maximum total chips allowed.

    Returns:
        Valid pairs whose chip amounts sum to at most budget.
    """
    trades: List[Tuple[int, float]] = []
    remaining = budget

    for index, chips in pairs:
        amount = min(float(chips), remaining)

        if not 0 <= index < num_answers or amount <= 0:
            continue

        trades.append((index, amount))
        remaining -= amount

    return trades


def parse_trades(
    text: str, num_answers: int, budget: float
) -> List[Tuple[int, float]]:
    """Read the BUY lines of a trader reply.

    Args:
        text: The trader's reply.
        num_answers: How many answers are listed, numbered from 1.
        budget: The most chips the trader may spend in total.

    Returns:
        Pairs of zero-based answer index and chips within budget.
    """
    raw = (
        (int(number) - 1, float(chips))
        for number, chips in _BUY_RE.findall("\n".join(_plain_lines(text)))
    )

    return clamp_trades(raw, num_answers, budget)


def parse_beliefs(text: str, num_answers: int) -> Dict[int, float]:
    """Read the BELIEF lines of a trader reply.

    Args:
        text: The trader's reply.
        num_answers: How many answers are listed, numbered from 1.

    Returns:
        Zero-based answer index mapped to a belief from 0 to 100.
    """
    beliefs: Dict[int, float] = {}

    for number, value in _BELIEF_RE.findall(
        "\n".join(_plain_lines(text))
    ):
        index = int(number) - 1

        if 0 <= index < num_answers:
            beliefs[index] = min(float(value), 100.0)

    return beliefs
