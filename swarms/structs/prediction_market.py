"""
A multi-agent prediction market that bets on answers instead of voting.

Agents solve independently, equal answers are grouped, and traders bet
chips on the listed answers through a logarithmic market scoring rule.
An answer few attempts reached is cheap, so a correct minority answer
pays more than a popular one and following the majority pays little.

Based on Betting Against the Majority: Multi-Agent Prediction Market
Reduces Conformity by Justin Chih-Yao Chen, Zaid Khan, Joykirat Singh,
Runchu Tian, Hyunji Lee, Elias Stengel-Eskin and Mohit Bansal (2026).

Blog: https://dinobby.github.io/blogs/multi-agent-prediction-market
"""

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger
from pydantic import BaseModel

from swarms.prompts.prediction_market_prompts import (
    ANSWER_BLOCK_TEMPLATE,
    POSITION_TEMPLATE,
    ROUND_TWO_NOTES,
    SOLVER_INSTRUCTIONS,
    TRADER_INSTRUCTIONS,
    UNSOLVED_ANSWER_TEXT,
)
from swarms.schemas.prediction_market_schemas import (
    SolverOutput,
    TraderOutput,
)
from swarms.structs.agent import Agent, reset_agents
from swarms.structs.context_utils import agent_answer
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.usage_utils import total_usage
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.utils.generate_id import generate_id
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager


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


class LMSRMarketMaker:
    """A logarithmic market scoring rule market maker over several answers.

    The maker tracks the shares q sold for each answer and quotes the
    price of answer j as exp(q_j / b) divided by the sum of exp(q_k / b)
    over all answers. Buying an answer raises its price and lowers the
    prices of the others.
    """

    def __init__(
        self, priors: List[float], liquidity: float = 10.0
    ) -> None:
        """Open a market whose first prices equal the priors.

        Args:
            priors: Positive starting probability for each answer.
            liquidity: The liquidity parameter b. A larger value makes
                prices move less per chip.

        Raises:
            ValueError: If priors is empty or holds a non-positive value,
                or if liquidity is not positive.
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
        scaled = [share / self.liquidity for share in self.shares]
        top = max(scaled)
        weights = [math.exp(value - top) for value in scaled]
        total = sum(weights)

        return [weight / total for weight in weights]

    def quote(self, index: int, chips: float) -> float:
        """Return how many shares the chips would buy right now.

        Args:
            index: Position of the answer.
            chips: Chips to spend.

        Returns:
            The number of shares, without changing the market.
        """
        price = self.prices()[index]
        growth = math.expm1(chips / self.liquidity) / price

        return self.liquidity * math.log1p(growth)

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


def extract_final_answer(text: str) -> Optional[str]:
    """Read the answer from the last FINAL ANSWER line of a solution.

    Args:
        text: The solution text.

    Returns:
        The answer as written, or None when there is no such line.
    """
    matches = re.findall(
        r"final\s+answer\s*[:：]\s*(.+)", text or "", re.IGNORECASE
    )

    if not matches:
        return None

    answer = matches[-1].strip().strip("*`").strip()

    return answer or None


def normalize_answer(answer: str) -> str:
    """Reduce an answer to a form that equal answers share.

    Unwraps boxed answers, drops surrounding markup and a trailing
    period, collapses whitespace and lowercases.

    Args:
        answer: The answer as written.

    Returns:
        The normalized answer.
    """
    cleaned = re.sub(r"\\boxed\{(.*)\}", r"\1", answer.strip())
    cleaned = cleaned.strip("*`$ ").rstrip(".").strip()

    return re.sub(r"\s+", " ", cleaned).lower()


def parse_trades(
    text: str, num_answers: int, budget: float
) -> List[Tuple[int, float]]:
    """Read the BUY lines of a trader reply.

    Args:
        text: The trader's reply.
        num_answers: How many answers are listed, numbered from 1.
        budget: The most chips the trader may spend in total.

    Returns:
        Pairs of zero-based answer index and chips, with the last pair
        cut down so the total stays within the budget.
    """
    trades: List[Tuple[int, float]] = []
    remaining = budget

    for number, chips in re.findall(
        r"^\s*BUY\s+(?:answer\s+)?(\d+)\s+(\d+(?:\.\d+)?)",
        text or "",
        re.IGNORECASE | re.MULTILINE,
    ):
        index = int(number) - 1
        amount = min(float(chips), remaining)

        if not 0 <= index < num_answers or amount <= 0:
            continue

        trades.append((index, amount))
        remaining -= amount

    return trades


def parse_beliefs(text: str, num_answers: int) -> Dict[int, float]:
    """Read the BELIEF lines of a trader reply.

    Args:
        text: The trader's reply.
        num_answers: How many answers are listed, numbered from 1.

    Returns:
        Zero-based answer index mapped to a belief from 0 to 100.
    """
    beliefs: Dict[int, float] = {}

    for number, value in re.findall(
        r"^\s*BELIEF\s+(?:answer\s+)?(\d+)\s*[:=]\s*(\d+(?:\.\d+)?)",
        text or "",
        re.IGNORECASE | re.MULTILINE,
    ):
        index = int(number) - 1

        if 0 <= index < num_answers:
            beliefs[index] = min(float(value), 100.0)

    return beliefs


class PredictionMarket:
    """A multi-agent prediction market that bets on answers instead of voting.

    Every agent first writes independent solutions. Equal answers are
    grouped and those reached by at least min_attempts attempts are listed
    as tradable assets whose opening prices follow how many attempts
    reached them. Each agent then reads one solution per answer, written
    by someone else and shown in shuffled order, and bets chips without
    seeing the other agents. When their first choices differ, they see
    the updated prices, and only the prices, and may trade once more. The
    answer with the highest closing price wins.

    Pass possible_answers to run to trade on a known list instead. The
    market still solves and uses how many attempts reached each option,
    and set solve_attempts to False to skip solving and trade on the
    list directly.

    Agents answer through structured outputs by default. The solving
    phase expects SolverOutput through response_format and the trading
    phase expects TraderOutput, so the market never parses model text
    when the model supports schemas. Set use_structured_outputs to False
    to read the formatted lines instead. Either way the agents original
    schemas come back when the run ends.

    Structured outputs rest on numbers: max_loops must be a number, not
    the autonomous loop. Agents should also carry no tools, since some
    providers reject tools and response_format together.

    Prices come from a logarithmic market scoring rule, so an answer few
    attempts reached is cheap and pays the most when it is right. Chips are
    reset for every run. Every agent is reset before each call, so it
    must carry the system prompt and settings it should always use.

    Based on Betting Against the Majority: Multi-Agent Prediction Market
    Reduces Conformity (Chen et al., 2026).
    """

    def __init__(
        self,
        id: Optional[str] = None,
        name: str = "PredictionMarket",
        description: str = "A multi-agent prediction market that bets on candidate answers",
        agents: Optional[List[Agent]] = None,
        attempts_per_agent: int = 3,
        min_attempts: int = 2,
        chips_per_agent: float = 10.0,
        liquidity: float = 10.0,
        trading_rounds: int = 2,
        max_solution_chars: int = 2000,
        answer_normalizer: Optional[Callable[[str], str]] = None,
        seed: Optional[int] = None,
        autosave: bool = False,
        verbose: bool = False,
        output_type: OutputType = "dict",
        use_structured_outputs: bool = True,
    ) -> None:
        """Set up the market.

        Args:
            id: Identifier. Generated when omitted.
            name: Name of the market.
            description: What the market is for.
            agents: The agents that solve and trade. Each needs a
                unique name.
            attempts_per_agent: Independent solutions each agent writes.
            min_attempts: Fewest attempts an answer needs to be listed.
                When no answer reaches it, every answer is listed.
            chips_per_agent: Chips each agent may spend per round.
            liquidity: The market maker liquidity parameter b.
            trading_rounds: 1 for a sealed round only, or 2 to let
                agents trade again after seeing the prices.
            max_solution_chars: Longest solution shown to a trader.
            answer_normalizer: Maps an answer to the key that groups
                equal answers. Defaults to normalize_answer.
            seed: Seed for the shuffling, for repeatable runs.
            autosave: Save the conversation to the workspace.
            verbose: Print workspace activity.
            output_type: How run formats the conversation.
            use_structured_outputs: Ask for SolverOutput while solving
                and TraderOutput while trading through response_format.
                When False, the market reads the formatted lines instead.

        Raises:
            ValueError: If a setting is out of range, or agent names
                are missing or repeated.
        """
        self.id = id or generate_id("prediction-market")
        self.name = name
        self.description = description
        self.agents = agents
        self.attempts_per_agent = attempts_per_agent
        self.min_attempts = min_attempts
        self.chips_per_agent = chips_per_agent
        self.liquidity = liquidity
        self.trading_rounds = trading_rounds
        self.max_solution_chars = max_solution_chars
        self.answer_normalizer = answer_normalizer or normalize_answer
        self.seed = seed
        self.autosave = autosave
        self.verbose = verbose
        self.output_type = output_type
        self.use_structured_outputs = use_structured_outputs
        self.result: Optional[MarketResult] = None
        self.conversation = Conversation(time_enabled=False)
        self.workspace = WorkspaceManager(
            self,
            name=self.name or "prediction-market",
            verbose=verbose,
            enabled=autosave,
        )
        self.swarm_workspace_dir = self.workspace.dir

        self.reliability_check()

        capture_init(self)

    def reliability_check(self) -> None:
        """Check the settings and the agents.

        Raises:
            ValueError: If a setting is out of range, or agent names
                are missing or repeated.
        """
        if not self.agents:
            raise ValueError("Agents list cannot be None or empty")

        if self.attempts_per_agent < 1:
            raise ValueError("attempts_per_agent must be at least 1")

        if self.min_attempts < 1:
            raise ValueError("min_attempts must be at least 1")

        if self.chips_per_agent <= 0 or self.liquidity <= 0:
            raise ValueError(
                "chips_per_agent and liquidity must be greater than 0"
            )

        if self.trading_rounds not in (1, 2):
            raise ValueError("trading_rounds must be 1 or 2")

        names = [agent.agent_name for agent in self.agents]

        if len(set(names)) != len(names):
            raise ValueError(
                "Every agent needs a unique name: positions and "
                "solutions are keyed by agent name."
            )

        if self.use_structured_outputs:
            for agent in self.agents:
                if getattr(agent, "max_loops", None) == "auto":
                    raise ValueError(
                        f"Agent '{agent.agent_name}' uses "
                        'max_loops="auto", which structured outputs do '
                        "not support. Give it a number, or set "
                        "use_structured_outputs=False."
                    )

    @trace_run(
        "PredictionMarket.run",
        input_params=("task", "img"),
    )
    def run(
        self,
        task: str,
        img: Optional[str] = None,
        possible_answers: Optional[List[str]] = None,
        solve_attempts: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Open a market on the task and return the winning answer.

        Args:
            task: The question to answer.
            img: Image sent to every agent with the task.
            possible_answers: Known options to trade on. Without them
                the market lists only answers reached by several
                attempts. With them the market lists these strings.
            solve_attempts: Solve before trading when True. When False
                with possible_answers set, trade on the list directly
                without solving.

        Returns:
            The conversation formatted by output_type. Its last message
            holds the winning answer and the closing prices, and the
            structured outcome is kept on the result attribute.

        Raises:
            RuntimeError: If no attempt produced a final answer and no
                possible answers were given.
            ValueError: If possible answers are empty or duplicated, or
                if solving is off without possible answers.
        """
        if possible_answers is None and not solve_attempts:
            raise ValueError(
                "solve_attempts=False needs possible_answers: without "
                "solving there is nothing to trade on."
            )

        candidates = self._validate_candidates(possible_answers)
        rng = random.Random(self.seed)
        self.conversation = Conversation(time_enabled=False)
        self.conversation.add(role="user", content=task)
        saved = {
            id(agent): getattr(agent, "output_schema", None)
            for agent in self.agents
        }

        try:
            attempts, groups = self._solve_if_asked(
                task, img, solve_attempts, candidates is not None
            )
            for attempt in attempts:
                self.conversation.add(
                    role=attempt.agent_name, content=attempt.solution
                )

            if candidates is not None:
                listed = [
                    self.answer_normalizer(answer)
                    for answer in candidates
                ]
                displays: Optional[List[str]] = list(candidates)
            else:
                listed = self._listed_answers(groups)
                displays = None

            if len(listed) == 1:
                self.result = self._direct_result(
                    listed[0], groups, displays
                )
            else:
                self.result = self._open_market(
                    task, listed, groups, rng, img, displays
                )

            self.conversation.add(
                role=self.name, content=self._summary(self.result)
            )
            self.workspace.save_conversation(self.conversation)

            return history_output_formatter(
                conversation=self.conversation, type=self.output_type
            )
        finally:
            self._restore_output_schemas(saved)

    def batch_run(
        self,
        tasks: List[str],
        possible_answers: Optional[List[str]] = None,
        solve_attempts: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> List[Any]:
        """Run one market per task, one after another.

        Args:
            tasks: The questions to answer.
            possible_answers: Options shared by every market.
            solve_attempts: Solve before trading when True.

        Returns:
            One run result per task.
        """
        return batched_run(
            lambda task, *a, **k: self.run(
                task,
                possible_answers=possible_answers,
                solve_attempts=solve_attempts,
                *a,
                **k,
            ),
            tasks,
            *args,
            **kwargs,
        )

    @property
    def usage(self) -> dict:
        """Provider token usage summed over every agent in the market.

        Returns:
            Input, output, cached, reasoning and total tokens.
        """
        return total_usage(self)

    def _set_output_schema(self, agent: Any, schema: Any) -> None:
        """Point an agent at a schema and rebuild its model.

        The provider reads response_format when the model is built, so
        changing the schema alone does not change what the model is
        asked for. Agents without a rebuild step keep the new schema
        for anything that reads it later.

        Args:
            agent: The agent to point at the schema.
            schema: The output schema the agent should return.
        """
        if not self.use_structured_outputs:
            return

        agent.output_schema = schema

        if callable(getattr(agent, "llm_handling", None)):
            agent.llm_handling()

    def _restore_output_schemas(self, saved: Dict[int, Any]) -> None:
        """Put every agent back on the schema it had before the run.

        Args:
            saved: Agent identity mapped to its earlier schema.
        """
        if not self.use_structured_outputs:
            return

        for agent in self.agents:
            agent.output_schema = saved.get(id(agent))

            if callable(getattr(agent, "llm_handling", None)):
                agent.llm_handling()

    def _call_agent(
        self, agent: Agent, prompt: str, img: Optional[str]
    ) -> Any:
        """Run an agent on a fresh conversation and return what it gave.

        Args:
            agent: The agent to run.
            prompt: The full task text.
            img: Optional image.

        Returns:
            The validated model when a schema is set, else the final
                message. Text results keep working, so agents that
                ignore the schema still trade.
        """
        reset_agents([agent])
        output = agent.run(task=prompt, img=img)

        if isinstance(output, BaseModel):
            return output

        return agent_answer(agent, fallback=output) or ""

    def _validate_candidates(
        self, possible_answers: Optional[List[str]]
    ) -> Optional[List[str]]:
        """Check the options to trade on.

        Args:
            possible_answers: Options given to run, if any.

        Returns:
            The options as written, or None when none were given.

        Raises:
            ValueError: If the list is empty or two options count as
                the same answer.
        """
        if possible_answers is None:
            return None

        candidates = list(possible_answers)

        if not candidates:
            raise ValueError("possible_answers cannot be empty")

        keys = [
            self.answer_normalizer(answer) for answer in candidates
        ]

        if len(set(keys)) != len(keys):
            raise ValueError(
                "possible_answers must hold distinct answers: one of "
                "them repeats after normalization."
            )

        return candidates

    def _solve_if_asked(
        self,
        task: str,
        img: Optional[str],
        solve: bool,
        has_fallback: bool,
    ) -> Tuple[List[Attempt], Dict[str, List[Attempt]]]:
        """Solve unless the caller asked to trade on the list directly.

        Args:
            task: The question to answer.
            img: Optional image.
            solve: Whether to collect attempts.
            has_fallback: Whether options were given, so an empty pool
                can trade on the list instead of raising.

        Returns:
            The attempts and the same attempts grouped by answer.
        """
        if not solve:
            return [], {}

        try:
            attempts = self._collect_attempts(task, img)
        except RuntimeError as error:
            if has_fallback:
                logger.warning(
                    f"Solving gave nothing, trading on the list: {error}"
                )
                return [], {}

            raise

        return attempts, self._group_attempts(attempts)

    def _collect_attempts(
        self, task: str, img: Optional[str]
    ) -> List[Attempt]:
        """Have every agent write its independent solutions.

        Agents run concurrently and each agent's attempts run in turn,
        because one agent holds a single conversation.

        Args:
            task: The question to answer.
            img: Optional image.

        Returns:
            Every attempt with a final answer.

        Raises:
            RuntimeError: If no attempt did.
        """
        prompt = task + SOLVER_INSTRUCTIONS

        for agent in self.agents:
            self._set_output_schema(agent, SolverOutput)

        def solve(agent: Agent) -> List[Attempt]:
            written: List[Attempt] = []

            for _ in range(self.attempts_per_agent):
                try:
                    reply = self._call_agent(agent, prompt, img)
                except Exception as error:
                    logger.warning(
                        f"{agent.agent_name} failed an attempt: {error}"
                    )
                    continue

                if isinstance(reply, SolverOutput):
                    solution = reply.solution
                    answer = reply.final_answer
                else:
                    solution = reply if isinstance(reply, str) else ""
                    answer = extract_final_answer(solution)

                if answer is None or not str(answer).strip():
                    continue

                written.append(
                    Attempt(
                        agent_name=agent.agent_name,
                        solution=solution,
                        answer=str(answer),
                        key=self.answer_normalizer(str(answer)),
                    )
                )

            return written

        with ContextThreadPoolExecutor(
            max_workers=len(self.agents)
        ) as executor:
            futures = [
                executor.submit(solve, agent) for agent in self.agents
            ]
            attempts = [
                attempt
                for future in futures
                for attempt in future.result()
            ]

        if not attempts:
            raise RuntimeError(
                "No attempt produced a final answer, so there "
                "is nothing to trade."
            )

        return attempts

    @staticmethod
    def _group_attempts(
        attempts: List[Attempt],
    ) -> Dict[str, List[Attempt]]:
        """Group attempts that reached the same answer.

        Args:
            attempts: Every attempt.

        Returns:
            Normalized answer mapped to its attempts, most attempts first.
        """
        groups: Dict[str, List[Attempt]] = {}

        for attempt in attempts:
            groups.setdefault(attempt.key, []).append(attempt)

        return dict(
            sorted(groups.items(), key=lambda item: -len(item[1]))
        )

    def _listed_answers(
        self, groups: Dict[str, List[Attempt]]
    ) -> List[str]:
        """Choose the answers that become tradable assets.

        Args:
            groups: Attempts grouped by normalized answer.

        Returns:
            Keys reached by at least min_attempts attempts, or every key
            when none is.
        """
        listed = [
            key
            for key, members in groups.items()
            if len(members) >= self.min_attempts
        ]

        return listed or list(groups)

    @staticmethod
    def _display(members: List[Attempt]) -> str:
        """Pick the most common written form of a group's answer.

        Args:
            members: Attempts that reached the same answer.

        Returns:
            The written form used most often.
        """
        written = Counter(attempt.answer for attempt in members)

        return written.most_common(1)[0][0]

    def _direct_result(
        self,
        key: str,
        groups: Dict[str, List[Attempt]],
        displays: Optional[List[str]] = None,
    ) -> MarketResult:
        """Build the result when one answer needs no market.

        Args:
            key: The only listed answer.
            groups: Attempts grouped by normalized answer.
            displays: Wording to show when the answer came from the
                caller list, or None to use the most common attempt.

        Returns:
            A result whose winner is that answer.
        """
        answer = (
            displays[0]
            if displays is not None
            else self._display(groups[key])
        )

        return MarketResult(
            winner=answer,
            market_opened=False,
            attempt_counts={answer: len(groups.get(key, []))},
            opening_prices={answer: 1.0},
            closing_prices={answer: 1.0},
        )

    def _open_market(
        self,
        task: str,
        listed: List[str],
        groups: Dict[str, List[Attempt]],
        rng: random.Random,
        img: Optional[str],
        displays: Optional[List[str]] = None,
    ) -> MarketResult:
        """Run the trading rounds and close the market.

        Args:
            task: The question being answered.
            listed: Keys of the listed answers.
            groups: Attempts grouped by normalized answer.
            rng: Source of the shuffling.
            img: Optional image.
            displays: Wording to show when answers came from the
                caller list, or None to use the most common attempt.

        Returns:
            The result, with the highest closing price as the winner.
        """
        answers = (
            list(displays)
            if displays is not None
            else [self._display(groups[key]) for key in listed]
        )
        counts = [len(groups.get(key, [])) for key in listed]
        total = sum(counts) + len(counts)
        # Add-one smoothing keeps a rare answer from opening at zero
        market = LMSRMarketMaker(
            [(count + 1) / total for count in counts],
            liquidity=self.liquidity,
        )
        opening = market.prices()

        trades: List[Trade] = []
        beliefs: Dict[str, Dict[int, float]] = {}
        position: Dict[str, Dict[int, float]] = {}

        for round_number in range(1, self.trading_rounds + 1):
            if round_number == 2:
                choices = {
                    self._first_choice(position[name], beliefs[name])
                    for name in position
                } - {None}
                if len(choices) < 2:
                    break

            round_trades, round_beliefs, spent = self._trade_round(
                task,
                answers,
                [groups.get(key, []) for key in listed],
                market,
                round_number,
                position,
                rng,
                img,
            )
            trades.extend(round_trades)
            beliefs.update(round_beliefs)
            position = spent

        closing = market.prices()
        winner = max(range(len(answers)), key=closing.__getitem__)

        return MarketResult(
            winner=answers[winner],
            market_opened=True,
            attempt_counts=dict(zip(answers, counts)),
            opening_prices=dict(zip(answers, opening)),
            closing_prices=dict(zip(answers, closing)),
            trades=trades,
            beliefs={
                name: {answers[i]: value for i, value in row.items()}
                for name, row in beliefs.items()
            },
        )

    @staticmethod
    def _first_choice(
        chips: Dict[int, float], belief: Dict[int, float]
    ) -> Optional[int]:
        """Find the answer a trader backs most.

        Args:
            chips: Chips the trader put on each answer index.
            belief: The trader's belief in each answer index.

        Returns:
            The index with the most chips, else the strongest belief,
            else None.
        """
        if chips:
            return max(chips, key=chips.get)

        if belief:
            return max(belief, key=belief.get)

        return None

    def _trade_round(
        self,
        task: str,
        answers: List[str],
        members: List[List[Attempt]],
        market: LMSRMarketMaker,
        round_number: int,
        position: Dict[str, Dict[int, float]],
        rng: random.Random,
        img: Optional[str],
    ) -> Tuple[
        List[Trade],
        Dict[str, Dict[int, float]],
        Dict[str, Dict[int, float]],
    ]:
        """Ask every trader for bets, then execute them in random order.

        All traders see the prices as they were when the round began,
        so the round is sealed; the trades then move the market one by
        one.

        Args:
            task: The question being answered.
            answers: The written form of each listed answer.
            members: Attempts behind each listed answer.
            market: The market maker, moved by the trades.
            round_number: The round, starting at 1.
            position: Chips each trader put on each answer so far.
            rng: Source of the shuffling.
            img: Optional image.

        Returns:
            The trades, each trader's beliefs by answer index, and
            each trader's chips by answer index in this round.
        """
        prices = market.prices()
        prompts: Dict[str, Tuple[str, List[int]]] = {}

        for agent in self.agents:
            order = list(range(len(answers)))
            rng.shuffle(order)
            prompts[agent.agent_name] = (
                self._trader_prompt(
                    task,
                    agent.agent_name,
                    answers,
                    members,
                    market,
                    prices,
                    order,
                    round_number,
                    position.get(agent.agent_name, {}),
                    rng,
                ),
                order,
            )

        for agent in self.agents:
            self._set_output_schema(agent, TraderOutput)

        def trade(agent: Agent) -> Any:
            prompt, _ = prompts[agent.agent_name]
            try:
                return self._call_agent(agent, prompt, img)
            except Exception as error:
                logger.warning(
                    f"{agent.agent_name} could not trade: {error}"
                )
                return ""

        with ContextThreadPoolExecutor(
            max_workers=len(self.agents)
        ) as executor:
            replies = list(executor.map(trade, self.agents))

        beliefs: Dict[str, Dict[int, float]] = {}
        orders: List[Tuple[str, int, float]] = []
        spent: Dict[str, Dict[int, float]] = {}

        for agent, reply in zip(self.agents, replies):
            name = agent.agent_name
            order = prompts[name][1]
            spent[name] = {}

            if isinstance(reply, TraderOutput):
                beliefs[name] = {
                    order[item.answer_number - 1]: item.belief
                    for item in reply.beliefs
                    if 1 <= item.answer_number <= len(answers)
                }
                labels = [
                    (item.answer_number - 1, item.chips)
                    for item in reply.buys
                ]
            else:
                text = reply if isinstance(reply, str) else ""
                beliefs[name] = {
                    order[label]: value
                    for label, value in parse_beliefs(
                        text, len(answers)
                    ).items()
                }
                labels = parse_trades(
                    text, len(answers), self.chips_per_agent
                )

            if isinstance(reply, TraderOutput):
                remaining = self.chips_per_agent
                clamped = []

                for label, chips in labels:
                    amount = min(chips, remaining)

                    if amount <= 0:
                        continue

                    clamped.append((label, amount))
                    remaining -= amount

                labels = clamped

            for label, chips in labels:
                index = order[label]
                orders.append((name, index, chips))
                spent[name][index] = spent[name].get(index, 0) + chips

        rng.shuffle(orders)
        trades = [
            Trade(
                agent_name=name,
                round_number=round_number,
                answer=answers[index],
                chips=chips,
                shares=market.buy(index, chips),
            )
            for name, index, chips in orders
        ]

        return trades, beliefs, spent

    def _trader_prompt(
        self,
        task: str,
        trader: str,
        answers: List[str],
        members: List[List[Attempt]],
        market: LMSRMarketMaker,
        prices: List[float],
        order: List[int],
        round_number: int,
        previous: Dict[int, float],
        rng: random.Random,
    ) -> str:
        """Write one trader's prompt for a round.

        Args:
            task: The question being answered.
            trader: Name of the trader.
            answers: The written form of each listed answer.
            members: Attempts behind each listed answer.
            market: The market maker, used to quote shares.
            prices: Prices at the start of the round.
            order: Listed answer indexes in the order shown.
            round_number: The round, starting at 1.
            previous: Chips this trader put on each answer so far.
            rng: Source of the choice of solution to show.

        Returns:
            The prompt text.
        """
        blocks = []

        for label, index in enumerate(order, start=1):
            pool = members[index]
            others = [
                attempt
                for attempt in pool
                if attempt.agent_name != trader
            ]
            if pool:
                shown = rng.choice(others or pool)
                solution = shown.solution[: self.max_solution_chars]
            else:
                solution = UNSOLVED_ANSWER_TEXT
            one = market.quote(index, 1)
            five = market.quote(index, 5)
            blocks.append(
                ANSWER_BLOCK_TEMPLATE.format(
                    label=label,
                    answer=answers[index],
                    price=prices[index],
                    one=one,
                    five=five,
                    solution=solution,
                )
            )

        notes = ""
        if round_number > 1:
            held = [
                f"{chips:g} chips on Answer {order.index(index) + 1}"
                for index, chips in previous.items()
            ]
            position = POSITION_TEMPLATE.format(
                held=", ".join(held) or "no bets"
            )
            notes = ROUND_TWO_NOTES.format(position=position)

        return TRADER_INSTRUCTIONS.format(
            num_traders=len(self.agents),
            min_attempts=self.min_attempts,
            task=task,
            answers_block="\n\n".join(blocks),
            round_notes=notes,
            chips=f"{self.chips_per_agent:g}",
        )

    @staticmethod
    def _summary(result: MarketResult) -> str:
        """Describe the outcome as the last conversation message.

        Args:
            result: The market outcome.

        Returns:
            The winning answer followed by the closing prices.
        """
        if not result.market_opened:
            return (
                f"Final answer: {result.winner}\n"
                "Only one answer was listed, so no market was opened."
            )

        prices = ", ".join(
            f"{answer}: {result.opening_prices[answer]:.2f} -> "
            f"{price:.2f} ({result.attempt_counts[answer]} attempts)"
            for answer, price in result.closing_prices.items()
        )

        return (
            f"Final answer: {result.winner}\n"
            f"Closing prices: {prices}"
        )
