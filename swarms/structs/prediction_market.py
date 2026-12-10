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

import random
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger
from pydantic import BaseModel

from swarms.prompts.prediction_market_prompts import (
    ANSWER_BLOCK_TEMPLATE,
    POSITION_TEMPLATE,
    ROUND_TWO_NOTES,
    SOLVER_INSTRUCTIONS,
    SOLVER_STRUCTURED_FORMAT,
    SOLVER_TEXT_FORMAT,
    TRADER_INSTRUCTIONS,
    TRADER_STRUCTURED_FORMAT,
    TRADER_TEXT_FORMAT,
    UNSOLVED_ANSWER_TEXT,
)
from swarms.schemas.prediction_market_schemas import (
    Attempt,
    MarketResult,
    SolverOutput,
    Trade,
    TraderOutput,
)
from swarms.structs.agent import Agent
from swarms.structs.context_utils import agent_answer
from swarms.structs.conversation import Conversation
from swarms.structs.execution_utils import batched_run
from swarms.structs.prediction_market_utils import (
    LMSRMarketMaker,
    clamp_trades,
    extract_final_answer,
    normalize_answer,
    parse_beliefs,
    parse_trades,
)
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

__all__ = [
    "Attempt",
    "LMSRMarketMaker",
    "MarketResult",
    "PredictionMarket",
    "Trade",
    "extract_final_answer",
    "normalize_answer",
    "parse_beliefs",
    "parse_trades",
]


class PredictionMarket:
    """A multi-agent prediction market that bets on answers instead of voting.

    Every agent writes independent solutions, equal answers are grouped,
    and answers with at least min_attempts attempts become tradable assets
    priced by a logarithmic market scoring rule. Traders check one
    solution per answer in shuffled order, place sealed bets, and may
    trade once more after seeing updated prices. The highest closing price
    wins.

    Pass possible_answers to run to trade on a known list instead, and set
    solve_attempts to False to skip solving and trade directly.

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
            id(agent): (
                getattr(agent, "output_schema", None),
                getattr(
                    getattr(agent, "llm", None),
                    "response_format",
                    None,
                ),
            )
            for agent in self.agents
        }

        try:
            with ContextThreadPoolExecutor(
                max_workers=len(self.agents)
            ) as executor:
                attempts, groups = self._solve_if_asked(
                    task,
                    img,
                    solve_attempts,
                    candidates is not None,
                    executor,
                )
                for attempt in attempts:
                    self.conversation.add(
                        role=attempt.agent_name,
                        content=attempt.solution,
                    )

                answers, members = self._resolve_listings(
                    candidates, groups
                )

                if len(answers) == 1:
                    self.result = MarketResult(
                        winner=answers[0],
                        market_opened=False,
                        attempt_counts={answers[0]: len(members[0])},
                        opening_prices={answers[0]: 1.0},
                        closing_prices={answers[0]: 1.0},
                    )
                else:
                    self.result = self._open_market(
                        task, answers, members, rng, img, executor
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
        """Point an agent at a schema without rebuilding its LLM when possible."""
        if not self.use_structured_outputs:
            return

        if getattr(agent, "output_schema", None) is schema:
            return

        agent.output_schema = schema
        llm = getattr(agent, "llm", None)

        if llm is not None and hasattr(llm, "response_format"):
            llm.response_format = schema
        elif callable(getattr(agent, "llm_handling", None)):
            agent.llm_handling()

    def _restore_output_schemas(self, saved: Dict[int, Any]) -> None:
        """Put every agent back on the schema it had before the run."""
        for agent in self.agents:
            schema, response_format = saved.get(
                id(agent), (None, None)
            )
            self._set_output_schema(agent, schema)

            llm = getattr(agent, "llm", None)
            if llm is not None and hasattr(llm, "response_format"):
                llm.response_format = response_format

    def _call_agent(
        self, agent: Agent, prompt: str, img: Optional[str]
    ) -> Any:
        """Run an agent on a fresh conversation and return its reply."""
        if isinstance(agent, Agent):
            agent.reset()

        output = agent.run(task=prompt, img=img)

        if isinstance(output, BaseModel):
            return output

        return agent_answer(agent, fallback=output) or ""

    def _validate_candidates(
        self, possible_answers: Optional[List[str]]
    ) -> Optional[List[str]]:
        """Validate caller-supplied candidate answers."""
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
        executor: ContextThreadPoolExecutor,
    ) -> Tuple[List[Attempt], Dict[str, List[Attempt]]]:
        """Collect and group attempts unless solving is skipped."""
        if not solve:
            return [], {}

        try:
            attempts = self._collect_attempts(task, img, executor)
        except RuntimeError as error:
            if has_fallback:
                logger.warning(
                    f"Solving gave nothing, trading on the list: {error}"
                )
                return [], {}

            raise

        groups: Dict[str, List[Attempt]] = {}
        for attempt in attempts:
            groups.setdefault(attempt.key, []).append(attempt)

        ordered = dict(
            sorted(groups.items(), key=lambda item: -len(item[1]))
        )

        return attempts, ordered

    def _resolve_listings(
        self,
        candidates: Optional[List[str]],
        groups: Dict[str, List[Attempt]],
    ) -> Tuple[List[str], List[List[Attempt]]]:
        """Resolve display answers and their matching attempt pools."""
        if candidates is not None:
            members = [
                groups.get(self.answer_normalizer(answer), [])
                for answer in candidates
            ]
            return list(candidates), members

        listed = [
            key
            for key, pool in groups.items()
            if len(pool) >= self.min_attempts
        ] or list(groups)
        answers = [
            Counter(a.answer for a in groups[k]).most_common(1)[0][0]
            for k in listed
        ]

        return answers, [groups[key] for key in listed]

    def _collect_attempts(
        self,
        task: str,
        img: Optional[str],
        executor: ContextThreadPoolExecutor,
    ) -> List[Attempt]:
        """Have every agent write its independent solutions concurrently."""
        prompt = task + SOLVER_INSTRUCTIONS
        prompt += (
            SOLVER_STRUCTURED_FORMAT
            if self.use_structured_outputs
            else SOLVER_TEXT_FORMAT
        )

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

                text = str(answer)
                written.append(
                    Attempt(
                        agent_name=agent.agent_name,
                        solution=solution,
                        answer=text,
                        key=self.answer_normalizer(text),
                    )
                )

            return written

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

    def _open_market(
        self,
        task: str,
        answers: List[str],
        members: List[List[Attempt]],
        rng: random.Random,
        img: Optional[str],
        executor: ContextThreadPoolExecutor,
    ) -> MarketResult:
        """Run the trading rounds and close the market."""
        counts = [len(pool) for pool in members]
        total = sum(counts) + len(counts)
        # Add-one smoothing keeps a rare answer from opening at zero
        market = LMSRMarketMaker(
            [(count + 1) / total for count in counts],
            liquidity=self.liquidity,
        )
        opening = market.prices()

        for agent in self.agents:
            self._set_output_schema(agent, TraderOutput)

        trades: List[Trade] = []
        beliefs: Dict[str, Dict[int, float]] = {}
        position: Dict[str, Dict[int, float]] = {}

        for round_number in range(1, self.trading_rounds + 1):
            if round_number == 2:
                choices = {
                    (
                        max(pos, key=pos.get)
                        if pos
                        else max(beliefs[name], key=beliefs[name].get)
                    )
                    for name, pos in position.items()
                    if pos or beliefs.get(name)
                }
                if len(choices) < 2:
                    break

            round_trades, round_beliefs, spent = self._trade_round(
                task,
                answers,
                members,
                market,
                round_number,
                position,
                rng,
                img,
                executor,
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
        executor: ContextThreadPoolExecutor,
    ) -> Tuple[
        List[Trade],
        Dict[str, Dict[int, float]],
        Dict[str, Dict[int, float]],
    ]:
        """Ask every trader for sealed bets, then execute in random order."""
        prices = market.prices()
        quotes = [
            (
                market.quote(i, 1, price=prices[i]),
                market.quote(i, 5, price=prices[i]),
            )
            for i in range(len(answers))
        ]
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
                    prices,
                    quotes,
                    order,
                    round_number,
                    position.get(agent.agent_name, {}),
                    rng,
                ),
                order,
            )

        def trade(agent: Agent) -> Any:
            prompt, _ = prompts[agent.agent_name]
            try:
                return self._call_agent(agent, prompt, img)
            except Exception as error:
                logger.warning(
                    f"{agent.agent_name} could not trade: {error}"
                )
                return ""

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
                labels = clamp_trades(
                    (
                        (item.answer_number - 1, item.chips)
                        for item in reply.buys
                    ),
                    len(answers),
                    self.chips_per_agent,
                )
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
        prices: List[float],
        quotes: List[Tuple[float, float]],
        order: List[int],
        round_number: int,
        previous: Dict[int, float],
        rng: random.Random,
    ) -> str:
        """Write one trader's prompt for a round."""
        blocks = []

        for label, index in enumerate(order, start=1):
            pool = members[index]
            if pool:
                others = [a for a in pool if a.agent_name != trader]
                shown = rng.choice(others or pool)
                solution = shown.solution[: self.max_solution_chars]
            else:
                solution = UNSOLVED_ANSWER_TEXT

            one, five = quotes[index]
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
            label_of = {
                index: label for label, index in enumerate(order, 1)
            }
            held = [
                f"{chips:g} chips on Answer {label_of[index]}"
                for index, chips in previous.items()
            ]
            position = POSITION_TEMPLATE.format(
                held=", ".join(held) or "no bets"
            )
            notes = ROUND_TWO_NOTES.format(position=position)

        chips = f"{self.chips_per_agent:g}"
        output_format = (
            TRADER_STRUCTURED_FORMAT
            if self.use_structured_outputs
            else TRADER_TEXT_FORMAT
        )

        return TRADER_INSTRUCTIONS.format(
            num_traders=len(self.agents),
            task=task,
            answers_block="\n\n".join(blocks),
            round_notes=notes,
            chips=chips,
            output_format=output_format.format(chips=chips),
        )

    @staticmethod
    def _summary(result: MarketResult) -> str:
        """Describe the outcome as the last conversation message."""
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
