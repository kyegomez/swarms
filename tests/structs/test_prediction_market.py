import re
from types import SimpleNamespace
from typing import List, Optional

import pytest
from pydantic import ValidationError

from swarms.schemas.prediction_market_schemas import (
    Belief,
    Buy,
    SolverOutput,
    TraderOutput,
)
from swarms.structs.prediction_market import (
    LMSRMarketMaker,
    PredictionMarket,
    parse_trades,
)


class StubAgent:
    """Solves with scripted answers and backs one answer.

    Answers the way Agent does: a validated model when a schema is
    set, text when none is.
    """

    def __init__(self, name: str, answers: List[str], backs: str):
        self.agent_name = name
        self.answers = list(answers)
        self.backs = backs
        self.max_loops = 1
        self.output_schema = None
        self.reply: Optional[str] = None
        self.seen: List[object] = []
        self.short_memory = SimpleNamespace(
            get_final_message_content=lambda: self.reply
        )

    def llm_handling(self):
        self.seen.append(self.output_schema)

    def run(self, task: str, img: Optional[str] = None):
        if "prediction market" not in task:
            answer = self.answers.pop(0)

            if self.output_schema is SolverOutput:
                return SolverOutput(
                    solution=f"Worked it out. {answer}",
                    final_answer=answer,
                )

            self.reply = f"Worked it out.\nFINAL ANSWER: {answer}"
            return self.reply

        found = re.findall(
            r"Answer (\d+) \(final answer: (.*?)\)", task
        )
        backed = next(
            (int(n) for n, a in found if a == self.backs), None
        )

        if self.output_schema is TraderOutput:
            beliefs = [
                Belief(
                    answer_number=int(n),
                    belief=80 if a == self.backs else 10,
                )
                for n, a in found
            ]
            buys = (
                [Buy(answer_number=backed, chips=10)]
                if backed
                else []
            )
            return TraderOutput(beliefs=beliefs, buys=buys)

        self.reply = f"BUY {backed} 10" if backed else ""
        return self.reply


def test_lmsr_matches_blog_example():
    market = LMSRMarketMaker([8 / 16, 5 / 16, 3 / 16], liquidity=10)

    assert market.prices() == pytest.approx([0.5, 0.3125, 0.1875])
    assert market.quote(2, 1) == pytest.approx(4.45, abs=0.01)
    assert market.quote(0, 1) == pytest.approx(1.91, abs=0.01)

    market.buy(2, 10)
    prices = market.prices()

    assert sum(prices) == pytest.approx(1.0)
    assert prices[2] > 0.5


def test_lmsr_survives_bets_that_push_a_price_below_float_range():
    market = LMSRMarketMaker([0.5, 0.5], liquidity=1)

    market.buy(0, 400)
    market.buy(0, 400)

    assert market.buy(1, 700) == pytest.approx(1500.69, abs=0.01)
    assert market.prices() == pytest.approx([0, 1])
    assert market.buy(0, 1000) == pytest.approx(1700)
    assert market.prices() == pytest.approx([1, 0])


def test_parse_trades_clamps_to_budget():
    reply = "BUY 1 6\nbuy 3 6\nBUY 9 1\nBUY 2 0"

    assert parse_trades(reply, 3, 10) == [(0, 6.0), (2, 4.0)]


def test_structured_outputs_are_bounded():
    with pytest.raises(ValidationError):
        Belief(answer_number=0, belief=50)

    with pytest.raises(ValidationError):
        Belief(answer_number=1, belief=101)

    with pytest.raises(ValidationError):
        Buy(answer_number=1, chips=0)

    assert TraderOutput(beliefs=[]).buys == []


def test_schemas_are_used_and_restored():
    agents = [
        StubAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [
                ["11", "11", "14"],
                ["11", "66", "14"],
                ["11", "66", "66"],
            ]
        )
    ]

    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )
    market.run("Count the colourings.")

    seen = [schema for agent in agents for schema in agent.seen]
    assert SolverOutput in seen
    assert TraderOutput in seen
    assert market.result.winner == "14"
    assert all(agent.output_schema is None for agent in agents)


@pytest.mark.parametrize(
    "solves, backs, winner, opened",
    [
        # 11 has most attempts; every trader backs the cheaper 14
        (
            [
                ["11", "11", "14"],
                ["11", "66", "14"],
                ["11", "66", "66"],
            ],
            "14",
            "14",
            True,
        ),
        # only one answer reaches two attempts, so no market opens
        (
            [["11", "11", "14"], ["11", "66", "7"], ["11", "9", "5"]],
            "14",
            "11",
            False,
        ),
    ],
)
def test_market_beats_vote_and_skips_when_unneeded(
    solves, backs, winner, opened
):
    agents = [
        StubAgent(f"Trader-{i}", answers, backs)
        for i, answers in enumerate(solves)
    ]
    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )

    market.run("Count the colourings.")

    assert market.result.winner == winner
    assert market.result.market_opened is opened


def test_market_reads_lines_without_structured_outputs():
    agents = [
        StubAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [
                ["11", "11", "14"],
                ["11", "66", "14"],
                ["11", "66", "66"],
            ]
        )
    ]

    market = PredictionMarket(
        agents=agents,
        attempts_per_agent=3,
        seed=0,
        use_structured_outputs=False,
    )
    market.run("Count the colourings.")

    assert market.result.winner == "14"
    assert all(not agent.seen for agent in agents)


def test_failed_second_round_keeps_the_first_round_beliefs():
    class Trader:
        def __init__(self, name: str, final: str):
            self.agent_name = name
            self.final = final
            self.trades = 0

        def run(self, task: str, img: Optional[str] = None):
            if "prediction market" not in task:
                return f"Worked it out.\nFINAL ANSWER: {self.final}"
            self.trades += 1
            if self.agent_name == "a" and self.trades == 2:
                raise TimeoutError("provider timeout")
            labels = dict(
                re.findall(
                    r"Answer (\d+) \(final answer: (\w+)\)", task
                )
            )
            mine = next(
                n for n, a in labels.items() if a == self.final
            )
            other = next(n for n in labels if n != mine)
            return (
                f"BELIEF {mine}: 90\nBELIEF {other}: 10\nBUY {mine} 5"
            )

    agents = [
        Trader("a", "x"),
        Trader("b", "x"),
        Trader("c", "y"),
        Trader("d", "y"),
    ]
    market = PredictionMarket(
        agents=agents,
        attempts_per_agent=1,
        use_structured_outputs=False,
        seed=1,
    )
    market.run("Pick one.")

    assert {t.round_number for t in market.result.trades} == {1, 2}
    assert market.result.beliefs["a"] == {"x": 90.0, "y": 10.0}


def test_possible_answers_filter_out_the_majority():
    agents = [
        StubAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [
                ["11", "11", "14"],
                ["11", "66", "14"],
                ["11", "66", "66"],
            ]
        )
    ]

    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )
    market.run("Count the colourings.", possible_answers=["14", "66"])

    assert market.result.winner == "14"
    assert market.result.market_opened is True
    assert set(market.result.attempt_counts) == {"14", "66"}


def test_skip_solving_trades_on_the_list_directly():
    agents = [
        StubAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [
                ["11", "11", "14"],
                ["11", "66", "14"],
                ["11", "66", "66"],
            ]
        )
    ]

    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )
    market.run(
        "Count the colourings.",
        possible_answers=["11", "14"],
        solve_attempts=False,
    )

    assert market.result.winner == "14"
    assert all(len(agent.answers) == 3 for agent in agents)


def test_possible_answers_open_without_any_attempts():
    agents = [
        StubAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [
                ["99", "99", "99"],
                ["99", "99", "99"],
                ["99", "99", "99"],
            ]
        )
    ]

    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )
    market.run("Count the colourings.", possible_answers=["14", "66"])

    assert market.result.winner == "14"
    assert market.result.attempt_counts == {"14": 0, "66": 0}


@pytest.mark.parametrize(
    "possible_answers, solve_attempts",
    [([], True), (["14", "14 "], True), (None, False)],
)
def test_possible_answers_are_checked(
    possible_answers, solve_attempts
):
    agents = [
        StubAgent(f"Trader-{i}", ["14", "14", "14"], "14")
        for i in range(3)
    ]
    market = PredictionMarket(
        agents=agents, attempts_per_agent=3, seed=0
    )

    with pytest.raises(ValueError):
        market.run(
            "Count the colourings.",
            possible_answers=possible_answers,
            solve_attempts=solve_attempts,
        )


def test_autonomous_agents_need_structured_outputs_off():
    agent = StubAgent("Solo", ["14", "14", "14"], "14")
    agent.max_loops = "auto"

    with pytest.raises(ValueError, match="structured outputs"):
        PredictionMarket(agents=[agent])

    PredictionMarket(agents=[agent], use_structured_outputs=False)


def test_out_of_range_structured_buys_are_ignored():
    class BadBuyAgent(StubAgent):
        def run(self, task: str, img: Optional[str] = None):
            if "prediction market" not in task:
                return super().run(task, img)
            return TraderOutput(
                beliefs=[Belief(answer_number=1, belief=80)],
                buys=[
                    Buy(answer_number=99, chips=5),
                    Buy(answer_number=1, chips=15),
                ],
            )

    agents = [
        BadBuyAgent(f"Trader-{i}", ["11", "14"], "14")
        for i in range(2)
    ]
    market = PredictionMarket(
        agents=agents,
        attempts_per_agent=2,
        chips_per_agent=10,
        trading_rounds=1,
        seed=0,
    )
    market.run("Count.", possible_answers=["11", "14"])

    assert all(trade.chips == 10 for trade in market.result.trades)


def test_response_format_updated_in_place_without_rebuilding_llm():
    rebuilds = []

    class LLMAgent(StubAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.llm = SimpleNamespace(response_format=None)

        def llm_handling(self):
            rebuilds.append(self.agent_name)

    agents = [
        LLMAgent(f"Trader-{i}", ["11", "14"], "14") for i in range(2)
    ]
    market = PredictionMarket(
        agents=agents, attempts_per_agent=2, seed=0
    )
    market.run("Count.", possible_answers=["11", "14"])

    assert rebuilds == []
    assert all(agent.llm.response_format is None for agent in agents)


def test_text_mode_prompts_ask_for_the_lines_the_market_reads():
    prompts: List[str] = []

    class RecordingAgent(StubAgent):
        def run(self, task: str, img: Optional[str] = None):
            prompts.append(task)
            return super().run(task, img)

    agents = [
        RecordingAgent(f"Trader-{i}", answers, "14")
        for i, answers in enumerate(
            [["11", "14"], ["11", "14"], ["66", "66"]]
        )
    ]

    PredictionMarket(
        agents=agents,
        attempts_per_agent=2,
        seed=0,
        use_structured_outputs=False,
    ).run("Count the colourings.")

    solving = [p for p in prompts if "prediction market" not in p]
    trading = [p for p in prompts if "prediction market" in p]

    assert solving and trading
    assert not any("structured output" in p for p in prompts)
    assert all("\nFINAL ANSWER: <" in p for p in solving)
    assert all(
        "\nBELIEF <answer number>: <" in p
        and "\nBUY <answer number> <chips>" in p
        for p in trading
    )
