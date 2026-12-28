"""Prompts for the multi-agent prediction market.

Solving asks for a short solution and its final answer; trading shows
one solution per listed answer with its price and share quotes. The
second round shows updated prices only, never other traders arguments.

Based on Betting Against the Majority: Multi-Agent Prediction Market
Reduces Conformity by Justin Chih-Yao Chen, Zaid Khan, Joykirat Singh,
Runchu Tian, Hyunji Lee, Elias Stengel-Eskin and Mohit Bansal (2026).
Blog: https://dinobby.github.io/blogs/multi-agent-prediction-market
"""

SOLVER_INSTRUCTIONS = """

Solve the problem on your own, without expecting help from any other
attempt. Reason step by step, and check each step before moving on.

Keep the written solution short enough for another expert to check in
a minute: the key steps only, no preamble, no hedging, and only one
final answer.

Follow any answer format the question asks for. When the question
asks for none, use the shortest unambiguous form, such as a number,
a name, or yes or no.

"""

SOLVER_STRUCTURED_FORMAT = """Return your work as the structured output:
- solution: the short written solution, including the check you ran.
- final_answer: the single answer, with no extra words."""

SOLVER_TEXT_FORMAT = """Write the short solution, including the check you ran, then end
with this line and nothing after it:
FINAL ANSWER: <the single answer, with no extra words>"""

TRADER_INSTRUCTIONS = """You are one of {num_traders} traders in a prediction market on the question below.
The prices below start from how popular each listed answer is: a cheap answer is one few attempts reached, not one that is wrong.

One share of an answer pays 1 chip if that answer is correct and 0 otherwise. If none of the listed answers is correct, the market is void and every chip is refunded.

Question:
{task}

{answers_block}

{round_notes}You have {chips} chips for this question.

Check each answer yourself before you trade. Where a solution is shown, re-derive the key step, look for the missing case or the arithmetic slip, and decide what you believe on that basis. Do not treat a high price as evidence: the price only tells you what the others think.

Here is the incentive. Buying the favourite earns little even when it is right, while buying a correct underdog earns the most. Buying a wrong underdog loses chips. Bet where your own check puts the answer above its price, and keep the rest.

{output_format}"""

TRADER_STRUCTURED_FORMAT = """Return your work as the structured output:
- beliefs: one entry per listed answer, exactly once each. answer_number is the number shown next to the answer, starting at one, and belief is your own confidence that the answer is correct, from 0 to 100.
- buys: zero or more purchases at the prices shown. answer_number uses the same shown numbers, and the chips must add up to at most {chips}. Leave buys empty to buy nothing."""

TRADER_TEXT_FORMAT = """End your reply with one line per listed answer for your belief, then one line per purchase, written exactly like this:
BELIEF <answer number>: <your confidence that the answer is correct, from 0 to 100>
BUY <answer number> <chips>
Use the numbers shown next to the answers, starting at one. The chips must add up to at most {chips}. Write no BUY line to buy nothing."""

ANSWER_BLOCK_TEMPLATE = """Answer {label} (final answer: {answer}). Price {price:.2f}: 1 chip buys {one:.2f} shares, 5 chips buy {five:.2f}.
{solution}"""

ROUND_TWO_NOTES = """The first round is over and the prices have moved. You see the new prices only, not the other traders' arguments, so a price move tells you that others disagree but not that they are right.
{position}
Your chips are fresh for this round. Only change your position if re-checking the solutions changes your mind. Buy nothing to keep your position as it is.

"""

POSITION_TEMPLATE = "Your first-round position: {held}."

UNSOLVED_ANSWER_TEXT = (
    "No attempt reached this answer. Judge it on its own merit."
)
