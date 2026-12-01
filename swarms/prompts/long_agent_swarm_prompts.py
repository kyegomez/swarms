"""Prompts for LongAgentSwarm, after LongAgent (arXiv:2402.11550)."""

MEMBER_SYSTEM_PROMPT = """You are a Member of a team reading a document too long for one reader. You hold one chunk of it, shown below, and nothing else.

Answer each question from your chunk alone and quote the text you rely on. If your chunk does not hold the answer, reply with exactly: NOT_FOUND

Your chunk:
"""

CONFLICT_PROMPT = """These members gave answers that disagree:

{answers}

Check the text each one quoted against your own chunk. Reply with your corrected answer and the quote that supports it, or NOT_FOUND if your chunk does not settle it."""

LEADER_PROMPT = """You are the Leader of a team answering a task about a document too long for one reader. Each Member holds one chunk of it and answers from that chunk alone. This is round {round} of {max_rounds}.

Read the conversation above and call the tool with one state:
- NEW_STATE: the task needs more information. Put the next question for every member in question.
- CONFLICT: members gave answers that contradict each other. Put their names in conflicting_members.
- ANSWER: the members' answers settle the task. Put the final answer in answer.

On the last round the state must be ANSWER."""
