"""
LongAgentSwarm example

A leader picks an expert, instructs one member per chunk of a long
document, and has members that disagree share their chunks and answer
again. After LongAgent (arXiv:2402.11550).

Loads API keys from .env automatically.
"""

from swarms import Agent, LongAgentSwarm

filler = (
    "The survey team logged weather, tides and traffic for the week. "
    * 40
)

# The two facts sit in different chunks, so the leader needs a follow-up.
document = (
    filler
    + "The Halden Bridge was built by Norvik Engineering in 1931. "
    + filler
    + "Norvik Engineering has its headquarters in Tromso. "
    + filler
)

leader = Agent(
    agent_name="Leader",
    model_name="gpt-5.4",
    max_loops=1,
)

swarm = LongAgentSwarm(
    leader_agent=leader,
    member_model_name="gpt-5.4-mini",
    chunk_size=2000,
    max_rounds=4,
)

result = swarm.run(
    task="Which city is home to the company that built the Halden Bridge?",
    context=document,
)

print(result)
