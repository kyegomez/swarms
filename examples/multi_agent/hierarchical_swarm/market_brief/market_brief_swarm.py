from dotenv import load_dotenv

from swarms import Agent, HierarchicalSwarm

load_dotenv()

MODEL = "claude-sonnet-4-6"

researcher = Agent(
    agent_name="Researcher",
    agent_description="Finds accurate facts and figures on a topic.",
    system_prompt="You research topics and report facts concisely.",
    model_name=MODEL,
    max_loops=1,
)

analyst = Agent(
    agent_name="Analyst",
    agent_description="Draws conclusions from research findings.",
    system_prompt="You analyse findings and state what they mean.",
    model_name=MODEL,
    max_loops=1,
)

writer = Agent(
    agent_name="Writer",
    agent_description="Turns analysis into a short, clear summary.",
    system_prompt="You write short, clear summaries for executives.",
    model_name=MODEL,
    max_loops=1,
)

swarm = HierarchicalSwarm(
    name="Market-Brief-Swarm",
    description="Researches a market and writes a short brief.",
    agents=[researcher, analyst, writer],
    director_model_name=MODEL,
    max_loops=1,
)

result = swarm.run(
    "Write a five-sentence brief on the state of the electric "
    "vehicle market: research the key facts, analyse what they "
    "mean, then write the brief."
)

print(result)
