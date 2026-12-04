"""Interactive HierarchicalSwarm example.

Run it with: python examples/multi_agent/hierarchical_swarm/hierarchical_swarm_interactive_example.py
Type a task and press Enter. Type exit to quit.
"""

import json

from dotenv import load_dotenv

from swarms import Agent, HierarchicalSwarm

load_dotenv()

# Any model your API keys can reach, for example "gpt-5.4".
MODEL = "gemini/gemini-3.5-flash"

researcher = Agent(
    agent_name="Researcher",
    agent_description="Finds and lists the key facts about a topic.",
    system_prompt="You are a researcher. List the key facts, briefly.",
    model_name=MODEL,
    max_loops=1,
)

writer = Agent(
    agent_name="Writer",
    agent_description="Writes a clear, short answer from the facts it is given.",
    system_prompt="You are a writer. Write a clear, short answer.",
    model_name=MODEL,
    max_loops=1,
)

swarm = HierarchicalSwarm(
    name="Research-Team",
    agents=[researcher, writer],
    director_model_name=MODEL,
    max_loops=1,
    output_type="dict",
)

while True:
    task = input("\nTask (or exit): ").strip()

    if task.lower() in ("exit", "quit", ""):
        break

    messages = swarm.run(task)
    
    print(json.dumps(messages, indent=4))