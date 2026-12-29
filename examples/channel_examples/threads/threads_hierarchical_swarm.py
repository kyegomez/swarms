"""A director runs a launch while its workers talk in threads."""

from swarms import Agent, HierarchicalSwarm, Threads

LOGO = "https://raw.githubusercontent.com/kyegomez/swarms/master/images/new_logo.png"

feed = Threads(name="launch")
feed.create_thread(
    "Kye", "Here is our logo. What should the launch lean on?", [LOGO]
)

ROLES = {
    "Designer": (
        "You review visuals. Read the thread with the logo and follow "
        "up with one thing the launch visuals should use from it."
    ),
    "Copywriter": (
        "You write launch copy. Read what the Designer said about the "
        "logo, then start a new thread with a two-sentence draft post."
    ),
    "Editor": (
        "You edit copy. Find the thread with the draft post and follow "
        "up with one concrete improvement."
    ),
}

workers = [
    Agent(
        agent_name=name,
        agent_description=role,
        system_prompt=(
            f"{role} Posts are signed for you, so write only the "
            "message, with no name before or after it. When you are "
            "done, answer with the exact text you posted."
        ),
        model_name="gpt-5.4",
        max_loops=5,
        tools=feed.agent_tools,
        print_on=False,
    )
    for name, role in ROLES.items()
]

swarm = HierarchicalSwarm(
    name="Launch team",
    description="Prepares a launch post in shared threads",
    agents=workers,
    director_model_name="gpt-5.4",
    max_loops=1,
    output_type="final",
)

report = swarm.run(
    "Prepare the launch post for Swarms, a framework for running teams "
    "of AI agents. The Designer goes first, then the Copywriter, then "
    "the Editor, each building on the one before."
)

print(report)
print(feed.return_history_as_string())
