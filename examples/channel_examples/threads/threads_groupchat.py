"""A group chat debates a thread, and its messages land in that thread."""

from swarms import Agent, GroupChat, Threads

LOGO = "https://raw.githubusercontent.com/kyegomez/swarms/master/images/new_logo.png"

feed = Threads(name="design")
thread_id = feed.create_thread(
    "Kye",
    "Keep this logo as our 16 pixel icon, or simplify it?",
    [LOGO],
)

# GroupChat agents answer through its own tool, so one agent holds the thread tools.
lead = Agent(
    agent_name="Lead",
    system_prompt=(
        "You are a design lead. Read the thread you are given, then "
        "post one follow-up in it with the follow_up tool, in at most "
        "three sentences. The team only sees what you post."
    ),
    model_name="gpt-5.4",
    max_loops=3,
    tools=feed.agent_tools,
    print_on=False,
)

ROLES = {
    "Designer": "a visual designer who cares about legibility",
    "Marketer": "a brand marketer who protects recognition",
    "Engineer": "a frontend engineer who ships the icon files",
}

chat = GroupChat(
    agents=[
        Agent(
            agent_name=name,
            system_prompt=f"You are {role}. Reply in two sentences.",
            model_name="gpt-5.4",
            max_loops=1,
            print_on=False,
        )
        for name, role in ROLES.items()
    ],
    max_loops=5,
)

lead.run(f"Post a description of the image in thread {thread_id}.")
chat.run(f"Settle this:\n\n{feed.return_history_as_string()}")

# The first message is the task; the rest are the debate.
for message in chat.conversation.conversation_history[1:]:
    feed.follow_up(thread_id, message["role"], message["content"])

lead.run(f"Post the team's decision in thread {thread_id}.")

print(feed.return_history_as_string())
