"""Three agents discuss an image in threads, like posts on X."""

from swarms import Agent, Threads

LOGO = "https://raw.githubusercontent.com/kyegomez/swarms/master/images/new_logo.png"

feed = Threads(name="design")

# A person can post too; agents post through their tools.
feed.create_thread("Kye", "What would you change here?", [LOGO])

designer, marketer = (
    Agent(
        agent_name=name,
        system_prompt=(
            f"You are a {role} on a team feed. List the threads, read "
            "each one, then post one short follow-up in it that builds "
            "on what others said."
        ),
        model_name="gpt-5.4",
        max_loops=4,
        tools=feed.agent_tools,
    )
    for name, role in (
        ("Designer", "visual designer"),
        ("Marketer", "brand marketer"),
    )
)

designer.run("Catch up on the feed and join in.")
marketer.run("Catch up on the feed and join in.")

for thread in feed.threads():
    print(f"Thread {thread['id']} ({thread['posts']} posts)")
    print(feed.thread(thread["id"]).return_history_as_string())
