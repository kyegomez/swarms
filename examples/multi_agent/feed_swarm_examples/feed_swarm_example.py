from dotenv import load_dotenv

from swarms import Agent, FeedSwarm

load_dotenv()

roles = {
    "API-Designer": "Designs the HTTP API: routes, request and response bodies, error codes",
    "Storage-Engineer": "Designs the database schema, indexes and the short-code generator",
    "CLI-Developer": "Designs the command line client that calls the HTTP API",
    "Security-Reviewer": "Reviews the design for abuse, open redirects, rate limits and auth",
    "Docs-Writer": "Writes the README: quickstart, API reference and CLI usage",
    "Pricing-Analyst": "Proposes the free and paid plans and their limits",
}

agents = [
    Agent(
        agent_name=name,
        agent_description=role,
        system_prompt=f"You are the {name} on a small product team. {role}. Do only your own part.",
        model_name="gpt-5.4-mini",
        max_loops=1,
        print_on=False,
    )
    for name, role in roles.items()
]

# Needs TYPESAFE_API_KEY for the scorer; scorer_model_name=None scores by keywords instead.
swarm = FeedSwarm(
    agents=agents,
    scorer_model_name="jev-latest",
    max_loops=8,
    timeout=300,
    verbose=True,
)

swarm.run(
    "Design a self-hosted URL shortener. Each of you owns one part; agree "
    "on the details you share, such as field names, routes and limits."
)

for post in swarm.posts:
    reply = (
        f" (reply to {post['reply_to']})" if post["reply_to"] else ""
    )
    print(
        f"\n[{post['id']}] {post['author']}{reply}\n{post['content']}"
    )

for name, result in swarm.results.items():
    print(f"\n=== {name} ===\n{result}")

print("\nFeed stats:")
for key, value in swarm.stats.items():
    print(f"  {key}: {value}")

print(f"\nAgent tokens: {swarm.usage['total_tokens']}")
