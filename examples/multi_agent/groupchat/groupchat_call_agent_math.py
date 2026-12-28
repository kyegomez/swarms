from dotenv import load_dotenv

from swarms import Agent, GroupChat

load_dotenv()

MODEL = "gpt-5.4"

# Each chat is a math task and the agents that work on it.
CHATS = [
    (
        "In how many ways can 8 people sit around a round table if "
        "Alice and Bob refuse to sit next to each other? Give the "
        "final number and make sure it is verified.",
        {
            "Solver": (
                "You solve math problems step by step. When you finish "
                "a derivation, ask the Verifier to check it."
            ),
            "Verifier": (
                "You never solve a problem first. You check a result "
                "another agent has posted by recomputing it a different "
                "way, and say plainly whether it is right or wrong."
            ),
            "Skeptic": (
                "You look for misread conditions and edge cases in a "
                "math problem. Speak only when you find a real issue."
            ),
        },
    ),
    (
        "A cylindrical tank has radius 3 m and height 5 m. It is "
        "filled at 2 liters per second. How long does it take to "
        "fill, in hours and minutes?",
        {
            "Planner": (
                "You compute nothing yourself. Break the problem into "
                "steps and give each step, one at a time, to the "
                "specialist who should do it. State the final answer "
                "once every step is done."
            ),
            "Geometer": (
                "You compute areas and volumes, and nothing else. Until "
                "a message addresses you by name, bid score 0 with an "
                "empty message. Then do only the step you were asked."
            ),
            "Converter": (
                "You convert units and rates, and nothing else. Until a "
                "message addresses you by name, bid score 0 with an "
                "empty message. Then do only the step you were asked."
            ),
        },
    ),
]

for task, prompts in CHATS:
    agents = [
        Agent(
            agent_name=name,
            system_prompt=prompt,
            model_name=MODEL,
            max_loops=1,
        )
        for name, prompt in prompts.items()
    ]

    # A called agent answers next, without bidding.
    chat = GroupChat(agents=agents, max_loops=10, agent_calls=True)

    # A message that opens with @Name called that agent.
    print(chat.run(task))
