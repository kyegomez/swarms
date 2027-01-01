"""
Example: Autonomous looper using the bash tool

This example shows an agent with max_loops="auto" that can execute
terminal commands via the bash tool. The agent plans and runs
shell commands to complete the task.
"""

from swarms import Agent
from swarms.tools.autonomous_loop_tools import (
    get_autonomous_loop_tool_names,
)

# Agent with autonomous looping and terminal (bash) access
agent = Agent(
    agent_name="Terminal-Agent",
    agent_description="Agent that can plan tasks and run bash commands on the terminal",
    model_name="claude-opus-5-6",
    max_loops="auto",
    dynamic_context_window=True,
    selected_tools=[
        "todowrite",
        "todoread",
        "read",
        "list",
        "bash",
    ],
)

if __name__ == "__main__":
    # result = agent.run(
    #     task="Use the terminal to list the current directory, and see what files are in it."
    # )
    # print(result)
    print(get_autonomous_loop_tool_names())
