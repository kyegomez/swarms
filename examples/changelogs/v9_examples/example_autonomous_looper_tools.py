"""
Example demonstrating the selected_tools parameter

This example shows how to configure which tools are available to the
autonomous looper when max_loops="auto".

Available tools:
- read: Read a file
- write: Create or overwrite a file
- edit: Replace exact text in a file
- patch: Apply a unified diff
- list: List a directory
- glob: Find files by name pattern
- grep: Search file contents
- bash: Run shell commands (off by default)
- lsp: Check diagnostics, list symbols or find references
- webfetch: Read the text of a web page
- websearch: Search the web
- todowrite: Write the task checklist
- todoread: Read the task checklist
- question: Ask the user a clarifying question
- skill: List or load local skills
- create_sub_agent: Create sub-agents
- assign_task: Give tasks to sub-agents
- check_sub_agent_status: Check a sub-agent's tasks
- cancel_sub_agent_tasks: Cancel a sub-agent's tasks
"""

from swarms import Agent

# Example 1: Agent with all autonomous looper tools, bash included
agent_full = Agent(
    agent_name="Full-Access-Agent",
    agent_description="Agent with access to all autonomous looper tools",
    model_name="gpt-6.3-astra",
    max_loops="auto",
    dynamic_context_window=True,
    selected_tools="all",  # The default, None, leaves out bash
)

# Example 2: Agent with restricted tools (planning only)
agent_planning_only = Agent(
    agent_name="Planning-Agent",
    agent_description="Agent that can only plan, no file operations",
    model_name="gpt-6.3-astra",
    max_loops="auto",
    dynamic_context_window=True,
    selected_tools=[
        "todowrite",
        "todoread",
        "question",
    ],
)

# Example 3: Agent with file operations and terminal (bash) access
agent_file_ops = Agent(
    agent_name="File-Operations-Agent",
    agent_description="Agent with file operations and terminal execution capabilities",
    model_name="gpt-6.3-astra",
    max_loops="auto",
    dynamic_context_window=True,
    selected_tools=[
        "todowrite",
        "todoread",
        "write",
        "edit",
        "read",
        "list",
        "bash",
    ],
)

# Example 4: Minimal agent (only core planning tools)
agent_minimal = Agent(
    agent_name="Minimal-Agent",
    agent_description="Agent with minimal autonomous tools",
    model_name="gpt-6.3-astra",
    max_loops="auto",
    dynamic_context_window=True,
    selected_tools=[
        "todowrite",
        "todoread",
    ],
)

# Run examples
if __name__ == "__main__":

    result = agent_planning_only.run(
        task="Research the top 5 programming languages in 2024 and provide a summary of their key features."
    )

    print(result)
