"""
Autonomous Loop Utilities

This module contains prompts and tool definitions for the autonomous loop structure
used when max_loops="auto" and interactive=False.

The autonomous loop follows this structure:
1. Planning phase: Create a plan using create_plan tool
2. Execution phase: For each subtask, loop thinking -> tool actions -> observation
3. Summary phase: Generate comprehensive summary when all subtasks are complete

Available Tools:
- create_plan: Create a detailed plan with subtasks
- think: Analyze and decide next actions
- subtask_done: Mark a subtask as complete
- complete_task: Mark the main task as complete
- respond_to_user: Send messages to the user
- create_file: Create new files
- update_file: Update existing files
- read_file: Read file contents
- list_directory: List directory contents
- delete_file: Delete files
- run_bash: Execute bash/shell commands on the terminal
- grep: Search for patterns in files using grep
- create_sub_agent: Create specialized sub-agents for delegation
- assign_task: Assign tasks to sub-agents asynchronously
"""

import os
import re as _re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List

from loguru import logger

from swarms.structs.async_subagent import SubagentRegistry, TaskStatus
from swarms.utils.litellm_tokenizer import DEFAULT_MODEL, count_tokens

# Maximum iterations to prevent infinite loops
MAX_PLANNING_ATTEMPTS = 5
MAX_SUBTASK_ITERATIONS = 100
MAX_SUBTASK_LOOPS = 20

# The loop re-serializes its history into every later prompt, so one oversized tool result is paid for on every remaining call of the run.
TOOL_OUTPUT_CONTEXT_SHARE = 0.25

# Used when the caller has no context window to share, e.g. a tool called outside an agent.
DEFAULT_TOOL_OUTPUT_TOKENS = 4096


def truncate_tool_output(
    text: str,
    context_window: int = None,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Cap a tool result at a share of the context window, telling the model how much it is not seeing."""
    if not text:
        return text

    budget = (
        int(context_window * TOOL_OUTPUT_CONTEXT_SHARE)
        if context_window
        else DEFAULT_TOOL_OUTPUT_TOKENS
    )

    total_tokens = count_tokens(text, model=model_name)
    if total_tokens <= budget:
        return text

    # count_tokens has no decode counterpart, so cut by the text's own token density, then shrink until it fits.
    kept = text[: max(1, int(len(text) * budget / total_tokens))]
    kept_tokens = count_tokens(kept, model=model_name)
    while kept_tokens > budget and len(kept) > 1:
        kept = kept[: int(len(kept) * 0.9)]
        kept_tokens = count_tokens(kept, model=model_name)

    return (
        kept
        + "\n... (output truncated: showing the first "
        + f"{kept_tokens} of {total_tokens} tokens)"
    )


def get_planning_prompt(task: str) -> str:
    """
    Get the planning phase prompt.

    Args:
        task: The task description

    Returns:
        str: Planning prompt
    """
    return f"""You need to create a comprehensive plan for the following task:

{task}

Use the create_plan tool to break down this task into manageable subtasks. Each subtask should be specific and actionable.
"""


def get_execution_prompt(
    subtask_id: str,
    subtask_desc: str,
    all_subtasks: List[Dict[str, Any]],
) -> str:
    """
    Get the execution phase prompt for a specific subtask.

    Args:
        subtask_id: The ID of the current subtask
        subtask_desc: The description of the current subtask
        all_subtasks: List of all subtasks with their status

    Returns:
        str: Execution prompt
    """
    subtask_status_list = "\n".join(
        [
            f"- {s['step_id']}: {s['status']} - {s['description']}"
            for s in all_subtasks
        ]
    )

    return f"""You are currently working on subtask: {subtask_id}
Description: {subtask_desc}

Current status of all subtasks:
{subtask_status_list}

Instructions:
- Call all required tools for this subtask in a SINGLE response — do not split them across multiple turns.
- When the subtask is complete, include the subtask_done call in that same response.
- Only call subtask_done once the work is ACTUALLY DONE, not before.
"""


def get_summary_prompt() -> str:
    """
    Get the final summary phase prompt.

    Returns:
        str: Summary prompt
    """
    return (
        "All subtasks are complete.\n"
        "Generate a clear, comprehensive final summary using the `complete_task` tool.\n"
        "Your summary should:\n"
        "- Restate the original task and confirm completion.\n"
        "- Outline major accomplishments and deliverables.\n"
        "- Present key results and findings (including important data or insights).\n"
        "- Briefly summarize each subtask's status (including any failures).\n"
        "- Capture notable lessons learned, challenges, and future recommendations.\n"
        "Clearly state the task's overall success or any limitations.\n"
        "Use the `complete_task` tool with: task_id, summary, success (true/false), results (optional), and lessons_learned (optional).\n"
        "Be concise, well-organized, and thorough—this is the user's final deliverable."
    )


def get_autonomous_planning_tools() -> List[Dict[str, Any]]:
    """
    Get tool definitions for autonomous planning and execution.

    Returns:
        List of tool definition dictionaries
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "create_plan",
                "description": (
                    "Create or revise the plan for completing a task. Call it "
                    "once up front, and again at any point during execution "
                    "when what you have learned changes the plan - to add work "
                    "you discovered, split a step that turned out to be "
                    "several, drop a step that is no longer needed, or fix a "
                    "dependency. Revising is cheap and expected: pass the full "
                    "step list you now believe in. Steps are merged by "
                    "step_id, and steps you already finished keep their "
                    "results, so a revision never discards completed work."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_description": {
                            "type": "string",
                            "description": "Description of the task to be completed",
                        },
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "step_id": {"type": "string"},
                                    "description": {"type": "string"},
                                    "priority": {
                                        "type": "string",
                                        "enum": [
                                            "low",
                                            "medium",
                                            "high",
                                            "critical",
                                        ],
                                    },
                                    "dependencies": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": [
                                    "step_id",
                                    "description",
                                    "priority",
                                ],
                            },
                        },
                    },
                    "required": ["task_description", "steps"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "think",
                "description": "Analyze current situation and decide next actions",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "current_state": {
                            "type": "string",
                            "description": "Current state of the task execution",
                        },
                        "analysis": {
                            "type": "string",
                            "description": "Analysis of the current situation",
                        },
                        "next_actions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of next actions to take",
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Confidence level in the analysis (0-1)",
                        },
                    },
                    "required": [
                        "current_state",
                        "analysis",
                        "next_actions",
                        "confidence",
                    ],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "subtask_done",
                "description": "Mark a subtask as completed and move to the next task in the plan",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "The ID of the completed subtask",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Summary of what was accomplished",
                        },
                        "success": {
                            "type": "boolean",
                            "description": "Whether the subtask was completed successfully",
                        },
                    },
                    "required": ["task_id", "summary", "success"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "complete_task",
                "description": "Mark the main task as complete and provide comprehensive summary",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {
                            "type": "string",
                            "description": "The ID of the main task",
                        },
                        "summary": {
                            "type": "string",
                            "description": "Comprehensive summary of the entire task completion",
                        },
                        "success": {
                            "type": "boolean",
                            "description": "Whether the main task was successful",
                        },
                        "results": {
                            "type": "string",
                            "description": "Detailed results (optional)",
                        },
                        "lessons_learned": {
                            "type": "string",
                            "description": "Key insights (optional)",
                        },
                    },
                    "required": ["task_id", "summary", "success"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "respond_to_user",
                "description": "Send a message or response to the user. Use this when you need to communicate important information, ask questions, or provide updates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "The message to send to the user",
                        },
                        "message_type": {
                            "type": "string",
                            "enum": [
                                "info",
                                "question",
                                "warning",
                                "error",
                                "success",
                            ],
                            "description": "Type of message (default: info)",
                        },
                    },
                    "required": ["message"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_file",
                "description": "Create a new file with the specified content. The file will be created in the agent's workspace directory if a relative path is provided.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to create (relative to workspace or absolute)",
                        },
                        "content": {
                            "type": "string",
                            "description": "Content to write to the file",
                        },
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "update_file",
                "description": "Update an existing file with new content. You can replace the entire file or append to it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to update (relative to workspace or absolute)",
                        },
                        "content": {
                            "type": "string",
                            "description": "New content to write to the file",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["replace", "append"],
                            "description": "Update mode: 'replace' to overwrite file, 'append' to add to end (default: replace)",
                        },
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace an exact string in a file. The string must occur exactly once unless replace_all is true. Prefer this over update_file for changing part of a file: update_file rewrites the whole thing.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to edit (relative to workspace or absolute)",
                        },
                        "old_string": {
                            "type": "string",
                            "description": "Exact text to find, copied from the file including indentation",
                        },
                        "new_string": {
                            "type": "string",
                            "description": "Text to put in its place",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence instead of requiring exactly one (default: false)",
                        },
                    },
                    "required": [
                        "file_path",
                        "old_string",
                        "new_string",
                    ],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read the contents of a file. Returns the file content as a string.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to read (relative to workspace or absolute)",
                        },
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_directory",
                "description": "List files and directories in a specified path. Returns a list of items in the directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "directory_path": {
                            "type": "string",
                            "description": "Path to the directory to list (relative to workspace or absolute). If empty, lists workspace root.",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_file",
                "description": "Delete a file. Use with caution - this action cannot be undone.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the file to delete (relative to workspace or absolute)",
                        },
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_bash",
                "description": "Execute a bash/shell command on the terminal. Use this to run system commands, scripts, or any shell operations. Returns stdout and stderr. Do not write files with redirects or heredocs; use create_file or update_file for that.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The bash/shell command to execute (e.g. 'ls -la', 'python script.py')",
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "description": "Maximum seconds to wait for the command (default: 60). Use to avoid hanging on long-running commands.",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search for a pattern in files. Returns matching lines with file names and optional line numbers. Prefer this over run_bash for pattern searches.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "The regex or literal string pattern to search for",
                        },
                        "path": {
                            "type": "string",
                            "description": "File or directory to search in (relative to workspace or absolute). Defaults to workspace root.",
                        },
                        "recursive": {
                            "type": "boolean",
                            "description": "Search recursively through directories (default: true)",
                        },
                        "case_insensitive": {
                            "type": "boolean",
                            "description": "Perform case-insensitive matching (default: false)",
                        },
                        "include_line_numbers": {
                            "type": "boolean",
                            "description": "Show line numbers in output (default: true)",
                        },
                        "file_pattern": {
                            "type": "string",
                            "description": "Only search files matching this glob (e.g. '*.py', '*.txt'). Only used when path is a directory.",
                        },
                        "context_lines": {
                            "type": "integer",
                            "description": "Lines of context to show around each match (default: 0)",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "glob",
                "description": "Find files by name pattern, newest first. Returns paths that read_file accepts as is. Prefer this over run_bash find for locating files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Glob pattern matched recursively against every path under the root, e.g. '*.py' or 'test_*.json'",
                        },
                        "path": {
                            "type": "string",
                            "description": "Directory to search in (relative to workspace or absolute). Defaults to workspace root.",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_sub_agent",
                "description": "Create one or more sub-agents that can work on specialized tasks. Sub-agents are cached and can be reused across different task assignments.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "agents": {
                            "type": "array",
                            "description": "List of sub-agents to create",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "agent_name": {
                                        "type": "string",
                                        "description": "Name of the sub-agent",
                                    },
                                    "agent_description": {
                                        "type": "string",
                                        "description": "Description of the sub-agent's role and capabilities",
                                    },
                                    "system_prompt": {
                                        "type": "string",
                                        "description": "Custom system prompt for the sub-agent (optional). If not provided, a default prompt based on the agent description will be used.",
                                    },
                                },
                                "required": [
                                    "agent_name",
                                    "agent_description",
                                ],
                            },
                        },
                    },
                    "required": ["agents"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "assign_task",
                "description": "Assign a task to one or more sub-agents. Tasks are executed asynchronously and results are returned to the main agent.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "assignments": {
                            "type": "array",
                            "description": "List of task assignments for sub-agents",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "agent_id": {
                                        "type": "string",
                                        "description": "ID of the sub-agent to assign the task to",
                                    },
                                    "task": {
                                        "type": "string",
                                        "description": "The task description for the sub-agent",
                                    },
                                    "task_id": {
                                        "type": "string",
                                        "description": "Unique identifier for this task assignment (optional)",
                                    },
                                },
                                "required": ["agent_id", "task"],
                            },
                        },
                        "wait_for_completion": {
                            "type": "boolean",
                            "description": "Whether to wait for all tasks to complete before returning (default: true)",
                        },
                    },
                    "required": ["assignments"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_sub_agent_status",
                "description": "Check the async task status for a sub-agent by name using the sub-agent registry.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "agent_name": {
                            "type": "string",
                            "description": "The name of the sub-agent whose async task status should be inspected.",
                        },
                    },
                    "required": ["agent_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_sub_agent_tasks",
                "description": "Cancel any pending or running async tasks for a sub-agent by name using the sub-agent registry.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "agent_name": {
                            "type": "string",
                            "description": "The name of the sub-agent whose async tasks should be cancelled.",
                        },
                    },
                    "required": ["agent_name"],
                },
            },
        },
    ]


def get_autonomous_loop_tool_names() -> List[str]:
    """
    Return a list of all autonomous loop tool names.

    Returns:
        List of tool name strings (e.g. ["create_plan", "think", "subtask_done", ...])
    """
    return [
        t["function"]["name"]
        for t in get_autonomous_planning_tools()
        if t.get("type") == "function" and "function" in t
    ]


# Tool handlers.


def respond_to_user_tool(
    agent: Any, message: str, message_type: str = "info", **kwargs
) -> str:
    """
    Send a message to the user.

    Args:
        agent: The agent instance
        message: The message to send
        message_type: Type of message (info, question, warning, error, success)
        **kwargs: Additional arguments

    Returns:
        str: Confirmation message
    """
    if agent.print_on:
        from swarms.utils.formatter import formatter

        formatter.print_panel(
            message,
            title=f"Message to User [{message_type.upper()}]",
        )

    # Add to memory
    agent.short_memory.add(
        role="User Communication",
        content=f"[{message_type.upper()}] {message}",
    )

    if agent.verbose:
        logger.info(
            f"Sent message to user ({message_type}): {message}"
        )

    return f"Message sent to user: {message}"


def create_file_tool(
    agent: Any, file_path: str, content: str, **kwargs
) -> str:
    """
    Create a new file with content.

    Args:
        agent: The agent instance
        file_path: Path to the file (relative to workspace or absolute)
        content: Content to write to the file
        **kwargs: Additional arguments

    Returns:
        str: Path to the created file or error message
    """
    try:
        # Resolve path - if relative, use agent workspace
        if not os.path.isabs(file_path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = os.path.join(workspace_dir, file_path)
        else:
            full_path = file_path

        # Create parent directories if they don't exist
        os.makedirs(os.path.dirname(full_path), exist_ok=True)

        # Check if file already exists
        if os.path.exists(full_path):
            return f"Error: File already exists at {full_path}. Use update_file to modify existing files."

        # Write file
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)

        # Add to memory
        agent.short_memory.add(
            role="File Operations",
            content=f"Created file: {full_path}",
        )

        if agent.verbose:
            logger.info(f"Created file: {full_path}")

        return f"Successfully created file: {full_path}"
    except Exception as e:
        error_msg = f"Error creating file {file_path}: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


def update_file_tool(
    agent: Any,
    file_path: str,
    content: str,
    mode: str = "replace",
    **kwargs,
) -> str:
    """
    Update an existing file with new content.

    Args:
        agent: The agent instance
        file_path: Path to the file (relative to workspace or absolute)
        content: New content to write
        mode: 'replace' to overwrite, 'append' to add to end
        **kwargs: Additional arguments

    Returns:
        str: Success message or error message
    """
    try:
        # Resolve path - if relative, use agent workspace
        if not os.path.isabs(file_path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = os.path.join(workspace_dir, file_path)
        else:
            full_path = file_path

        # Check if file exists
        if not os.path.exists(full_path):
            return f"Error: File does not exist at {full_path}. Use create_file to create new files."

        # Update file based on mode
        if mode == "append":
            with open(full_path, "a", encoding="utf-8") as f:
                f.write(content)
            action = "appended to"
        else:
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            action = "updated"

        # Add to memory
        agent.short_memory.add(
            role="File Operations",
            content=f"{action.capitalize()} file: {full_path}",
        )

        if agent.verbose:
            logger.info(f"{action.capitalize()} file: {full_path}")

        return f"Successfully {action} file: {full_path}"
    except Exception as e:
        error_msg = f"Error updating file {file_path}: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


def edit_file_tool(
    agent: Any,
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    **kwargs,
) -> str:
    """
    Replace an exact string in a file, leaving everything else untouched.

    Args:
        agent: The agent instance
        file_path: Path to the file (relative to workspace or absolute)
        old_string: Exact text to find. Must occur once unless ``replace_all``.
        new_string: Text to put in its place.
        replace_all: Replace every occurrence instead of requiring one.
        **kwargs: Additional arguments

    Returns:
        str: What was changed, or an error message

    Notes:
        Zero or several matches are refused and the count is named, rather
        than guessed at. A model that asked to change one thing and is told
        "3 matches" can add surrounding context and try again; one that had
        the first match silently edited cannot tell that happened.

        The alternative the loop offers today is update_file, which rewrites
        the whole file: it clobbers anything the model did not mean to touch
        and pays output tokens for every unchanged line.
    """
    try:
        if old_string == new_string:
            return (
                "Error: old_string and new_string are identical, so this "
                "edit would change nothing"
            )

        if not os.path.isabs(file_path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = os.path.join(workspace_dir, file_path)
        else:
            full_path = file_path

        if not os.path.exists(full_path):
            return (
                f"Error: File does not exist at {full_path}. Use "
                "create_file to create new files."
            )

        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read()

        occurrences = content.count(old_string)

        if occurrences == 0:
            return (
                f"Error: found 0 occurrences of that string in "
                f"{full_path}. Read the file and copy the text exactly, "
                "including indentation."
            )

        if occurrences > 1 and not replace_all:
            return (
                f"Error: found {occurrences} occurrences of that string in "
                f"{full_path}. Include surrounding lines so the match is "
                "unique, or pass replace_all=true."
            )

        updated = (
            content.replace(old_string, new_string)
            if replace_all
            else content.replace(old_string, new_string, 1)
        )

        with open(full_path, "w", encoding="utf-8") as f:
            f.write(updated)

        replaced = occurrences if replace_all else 1
        summary = (
            f"Replaced {replaced} occurrence"
            f"{'s' if replaced != 1 else ''} in {full_path}"
        )

        agent.short_memory.add(
            role="File Operations",
            content=summary,
        )

        if agent.verbose:
            logger.info(summary)

        return summary
    except Exception as e:
        error_msg = f"Error editing file {file_path}: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


def read_file_tool(agent: Any, file_path: str, **kwargs) -> str:
    """
    Read the contents of a file.

    Args:
        agent: The agent instance
        file_path: Path to the file (relative to workspace or absolute)
        **kwargs: Additional arguments

    Returns:
        str: File contents or error message
    """
    try:
        # Resolve path - if relative, use agent workspace
        if not os.path.isabs(file_path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = os.path.join(workspace_dir, file_path)
        else:
            full_path = file_path

        # Check if file exists
        if not os.path.exists(full_path):
            return f"Error: File does not exist at {full_path}"

        # Read file
        with open(full_path, "r", encoding="utf-8") as f:
            raw = f.read()
        content = truncate_tool_output(
            raw,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )

        # Add to memory
        agent.short_memory.add(
            role="File Operations",
            content=f"Read file: {full_path} ({len(raw)} characters)",
        )

        if agent.verbose:
            logger.info(f"Read file: {full_path}")

        return content
    except Exception as e:
        error_msg = f"Error reading file {file_path}: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


def list_directory_tool(
    agent: Any, directory_path: str = "", **kwargs
) -> str:
    """
    List files and directories in a specified path.

    Args:
        agent: The agent instance
        directory_path: Path to the directory (relative to workspace or absolute). Empty string for workspace root.
        **kwargs: Additional arguments

    Returns:
        str: Formatted list of directory contents
    """
    try:
        # Resolve path - if relative or empty, use agent workspace
        if not directory_path or not os.path.isabs(directory_path):
            workspace_dir = agent._get_agent_workspace_dir()
            if directory_path:
                full_path = os.path.join(
                    workspace_dir, directory_path
                )
            else:
                full_path = workspace_dir
        else:
            full_path = directory_path

        # Check if directory exists
        if not os.path.exists(full_path):
            return f"Error: Directory does not exist at {full_path}"

        if not os.path.isdir(full_path):
            return f"Error: Path is not a directory: {full_path}"

        # List directory contents
        items = []
        for item in sorted(os.listdir(full_path)):
            item_path = os.path.join(full_path, item)
            item_type = "DIR" if os.path.isdir(item_path) else "FILE"
            size = (
                os.path.getsize(item_path)
                if os.path.isfile(item_path)
                else 0
            )
            items.append(f"{item_type:4} {item:50} {size:>10} bytes")

        result = f"Directory listing for: {full_path}\n\n"
        result += "\n".join(items) if items else "Directory is empty"

        # Add to memory
        agent.short_memory.add(
            role="File Operations",
            content=f"Listed directory: {full_path} ({len(items)} items)",
        )

        if agent.verbose:
            logger.info(f"Listed directory: {full_path}")

        return result
    except Exception as e:
        error_msg = (
            f"Error listing directory {directory_path}: {str(e)}"
        )
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


def delete_file_tool(agent: Any, file_path: str, **kwargs) -> str:
    """
    Delete a file.

    Args:
        agent: The agent instance
        file_path: Path to the file (relative to workspace or absolute)
        **kwargs: Additional arguments

    Returns:
        str: Success message or error message
    """
    try:
        # Resolve path - if relative, use agent workspace
        if not os.path.isabs(file_path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = os.path.join(workspace_dir, file_path)
        else:
            full_path = file_path

        # Check if file exists
        if not os.path.exists(full_path):
            return f"Error: File does not exist at {full_path}"

        # Safety check - don't delete directories
        if os.path.isdir(full_path):
            return (
                f"Error: Path is a directory, not a file: {full_path}"
            )

        # Delete file
        os.remove(full_path)

        # Add to memory
        agent.short_memory.add(
            role="File Operations",
            content=f"Deleted file: {full_path}",
        )

        if agent.verbose:
            logger.info(f"Deleted file: {full_path}")

        return f"Successfully deleted file: {full_path}"
    except Exception as e:
        error_msg = f"Error deleting file {file_path}: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="File Operations",
            content=f"Error: {error_msg}",
        )
        return error_msg


_BASH_BLOCKLIST = [
    # Recursive/forced deletion
    ("rm", "-rf"),
    ("rm", "-fr"),
    ("rm", "-r"),
    # Pipe command output into a shell interpreter
    ("| sh",),
    ("| bash",),
    ("| zsh",),
    ("| python",),
    ("| python3",),
    ("| perl",),
    ("| ruby",),
    ("| node",),
    ("| php",),
    # Raw disk writes
    ("dd", "if="),
    ("mkfs",),
    ("> /dev/sd",),
    ("> /dev/nvme",),
    ("> /dev/mem",),
    ("> /dev/null",),
    # Fork bomb pattern
    (":(){",),
    # System shutdown / reboot
    ("shutdown",),
    ("reboot",),
    ("halt",),
    ("poweroff",),
    # Privilege escalation
    ("chmod 777 /",),
    ("chown", "/etc"),
    ("chown", "/bin"),
    ("sudo",),
    ("su -",),
    ("pkexec",),
    # Reading sensitive system files
    ("/etc/passwd",),
    ("/etc/shadow",),
    ("/etc/sudoers",),
    # Network exfiltration primitives
    ("curl", "-d"),
    ("wget", "--post"),
    ("nc ", "-e"),
    ("ncat", "-e"),
    # Environment/credential exposure
    ("printenv",),
    ("env |",),
    ("set |",),
    # History manipulation
    ("history -c",),
    ("unset histfile",),
]

_BASH_BLOCKLIST_REGEX = [
    # Command substitution feeding into sensitive commands
    _re.compile(r"\$\([^)]*\)\s*\|"),
    # Encoded commands (base64 decode piped to shell)
    _re.compile(r"base64\s+(-d|--decode).*\|\s*(ba)?sh"),
    # Writing to /etc or /bin
    _re.compile(r">\s*/etc/"),
    _re.compile(r">\s*/bin/"),
    _re.compile(r">\s*/usr/"),
    _re.compile(r">\s*/root/"),
]

_BASH_MAX_LENGTH = 512


def _check_bash_command(command: str) -> str | None:
    """Return a rejection reason if *command* matches a dangerous pattern, else None."""
    if len(command) > _BASH_MAX_LENGTH:
        if "<<" in command or ">" in command:
            # A heredoc or redirect this long is a file being written through
            # bash. Saying so stops the model shrinking the file and retrying.
            return (
                f"Command blocked: {len(command)} characters, over the "
                f"{_BASH_MAX_LENGTH} limit. Bash is not for writing files: "
                "put the content in create_file (new file) or update_file "
                "(existing file) and call that instead."
            )
        return (
            f"Command blocked: {len(command)} characters, over the "
            f"{_BASH_MAX_LENGTH} limit. Split it into shorter commands."
        )
    cmd_lower = command.lower()
    for pattern in _BASH_BLOCKLIST:
        if all(token in cmd_lower for token in pattern):
            return f"Command blocked: matches dangerous pattern {pattern!r}."
    for regex in _BASH_BLOCKLIST_REGEX:
        if regex.search(command):
            return "Command blocked: matches dangerous regex pattern."
    return None


def run_bash_tool(
    agent: Any, command: str, timeout_seconds: int = 60, **kwargs
) -> str:
    """
    Execute a bash/shell command on the terminal.

    Args:
        agent: The agent instance
        command: The bash/shell command to execute
        timeout_seconds: Maximum seconds to wait (default: 60)
        **kwargs: Additional arguments

    Returns:
        str: Command stdout and stderr, or error message
    """
    # --- Security: reject commands that match known-dangerous patterns --------
    rejection = _check_bash_command(command)
    if rejection:
        logger.warning(
            f"run_bash_tool blocked command: {command!r} — {rejection}"
        )
        agent.short_memory.add(
            role="Terminal",
            content=f"Blocked (security): {command[:100]}{'...' if len(command) > 100 else ''}",
        )
        return f"Error: {rejection}"
    try:
        # Runs in the process cwd, not the agent workspace
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=None,  # use process current working directory
            encoding="utf-8",
            errors="replace",
        )

        stdout = result.stdout or ""
        stderr = result.stderr or ""

        output_parts = []
        if stdout:
            output_parts.append(f"stdout:\n{stdout}")
        if stderr:
            output_parts.append(f"stderr:\n{stderr}")
        if not output_parts:
            output_parts.append("(no output)")

        result_msg = (
            f"Command exited with code {result.returncode}\n"
            + "\n".join(output_parts)
        )

        # Add to memory
        agent.short_memory.add(
            role="Terminal",
            content=f"Executed: {command[:100]}{'...' if len(command) > 100 else ''} -> exit {result.returncode}",
        )

        if agent.verbose:
            logger.info(f"Executed bash command: {command[:80]}...")

        return truncate_tool_output(
            result_msg.strip(),
            context_window=agent.context_length,
            model_name=agent.model_name,
        )
    except subprocess.TimeoutExpired:
        error_msg = f"Error: Command timed out after {timeout_seconds} seconds"
        logger.error(error_msg)
        agent.short_memory.add(
            role="Terminal",
            content=f"Timeout: {command[:80]}...",
        )
        return error_msg
    except Exception as e:
        error_msg = f"Error executing command: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="Terminal",
            content=f"Error: {error_msg}",
        )
        return error_msg


def grep_tool(
    agent: Any,
    pattern: str,
    path: str = "",
    recursive: bool = True,
    case_insensitive: bool = False,
    include_line_numbers: bool = True,
    file_pattern: str = "",
    context_lines: int = 0,
    **kwargs,
) -> str:
    """
    Search for a pattern in files using grep.

    Args:
        agent: The agent instance
        pattern: Regex or literal pattern to search for
        path: File or directory (relative to workspace or absolute). Defaults to workspace root.
        recursive: Search directories recursively (default True)
        case_insensitive: Case-insensitive matching (default False)
        include_line_numbers: Show line numbers (default True)
        file_pattern: Glob filter applied when searching a directory (e.g. '*.py')
        context_lines: Lines of context around each match (default 0)
        **kwargs: Additional arguments

    Returns:
        str: Matching lines or error message
    """
    try:
        # Resolve path
        if not path or not os.path.isabs(path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = (
                os.path.join(workspace_dir, path)
                if path
                else workspace_dir
            )
        else:
            full_path = path

        if not os.path.exists(full_path):
            return f"Error: Path does not exist: {full_path}"

        # Build grep argv (no shell=True — arguments are passed as a list)
        args = ["grep"]
        if recursive and os.path.isdir(full_path):
            args.append("-r")
        if case_insensitive:
            args.append("-i")
        if include_line_numbers:
            args.append("-n")
        if context_lines > 0:
            args.extend(["-C", str(int(context_lines))])
        if file_pattern and os.path.isdir(full_path):
            args.extend(["--include", file_pattern])
        args.append("--")
        args.append(pattern)
        args.append(full_path)

        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )

        stdout = result.stdout or ""
        stderr = result.stderr or ""

        # Truncate oversized output
        stdout = truncate_tool_output(
            stdout,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )

        if result.returncode == 0:
            output = stdout.strip() or "(no matches)"
        elif result.returncode == 1:
            output = "(no matches found)"
        else:
            output = f"grep error (exit {result.returncode})"
            if stderr:
                output += f": {stderr.strip()}"

        agent.short_memory.add(
            role="Grep",
            content=f"grep {pattern!r} in {full_path} -> {result.returncode}",
        )

        if agent.verbose:
            logger.info(f"grep {pattern!r} in {full_path}")

        return output
    except subprocess.TimeoutExpired:
        return "Error: grep timed out after 30 seconds"
    except Exception as e:
        error_msg = f"Error running grep: {str(e)}"
        logger.error(error_msg)
        return error_msg


def glob_tool(
    agent: Any,
    pattern: str,
    path: str = "",
    **kwargs,
) -> str:
    """
    Find files by name pattern, newest first.

    Args:
        agent: The agent instance
        pattern: Glob pattern matched against each path under the root,
            e.g. *.py or test_*.json. Matched recursively.
        path: Directory to search (relative to workspace or absolute).
            Defaults to the workspace root.
        **kwargs: Additional arguments

    Returns:
        str: Matching paths joined onto path as given, one per line, or a
            message saying nothing matched

    Notes:
        Newest first, because a model looking for "the file I just wrote" or
        "what changed" wants recency, and an alphabetical listing buries it.

        Paths come back joined onto path as given: relative to the
        workspace when path is relative, absolute when it is absolute. That
        is the form the other file tools accept back, so a result can be
        passed straight to read_file without editing.
    """
    try:
        if not path or not os.path.isabs(path):
            workspace_dir = agent._get_agent_workspace_dir()
            full_path = (
                os.path.join(workspace_dir, path)
                if path
                else workspace_dir
            )
        else:
            full_path = path

        root = Path(full_path)

        if not root.is_dir():
            return f"Error: Directory does not exist at {full_path}"

        matches = [
            match for match in root.rglob(pattern) if match.is_file()
        ]

        if not matches:
            return (
                f"(no files matching {pattern!r} under {full_path})"
            )

        matches.sort(key=lambda m: m.stat().st_mtime, reverse=True)

        listing = "\n".join(
            str(Path(path) / match.relative_to(root))
            for match in matches
        )

        output = truncate_tool_output(
            listing,
            context_window=agent.context_length,
            model_name=agent.model_name,
        )

        agent.short_memory.add(
            role="File Operations",
            content=(
                f"glob {pattern!r} in {full_path} -> "
                f"{len(matches)} files"
            ),
        )

        if agent.verbose:
            logger.info(
                f"glob {pattern!r} in {full_path} -> {len(matches)} files"
            )

        return output
    except Exception as e:
        error_msg = f"Error running glob {pattern!r}: {str(e)}"
        logger.error(error_msg)
        return error_msg


def create_sub_agent_tool(
    agent: Any, agents: List[Dict[str, str]], **kwargs
) -> str:
    """
    Create one or more sub-agents that can work on specialized tasks.
    Sub-agents are cached in the main agent's sub_agents dictionary.

    Args:
        agent: The main agent instance
        agents: List of agent specifications with agent_name, agent_description, and optional system_prompt
        **kwargs: Additional arguments

    Returns:
        str: Success message with created agent IDs or error message
    """
    try:
        # Initialize sub_agents dict if it doesn't exist
        if not hasattr(agent, "sub_agents"):
            agent.sub_agents = {}

        created_agents = []

        for agent_spec in agents:
            agent_name = agent_spec.get("agent_name")
            agent_description = agent_spec.get("agent_description")
            system_prompt = agent_spec.get("system_prompt")

            if not agent_name or not agent_description:
                return "Error: Each agent must have agent_name and agent_description"

            agent_id = f"sub-agent-{uuid.uuid4().hex[:8]}"

            # Import Agent class to create sub-agent
            from swarms.structs.agent import Agent

            # Without tools a sub-agent is strictly weaker than asking the parent
            parent_tools = list(getattr(agent, "tools", None) or [])

            # Create sub-agent with the same LLM and tools as parent
            sub_agent = Agent(
                id=agent_id,
                agent_name=agent_name,
                agent_description=agent_description,
                # Omitted when the spec has none, so the sub-agent keeps the default prompt rather than None.
                **(
                    {"system_prompt": system_prompt}
                    if system_prompt is not None
                    else {}
                ),
                model_name=agent.model_name,
                tools=parent_tools,
                # Finite even for an auto parent, so sub-agents cannot recurse
                max_loops=5 if parent_tools else 1,
                output_type="final",
                print_on=getattr(agent, "print_on", False),
                verbose=agent.verbose,
            )

            # Cache the sub-agent
            agent.sub_agents[agent_id] = {
                "agent": sub_agent,
                "name": agent_name,
                "description": agent_description,
                "system_prompt": system_prompt,
                "created_at": str(
                    __import__("datetime").datetime.now()
                ),
            }

            created_agents.append(f"{agent_name} (ID: {agent_id})")

            if agent.verbose:
                logger.info(
                    f"Created sub-agent: {agent_name} with ID {agent_id}"
                )

        # Add to memory
        result_msg = (
            f"Successfully created {len(created_agents)} sub-agent(s): "
            + ", ".join(created_agents)
        )
        agent.short_memory.add(
            role="Sub-Agent Management",
            content=result_msg,
        )

        return result_msg

    except Exception as e:
        error_msg = f"Error creating sub-agents: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="Sub-Agent Management",
            content=f"Error: {error_msg}",
        )
        return error_msg


def assign_task_tool(
    agent: Any,
    assignments: List[Dict[str, str]],
    wait_for_completion: bool = True,
    **kwargs,
) -> str:
    """
    Assign tasks to one or more sub-agents. Tasks are executed asynchronously.

    Args:
        agent: The main agent instance
        assignments: List of task assignments with agent_id and task
        wait_for_completion: Whether to wait for all tasks to complete
        **kwargs: Additional arguments

    Returns:
        str: Results from all sub-agents or error message
    """
    try:
        # The managed SubagentRegistry, so retries, cancellation and result gathering stay consistent.
        registry = _find_registry(agent)

        # Check if sub_agents exist
        if not hasattr(agent, "sub_agents") or not agent.sub_agents:
            return "Error: No sub-agents have been created. Use create_sub_agent first."

        # Validate all agent IDs exist
        for assignment in assignments:
            agent_id = assignment.get("agent_id")
            if agent_id not in agent.sub_agents:
                return f"Error: Sub-agent with ID '{agent_id}' not found. Available agents: {list(agent.sub_agents.keys())}"

        # Dispatch via registry (preferred)
        task_mappings: List[Dict[str, str]] = []
        spawned_task_ids: List[str] = []
        if registry is not None:
            for idx, assignment in enumerate(assignments):
                agent_id = assignment.get("agent_id")
                task = assignment.get("task")
                user_task_id = assignment.get(
                    "task_id", f"task-{idx + 1}"
                )

                sub_agent_data = agent.sub_agents[agent_id]
                sub_agent = sub_agent_data["agent"]
                spawned_task_id = registry.spawn(
                    agent=sub_agent,
                    task=task,
                    parent_id=getattr(agent, "id", None),
                    depth=0,
                    max_retries=0,
                    retry_on=None,
                    fail_fast=False,
                )
                spawned_task_ids.append(spawned_task_id)
                task_mappings.append(
                    {
                        "spawned_task_id": spawned_task_id,
                        "user_task_id": user_task_id,
                        "agent_id": getattr(
                            sub_agent, "id", agent_id
                        ),
                        "agent_name": sub_agent_data.get(
                            "name", "Unknown"
                        ),
                    }
                )

        # Execute tasks
        if wait_for_completion:
            # Completion order is not guaranteed, results are mapped by spawned_task_id
            registry.gather(strategy="wait_all", timeout=None)

            # Format results based on registry state
            results_by_spawned_id = registry.get_results()
            result_lines = [
                f"Completed {len(task_mappings)} task assignment(s):\n"
            ]

            for mapping in task_mappings:
                spawned_task_id = mapping["spawned_task_id"]
                agent_name = mapping["agent_name"]
                user_task_id = mapping["user_task_id"]

                value = results_by_spawned_id.get(spawned_task_id)
                if isinstance(value, Exception):
                    result_lines.append(
                        f"\n[{agent_name}] Task {user_task_id} FAILED:"
                    )
                    result_lines.append(f"Error: {str(value)}\n")
                else:
                    result_lines.append(
                        f"\n[{agent_name}] Task {user_task_id}:"
                    )
                    result_lines.append(f"Result: {value}\n")

            result_msg = "\n".join(result_lines)

            # Add to memory
            agent.short_memory.add(
                role="Sub-Agent Execution",
                content=result_msg,
            )

            if agent.verbose:
                logger.info(
                    f"Completed {len(task_mappings)} sub-agent task(s)"
                )

            return result_msg
        else:
            # Fire and forget, the spawned ids let callers poll or cancel later
            lines = [
                f"Dispatched {len(task_mappings)} task(s) to sub-agents (registry async mode).",
                "Spawned task IDs:",
            ]
            for mapping in task_mappings:
                lines.append(
                    f"- [{mapping['agent_name']}] {mapping['user_task_id']} -> {mapping['spawned_task_id']}"
                )
            return "\n".join(lines)

    except Exception as e:
        error_msg = f"Error assigning tasks to sub-agents: {str(e)}"
        logger.error(error_msg)
        agent.short_memory.add(
            role="Sub-Agent Execution",
            content=f"Error: {error_msg}",
        )
        return error_msg


def _find_registry(agent: Any) -> SubagentRegistry:
    """
    Helper to access or lazily create the sub-agent registry for an agent.
    The registry instance is stored on the agent as _subagent_registry.
    """
    existing = getattr(agent, "_subagent_registry", None)
    if isinstance(existing, SubagentRegistry):
        return existing

    max_depth = getattr(agent, "max_subagent_depth", 3)
    registry = SubagentRegistry(max_depth=max_depth)
    setattr(agent, "_subagent_registry", registry)
    return registry


def _resolve_sub_agents_by_name(agent: Any, agent_name: str):
    """
    Helper to find sub-agent entries matching a given name.
    Returns a list of (sub_agent_id, sub_agent_data) tuples.
    """
    if not hasattr(agent, "sub_agents") or not agent.sub_agents:
        return []

    matches = []
    for sub_id, data in agent.sub_agents.items():
        name = data.get("name") or getattr(
            data.get("agent", None), "agent_name", None
        )
        if name == agent_name:
            matches.append((sub_id, data))
    return matches


def check_sub_agent_status_tool(
    agent: Any, agent_name: str, **kwargs
) -> str:
    """
    Inspect async task status for a sub-agent identified by name.
    Uses the agent's SubagentRegistry to report per-task status.
    """
    registry = _find_registry(agent)
    matches = _resolve_sub_agents_by_name(agent, agent_name)
    if not matches:
        return (
            f"Error: No sub-agents found with name '{agent_name}'. "
            "Use create_sub_agent first."
        )

    # Collect tasks whose agent matches any of the resolved sub-agent objects
    sub_agent_objects = {
        data["agent"] for _, data in matches if "agent" in data
    }
    tasks_by_agent = {}
    for task_id, st in registry.tasks.items():
        task_agent = getattr(st, "agent", None)
        if (
            task_agent in sub_agent_objects
            or getattr(task_agent, "agent_name", None) == agent_name
        ):
            tasks_by_agent.setdefault(task_agent, []).append(
                (task_id, st)
            )

    if not tasks_by_agent:
        return f"No async tasks found in registry for sub-agent '{agent_name}'."

    lines: List[str] = [
        f"Async status for sub-agent '{agent_name}':",
    ]

    for task_agent, task_entries in tasks_by_agent.items():
        display_name = getattr(
            task_agent, "agent_name", repr(task_agent)
        )
        lines.append(f"\nSub-agent: {display_name}")
        for task_id, st in task_entries:
            duration = (
                st.completed_at - st.created_at
                if st.completed_at is not None
                else None
            )
            duration_str = (
                f"{duration:.2f}s"
                if duration is not None
                else "in-progress"
            )
            lines.append(
                f"- Task ID: {task_id} | "
                f"status={st.status.value} | "
                f"depth={st.depth} | "
                f"retries={st.retries}/{st.max_retries} | "
                f"duration={duration_str}"
            )

    result_msg = "\n".join(lines)
    agent.short_memory.add(
        role="Sub-Agent Execution",
        content=result_msg,
    )
    if getattr(agent, "verbose", False):
        logger.info(result_msg)
    return result_msg


def cancel_sub_agent_tasks_tool(
    agent: Any, agent_name: str, **kwargs
) -> str:
    """
    Cancel any pending or running async tasks for a sub-agent identified by name.
    Uses the agent's SubagentRegistry cancel() method.
    """
    registry = _find_registry(agent)
    if registry is None:
        return (
            "Error: Sub-agent registry is not available on this agent "
            "instance. Async tasks cannot be cancelled."
        )

    matches = _resolve_sub_agents_by_name(agent, agent_name)
    if not matches:
        return (
            f"Error: No sub-agents found with name '{agent_name}'. "
            "Use create_sub_agent first."
        )

    sub_agent_objects = {
        data["agent"] for _, data in matches if "agent" in data
    }

    cancelled = 0
    not_cancellable = 0

    for task_id, st in registry.tasks.items():
        task_agent = getattr(st, "agent", None)
        if (
            task_agent in sub_agent_objects
            or getattr(task_agent, "agent_name", None) == agent_name
        ):
            if st.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                not_cancellable += 1
                continue
            if registry.cancel(task_id):
                cancelled += 1
            else:
                not_cancellable += 1

    if cancelled == 0 and not_cancellable == 0:
        msg = (
            f"No async tasks are currently registered for sub-agent "
            f"'{agent_name}'."
        )
    else:
        msg = (
            f"Cancelled {cancelled} async task(s) and skipped "
            f"{not_cancellable} already finished or non-cancellable "
            f"task(s) for sub-agent '{agent_name}'."
        )

    agent.short_memory.add(
        role="Sub-Agent Execution",
        content=msg,
    )
    if getattr(agent, "verbose", False):
        logger.info(msg)
    return msg
