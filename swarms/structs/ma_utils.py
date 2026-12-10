import random
from typing import Any, Callable, Dict, List, Optional, Union

from swarms.prompts.collaborative_prompts import (
    get_multi_agent_collaboration_prompt_one,
)
from swarms.utils.litellm_wrapper import LiteLLM

models = [
    "anthropic/claude-sonnet-5-5",
    "openai/gpt-6-luna",
    "groq/openai/gpt-oss-120b",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-6.1-sol",
    "openai/gpt-5.4",
    "groq/openai/gpt-oss-20b",
    "openai/gpt-5.6-luna",
]


def list_all_agents(
    agents: List[Union[Callable, Any]],
    conversation: Optional[Any] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    add_to_conversation: Optional[bool] = False,
    add_collaboration_prompt: Optional[bool] = True,
) -> str:
    """Lists all agents in a swarm and optionally adds them to a conversation.

    This function compiles information about all agents in a swarm, including their names and descriptions.
    It can optionally add this information to a conversation history.

    Args:
        agents (List[Union[Agent, Any]]): List of agents to list information about
        conversation (Any): Conversation object to optionally add agent information to
        name (str): Name of the swarm/group of agents
        add_to_conversation (bool, optional): Whether to add agent information to conversation. Defaults to False.

    Returns:
        str: Formatted string containing information about all agents

    Example:
        >>> agents = [agent1, agent2]
        >>> conversation = Conversation()
        >>> agent_info = list_all_agents(agents, conversation, "MySwarm")
        >>> print(agent_info)
        Swarm: MySwarm
        Total Agents: 2

        Agent: Agent1
        Description: First agent description...

        Agent: Agent2
        Description: Second agent description...
    """

    # Compile and describe all agents in the team
    total_agents = len(agents)

    all_agents = ""
    if name:
        all_agents += f"Team Name: {name}\n"
    if description:
        all_agents += f"Team Description: {description}\n"
    all_agents += "These are the agents in your team. Each agent has a specific role and expertise to contribute to the team's objectives.\n"
    all_agents += f"Total Agents: {total_agents}\n\n"
    all_agents += "Below is a summary of your team members and their primary responsibilities:\n"
    all_agents += "| Agent Name | Description |\n"
    all_agents += "|------------|-------------|\n"
    for agent in agents:
        agent_name = getattr(
            agent,
            "agent_name",
            getattr(agent, "name", "Unknown Agent"),
        )
        # Try to get a meaningful description or fallback to system prompt
        agent_desc = getattr(agent, "description", None)
        if not agent_desc:
            agent_desc = getattr(agent, "system_prompt", "")
            if len(agent_desc) > 50:
                agent_desc = agent_desc[:50] + "..."
        all_agents += f"| {agent_name} | {agent_desc} |\n"

    all_agents += (
        "\nEach agent is designed to handle tasks within their area of expertise. "
        "Collaborate effectively by assigning tasks according to these roles."
    )

    if add_to_conversation:
        # Add the agent information to the conversation
        conversation.add(
            role="System",
            content=all_agents,
        )

        return None

    elif add_collaboration_prompt:
        all_agents += get_multi_agent_collaboration_prompt_one(
            agents=all_agents
        )
        return all_agents

    return all_agents


def set_random_models_for_agents(
    agents: Optional[Union[List[Callable], Callable]] = None,
    model_names: List[str] = models,
) -> Union[List[Callable], Callable, str]:
    """Sets random models for agents in the swarm or returns a random model name.

    Args:
        agents (Optional[Union[List[Agent], Agent]]): Either a single agent, list of agents, or None
        model_names (List[str], optional): List of model names to choose from. Defaults to models.

    Returns:
        Union[List[Agent], Agent, str]: The agent(s) with randomly assigned models or a random model name
    """
    if agents is None:
        return random.choice(model_names)

    for agent in agents if isinstance(agents, list) else [agents]:
        agent.model_name = random.choice(model_names)

        # A client the caller passed in is theirs to keep
        if isinstance(getattr(agent, "llm", None), LiteLLM):
            agent.llm_handling()

    return agents


def create_agent_map(
    agents: List[Union[Callable, Any]],
) -> Dict[str, Union[Callable, Any]]:
    """Creates a map of agent names to agents for fast lookup.

    Args:
        agents (List[Union[Callable, Any]]): List of agents to create a map of. Each agent should either be:
            - A callable with a __name__ attribute
            - An object with an agent_name or name attribute

    Returns:
        Dict[str, Union[Callable, Any]]: Map of agent names to agents

    Examples:
        >>> def agent1(): pass
        >>> def agent2(): pass
        >>> agents = [agent1, agent2]
        >>> agent_map = create_agent_map(agents)
        >>> print(agent_map.keys())
        dict_keys(['agent1', 'agent2'])

        >>> class Agent:
        ...     def __init__(self, name):
        ...         self.agent_name = name
        >>> agents = [Agent("bot1"), Agent("bot2")]
        >>> agent_map = create_agent_map(agents)
        >>> print(agent_map.keys())
        dict_keys(['bot1', 'bot2'])

    Raises:
        ValueError: If agents list is empty or contains duplicate agent names
        TypeError: If any agent lacks required name attributes
    """
    if not agents:
        raise ValueError("Agents list cannot be empty")

    names: List[str] = []

    for agent in agents:
        name = (
            getattr(agent, "agent_name", None)
            or getattr(agent, "name", None)
            or getattr(agent, "__name__", None)
        )
        if not name or not isinstance(name, str):
            raise TypeError(
                f"Agent {agent!r} lacks required name attribute (agent_name, name, or __name__)"
            )
        names.append(name)

    check_duplicate_agent_names(names)

    return dict(zip(names, agents))


def check_duplicate_agent_names(
    agents: List[Any], allow_repeats: bool = False
) -> None:
    """Raise ValueError when two agents in a list share a name.

    An agent's name is its agent_name, or its name when it has no
    agent_name, as a nested swarm does. A string is taken as the name
    itself, and an entry with no name is skipped.

    Args:
        agents: The agents, or agent names, given to a multi-agent structure.
        allow_repeats: Allow the same agent to be listed more than once.

    Returns:
        None.

    Raises:
        ValueError: Two agents in the list share a name.
    """
    owners: Dict[str, Any] = {}

    for agent in agents:
        name = (
            agent
            if isinstance(agent, str)
            else getattr(agent, "agent_name", None)
            or getattr(agent, "name", None)
        )

        if not name:
            continue

        if name in owners and not (
            allow_repeats and owners[name] is agent
        ):
            raise ValueError(
                f"Duplicate agent name {name!r}: give each agent "
                "its own agent_name."
            )

        owners[name] = agent
