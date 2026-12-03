import asyncio
import inspect
import json
import os
import threading
import time
import uuid
from contextlib import nullcontext
from functools import cached_property, lru_cache
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Type,
    Union,
)

from loguru import logger
from pydantic import BaseModel, ValidationError

from swarms.agents.agent_marketplace_handler import (
    AgentMarketplaceHandler,
)
from swarms.agents.auto_context_management import (
    AutoContextManagement,
)
from swarms.agents.autonomous_loop import AutonomousAgentLoop
from swarms.agents.context_compressor import ContextCompressor
from swarms.agents.llm_manager import (
    DEFAULT_MODEL_NAME,
    LLMManager,
)
from swarms.agents.skills_manager import SkillsManager
from swarms.agents.tool_manager import ToolManager
from swarms.prompts.autonomous_agent_prompt import (
    get_autonomous_agent_prompt,
)
from swarms.prompts.max_loop_prompt import generate_reasoning_prompt
from swarms.prompts.prompt_generator_optimizer import (
    OPENAI_PROMPT_GENERATOR_SYS_PROMPT,
)
from swarms.prompts.react_base_prompt import REACT_SYS_PROMPT
from swarms.prompts.safety_prompt import SAFETY_PROMPT
from swarms.schemas.agent_errors import (
    AgentInitializationError,
    AgentLLMError,
    AgentOutputSchemaError,
    AgentRunError,  # noqa: F401  re-exported from this module
    AgentToolExecutionError,
)
from swarms.schemas.mcp_schemas import (
    MCPConnection,
    MCPOAuthConfig,
)
from swarms.structs.agent_roles import agent_roles
from swarms.structs.autonomous_loop_utils import (
    MAX_PLANNING_ATTEMPTS,
    MAX_SUBTASK_ITERATIONS,
    MAX_SUBTASK_LOOPS,
    get_summary_prompt,
)
from swarms.structs.comms_channel import CommsChannel
from swarms.structs.context_utils import agent_answer
from swarms.structs.conversation import Conversation
from swarms.structs.ma_utils import set_random_models_for_agents
from swarms.structs.safe_loading import (
    SafeLoaderUtils,
    SafeStateManager,
)
from swarms.structs.transforms import (
    MessageTransforms,
    TransformConfig,
    handle_transforms,
)
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_error,
    capture_init,
    trace_run,
)
from swarms.tools.base_tool import BaseTool
from swarms.tools.dynamic_tool_loader import (
    DynamicToolLoader,
)
from swarms.tools.mcp_manager import MCPManager
from swarms.utils.file_processing import create_file_in_folder
from swarms.utils.formatter import formatter
from swarms.utils.generate_id import generate_id
from swarms.utils.get_reasoning_efforts import ReasoningEffort
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.index import (
    exists,
    format_data_structure,
)
from swarms.utils import llm_backend
from swarms.utils.litellm_tokenizer import count_tokens
from swarms.utils.litellm_wrapper import LiteLLM, empty_usage
from swarms.utils.output_types import OutputType
from swarms.utils.workspace_manager import WorkspaceManager
from swarms.utils.workspace_utils import get_workspace_dir


@lru_cache(maxsize=None)
def _model_info(model_name: str) -> Dict[str, Any]:
    try:
        return llm_backend.get_model_info(model_name)
    except Exception:
        return {}


# Agent output types
ToolUsageType = Union[BaseModel, Dict[str, Any]]

DEFAULT_AGENT_DESCRIPTION = "An autonomous agent that can perform tasks and learn from experience powered by Swarms"


def reset_agents(agents: Iterable[Any]) -> None:
    """
    Start each agent over on a fresh conversation.

    Args:
        agents (Iterable[Any]): Agents to reset. Anything that is not an Agent is skipped.
    """
    for agent in agents:
        if isinstance(agent, Agent):
            agent.reset()


def _threadsafe_callback(
    callback: Optional[Callable[[str], Any]],
) -> Optional[Callable[[str], None]]:
    """Wrap a callback so a worker thread can drive an async one on the running loop.

    Args:
        callback: A sync or async function taking a token, or None.

    Returns:
        Optional[Callable[[str], None]]: A blocking function for the thread to call.
    """
    if callback is None:
        return None
    loop = asyncio.get_running_loop()

    async def _wait(awaitable):
        return await awaitable

    def call(token):
        result = callback(token)
        if inspect.isawaitable(result):
            asyncio.run_coroutine_threadsafe(
                _wait(result), loop
            ).result()

    return call


class _StreamClosed(BaseException):
    """Stops a run_stream run once its reader has closed the stream.

    A BaseException, so the run's error handling and fallback models let it pass.
    """


class Agent:
    """
    Agent is the backbone to connect LLMs with tools and long term memory. Agent also provides the ability to
    ingest any type of docs like PDFs, Txts, Markdown, Json, and etc for the agent. Here is a list of features.

    Args:
        llm (Any): The language model to use
        max_loops (int): The maximum number of loops to run
        stopping_condition (Callable): The stopping condition to use
        loop_interval (int): The loop interval
        retry_attempts (int): Retries litellm makes after a failed model call, with backoff on rate limits
        stopping_token (str): A stop sequence sent to the provider, which ends generation when the model produces it.
        dynamic_loops (bool): Enable dynamic loops
        interactive (bool): Enable interactive mode
        dashboard (bool): Enable dashboard
        agent_name (str): The name of the agent
        agent_description (str): The description of the agent
        description (Optional[str]): Another name for agent_description, used when agent_description is left unset. If both are set, agent_description wins.
        system_prompt (Optional[str]): The system prompt. Defaults to None, which sends no system prompt. With max_loops="auto" the autonomous loop prompt is used, and a custom prompt has it appended.
        tools (List[BaseTool]): The tools to use
        dynamic_temperature_enabled (bool): Enable dynamic temperature
        saved_state_path (str): The path to the saved state
        autosave (bool): Autosave the state
        context_length (Optional[int]): The model's input window in tokens. Defaults to 128000. None looks it up from the model.
        context_compression (Optional[bool]): Summarise the history once it reaches 90 percent of context_length. Defaults to None, which turns it on only when max_loops is "auto".
        auto_context_management (Union[bool, str, AutoContextManagement]): Enable Context Language Model (CLM) self-managed context as an editable file. Pass True for defaults, a string to inject natural-language steering guidance, or an AutoContextManagement instance for custom configuration. Defaults to False.
        transforms (Optional[Union[TransformConfig, dict]]): Message transformation configuration for handling context limits
        user_name (str): The user name
        long_term_memory (BaseVectorDatabase): The long term memory
        fallback_model_name (str): A single fallback model, folded into fallback_models
        fallback_models (List[str]): Models to try, in order, when a model fails. An explicit model_name runs first; without one, the first entry is the primary. Every run starts at the primary
        preset_stopping_token (bool): Use "<DONE>" as the stopping token.
        streaming_on (bool): Enable basic streaming with formatted panels
        stream (bool): Enable detailed token-by-token streaming with metadata (citations, tokens used, etc.)
        streaming_callback (Optional[Callable[[str], None]]): Callback function to receive streaming tokens in real-time. Defaults to None.
        verbose (bool): Enable verbose mode
        stopping_func (Callable): The stopping function
        custom_exit_command (str): The custom exit command
        tool_schema (ToolUsageType): The tool schema
        output_type (agent_output_type): The output type. Supported: 'str', 'string', 'list', 'json', 'dict', 'yaml'.
        output_schema (Optional[Type[BaseModel]]): A Pydantic model sent to the provider as response_format. run and arun then return a validated instance of it instead of output_type's format, or raise AgentOutputSchemaError. Not supported with max_loops="auto". Defaults to None.
        list_base_models (List[BaseModel]): The list of base models
        rules (str): The rules
        planning_prompt (str): The planning prompt
        max_tokens (Optional[int]): The most tokens per response. Defaults to 16384. None looks up the model's own output limit.
        temperature (float): The temperature
        workspace_dir (str, optional): Ignored - workspace directory is always read from
            the 'workspace_dir' environment variable. Defaults to 'agent_workspace' if
            the environment variable is not set.
        marketplace_prompt_id (str): The unique UUID identifier of a prompt from the Swarms marketplace.
            When provided, the agent will automatically fetch and load the prompt from the marketplace
            as the system prompt. This enables one-line prompt loading from the Swarms marketplace.
            Requires the SWARMS_API_KEY environment variable to be set.
        skills_dir (str): Path to directory containing Agent Skills in SKILL.md format.
            Implements Anthropic's Agent Skills framework for modular, composable capabilities.
            Each subdirectory should contain a SKILL.md file with YAML frontmatter (name, description)
            and markdown instructions. Skills are auto-loaded into system prompt for context-aware activation.
            Example: skills_dir="./skills" loads from ./skills/*/SKILL.md
        think_tool (bool): Whether the autonomous looper (max_loops="auto") offers the
            `think` tool. Defaults to False. A `think` call spends a full round-trip to
            produce reasoning the model could emit inline alongside its actions, so it is
            off unless asked for. Enable it for models that do not reason natively, or
            when an explicit analysis step is worth the extra turn. When False, the system
            prompt is adjusted to match so the model is not told to call a tool it lacks.
        max_planning_attempts (int): Autonomous loop (max_loops="auto") only. How many
            times to ask the model for a plan before giving up. Defaults to 5.
        max_subtask_iterations (int): Autonomous loop only. Ceiling on execution
            iterations across the whole run, which is also its worst-case number of
            LLM calls. Defaults to 100.
        max_subtask_loops (int): Autonomous loop only. Ceiling on iterations spent
            inside any one subtask before moving on. Defaults to 20.
        selected_tools (Union[str, List[str]]): Tools to enable for the autonomous looper when max_loops="auto".
            Available tools: "create_plan", "think", "subtask_done", "complete_task", "respond_to_user",
            "create_file", "update_file", "read_file", "list_directory", "delete_file", "run_bash",
            "create_sub_agent", "assign_task".
            Defaults to "all" (all tools enabled). Pass a list of tool names to restrict tools, or "all"
            for unrestricted access. Use this to control which tools the agent can use during autonomous execution.
        prompt_caching (bool): Enable provider-side prompt caching. When True, ephemeral
            cache_control breakpoints are added to the stable prefix of each request (system
            prompt, tools, and the last message) so it is cached and re-billed at a discount.
            Applies to the Anthropic model family (Claude on Anthropic / Bedrock / Vertex);
            providers that cache automatically (e.g. OpenAI) are left untouched. Defaults to False.
        cache_config (dict): Fine-grained prompt-caching options; only consulted when
            prompt_caching=True. All keys optional:
                "ttl" (str): "5m" (default) or "1h" for Anthropic's extended cache.
                "cache_system_prompt" (bool): cache the system prefix (default True).
                "cache_messages" (bool): cache through the last message (default True).
                "cache_tools" (bool): cache the tool-definitions block (default True).
                "override" (bool): force cache_control injection on/off regardless of the
                    detected provider (e.g. opt Gemini/Vertex in, or a custom alias out).
                    Default None (auto-detect: Anthropic only).
                "prompt_cache_key" (str): OpenAI routing hint for higher cache hit rates.
                "prompt_cache_retention" (str): OpenAI cache TTL ("in_memory" | "24h").
            Defaults to None.
        mcp_url (Union[str, MCPConnection, dict]): A single MCP server. Pass a URL string for
            an unauthenticated server, or an MCPConnection/dict to configure auth, transport,
            headers and timeouts.
        mcp_urls (List[Union[str, MCPConnection, dict]]): Several MCP servers. Tools from every
            server are merged and each tool call is routed back to the server that owns it.
        mcp_config (Union[MCPConnection, dict]): A single MCP server given as a connection object.
        mcp_configs (List[Union[MCPConnection, dict]]): Several MCP servers given as connection objects.
        mcp_api_key (str): API key applied to every MCP server that does not define its own.
            Sent as "Authorization: Bearer <key>" by default; override the header or prefix
            per-server with MCPConnection(api_key_header=..., api_key_prefix=...). Supports
            "env:MY_VAR" / "${MY_VAR}" indirection so secrets stay out of code.
        mcp_authorization_token (str): Bearer token applied to every MCP server that does not
            define its own. Equivalent to mcp_api_key with the default header/prefix.
        mcp_oauth (Union[MCPOAuthConfig, dict]): OAuth 2.1 settings applied to every MCP server
            without its own. Supports the interactive authorization-code flow (PKCE + dynamic
            client registration, tokens cached on disk), the headless client_credentials grant,
            and pre-issued access tokens.
        mcp_headers (Dict[str, str]): Extra headers merged into every MCP request.
        mcp_transport (str): Force a transport for every MCP server: "streamable_http", "sse",
            "stdio", or "auto". Defaults to auto-detection from the URL.
        mcp_timeout (int): Request timeout in seconds for every MCP server. Defaults to 30.
        channel (CommsChannel): A shared channel such as FileChannel. When no messages are
            passed, the agent reads the channel as prior turns and posts the task once; after a
            successful run it posts its final answer. Defaults to None.

    Methods:
        run: Run the agent
        run_concurrent: Run the agent concurrently
        save: Save the agent
        load: Load the agent
        validate_response: Validate the response
        print_history_and_memory: Print the history and memory
        step: Step through the agent
        run_with_timeout: Run the agent with a timeout
        load_skills_metadata: Load Agent Skills metadata from directory
        load_full_skill: Load complete skill content (Tier 2 loading)
        analyze_feedback: Analyze the feedback
        interactive_run: Run the agent in interactive mode
        streamed_generation: Stream the generation of the response
        save_state: Save the state
        truncate_history: Truncate the history
        add_task_to_memory: Add the task to the memory
        print_dashboard: Print the dashboard
        loop_count_print: Print the loop count
        streaming: Stream the content
        _history: Generate the history
        _dynamic_prompt_setup: Setup the dynamic prompt
        run_async: Run the agent asynchronously
        run_async_concurrent: Run the agent asynchronously and concurrently
        run_async_concurrent: Run the agent asynchronously and concurrently
        construct_dynamic_prompt: Construct the dynamic prompt


    Examples:
    >>> from swarms import Agent
    >>> agent = Agent(model_name="gpt-5.4", max_loops=1)
    >>> response = agent.run("Generate a report on the financials.")
    >>> print(response)
    >>> # Generate a report on the financials.

    >>> # Detailed token streaming example
    >>> agent = Agent(model_name="gpt-5.4", max_loops=1, stream=True)
    >>> response = agent.run("Tell me a story.")  # Will stream each token with detailed metadata
    >>> print(response)  # Final complete response

    >>> # Fallback model example
    >>> agent = Agent(
    ...     model_name="gpt-5.4",
    ...     fallback_models=["claude-sonnet-4-6", "gpt-5.4-mini"],
    ...     max_loops=1
    ... )
    >>> response = agent.run("Generate a report on the financials.")

    >>> # Marketplace prompt example - load a prompt in one line
    >>> agent = Agent(
    ...     model_name="gpt-5.4",
    ...     marketplace_prompt_id="550e8400-e29b-41d4-a716-446655440000",
    ...     max_loops=1
    ... )
    >>> response = agent.run("Execute the marketplace prompt task")
    >>> # The agent automatically loads the system prompt from the Swarms marketplace

    """

    def __init__(
        self,
        id: Optional[str] = None,
        agent_name: Optional[str] = "swarm-worker-01",
        agent_description: Optional[str] = DEFAULT_AGENT_DESCRIPTION,
        system_prompt: Optional[str] = None,
        llm: Optional[Any] = None,
        max_loops: Optional[Union[int, str]] = 1,
        stopping_condition: Optional[Callable[[str], bool]] = None,
        loop_interval: Optional[int] = 0,
        retry_attempts: Optional[int] = 3,
        stopping_token: Optional[str] = None,
        dynamic_loops: Optional[bool] = False,
        interactive: Optional[bool] = False,
        dashboard: Optional[bool] = False,
        tools: List[Callable] = None,
        dynamic_temperature_enabled: Optional[bool] = False,
        saved_state_path: Optional[str] = None,
        autosave: Optional[bool] = False,
        context_length: Optional[int] = 128000,
        transforms: Optional[Union[TransformConfig, dict]] = None,
        user_name: Optional[str] = "Human",
        long_term_memory: Optional[Union[Callable, Any]] = None,
        fallback_model_name: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        preset_stopping_token: Optional[bool] = False,
        streaming_on: Optional[bool] = False,
        stream: Optional[bool] = False,
        streaming_callback: Optional[Callable[[str], None]] = None,
        verbose: Optional[bool] = False,
        stopping_func: Optional[Callable] = None,
        custom_exit_command: Optional[str] = "exit",
        tool_schema: ToolUsageType = None,
        output_type: OutputType = "str-all-except-first",
        output_schema: Optional[Type[BaseModel]] = None,
        list_base_models: Optional[List[BaseModel]] = None,
        rules: str = None,  # type: ignore
        planning_prompt: Optional[str] = None,
        max_tokens: Optional[int] = 16384,
        temperature: Optional[float] = None,
        tags: Optional[List[str]] = None,
        auto_generate_prompt: bool = False,
        plan_enabled: bool = False,
        model_name: Optional[str] = None,
        llm_args: dict = None,
        prompt_caching: bool = False,
        cache_config: dict = None,
        load_state_path: str = None,
        role: agent_roles = "worker",
        print_on: bool = True,
        tools_list_dictionary: Optional[List[Dict[str, Any]]] = None,
        mcp_url: Optional[Union[str, MCPConnection, Dict]] = None,
        mcp_urls: Optional[
            List[Union[str, MCPConnection, Dict]]
        ] = None,
        react_on: bool = False,
        safety_prompt_on: bool = False,
        random_models_on: bool = False,
        mcp_config: Optional[Union[MCPConnection, Dict]] = None,
        mcp_configs: Optional[
            List[Union[MCPConnection, Dict]]
        ] = None,
        mcp_api_key: Optional[str] = None,
        mcp_authorization_token: Optional[str] = None,
        mcp_oauth: Optional[Union[MCPOAuthConfig, Dict]] = None,
        mcp_headers: Optional[Dict[str, str]] = None,
        mcp_transport: Optional[
            Literal["streamable_http", "sse", "stdio", "auto"]
        ] = None,
        mcp_timeout: Optional[int] = None,
        top_p: Optional[float] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        tool_call_summary: bool = False,
        tool_retry_attempts: int = 3,
        channel: Optional[CommsChannel] = None,
        reasoning_prompt_on: bool = True,
        dynamic_context_window: bool = True,
        show_tool_execution_output: bool = True,
        reasoning_effort: Optional[ReasoningEffort] = None,
        thinking_tokens: int = 1024,
        think_tool: bool = False,
        max_planning_attempts: int = MAX_PLANNING_ATTEMPTS,
        max_subtask_iterations: int = MAX_SUBTASK_ITERATIONS,
        max_subtask_loops: int = MAX_SUBTASK_LOOPS,
        dynamic_tools: bool = False,
        reasoning_enabled: bool = False,
        handoffs: Optional[Union[Sequence[Callable], Any]] = None,
        capabilities: Optional[List[str]] = None,
        mode: Literal["interactive", "fast", "standard"] = "standard",
        publish_to_marketplace: bool = False,
        use_cases: Optional[List[Dict[str, Any]]] = None,
        marketplace_prompt_id: Optional[str] = None,
        skills_dir: Optional[str] = None,
        selected_tools: Optional[Union[str, List[str]]] = "all",
        context_compression: Optional[bool] = None,
        auto_context_management: Union[
            bool, str, AutoContextManagement
        ] = False,
        persistent_memory: bool = False,
        messages: Optional[List[Dict[str, Any]]] = None,
        description: Optional[str] = None,
        *args,
        **kwargs,
    ):
        # super().__init__(*args, **kwargs)
        self.id = id or generate_id("agent")
        if skills_dir is not None:
            self.skills = SkillsManager(skills_dir=skills_dir)
        self._skills_prompt = ""
        self.selected_tools = selected_tools
        self.llm = llm
        self.max_loops = max_loops
        self.stopping_condition = stopping_condition
        self.loop_interval = loop_interval
        self.retry_attempts = retry_attempts
        self.stopping_token = stopping_token
        self.interactive = interactive
        self.dashboard = dashboard
        self.dynamic_temperature_enabled = dynamic_temperature_enabled
        self.dynamic_loops = dynamic_loops
        self.user_name = user_name
        self.context_length = context_length
        self.tools = tools
        self.system_prompt = system_prompt or ""
        self.agent_name = agent_name
        if description is not None and agent_description in (
            None,
            DEFAULT_AGENT_DESCRIPTION,
        ):
            agent_description = description
        self.agent_description = agent_description
        # Fallback: this once overwrote the caller's own path.
        self.saved_state_path = (
            saved_state_path or f"{generate_id('agent')}_state.json"
        )
        self.autosave = autosave
        self.long_term_memory = long_term_memory
        self.preset_stopping_token = preset_stopping_token
        self.streaming_on = streaming_on
        self.stream = stream
        self.streaming_callback = streaming_callback
        self.verbose = verbose
        self.stopping_func = stopping_func
        self.custom_exit_command = custom_exit_command
        self.tool_schema = tool_schema
        self.output_type = output_type
        # The autonomous loop's final answer is a summary, not the model's reply.
        if output_schema is not None and max_loops == "auto":
            raise ValueError(
                'output_schema is not supported with max_loops="auto"'
            )
        self.output_schema = output_schema
        self.list_base_models = list_base_models
        self.planning_prompt = planning_prompt
        self.rules = rules
        self.max_tokens = max_tokens
        self.temperature = temperature
        # The environment wins over the argument, with a default when unset
        self.workspace_dir = get_workspace_dir()
        # Built on first use, constructing an agent must not create a directory
        self._workspace = None
        self.tags = tags
        self.use_cases = use_cases
        self.name = agent_name
        self.description = agent_description
        self.auto_generate_prompt = auto_generate_prompt
        self.plan_enabled = plan_enabled
        self.model_name = model_name or DEFAULT_MODEL_NAME
        self.llm_args = llm_args
        self.prompt_caching = prompt_caching
        self.cache_config = cache_config
        self.load_state_path = load_state_path
        self.role = role
        self.print_on = print_on
        # Own list per agent: a literal [] default made every agent share one object.
        self.tools_list_dictionary = (
            tools_list_dictionary
            if tools_list_dictionary is not None
            else []
        )
        self.mcp_url = mcp_url
        self.mcp_urls = mcp_urls
        self.react_on = react_on
        self.safety_prompt_on = safety_prompt_on
        self.random_models_on = random_models_on
        self.mcp_config = mcp_config
        self.mcp_configs = mcp_configs
        self.mcp_api_key = mcp_api_key
        self.mcp_authorization_token = mcp_authorization_token
        self.mcp_oauth = mcp_oauth
        self.mcp_headers = mcp_headers
        self.mcp_transport = mcp_transport
        self.mcp_timeout = mcp_timeout
        self.top_p = top_p
        self.llm_base_url = llm_base_url
        self.llm_api_key = llm_api_key
        self.tool_call_summary = tool_call_summary
        self.tool_retry_attempts = tool_retry_attempts
        self.channel = channel
        self.reasoning_prompt_on = reasoning_prompt_on
        self.dynamic_context_window = dynamic_context_window
        self.show_tool_execution_output = show_tool_execution_output
        self.reasoning_effort = reasoning_effort
        self.thinking_tokens = thinking_tokens

        self.dynamic_tools = dynamic_tools
        self.tool_loader: Optional[DynamicToolLoader] = None
        self._usage = empty_usage()
        self._mcp_schemas_cache: Optional[List[dict]] = None

        self.think_tool = think_tool
        # A budget below 1 would silently make the phase it bounds do nothing.
        for name, value in (
            ("max_planning_attempts", max_planning_attempts),
            ("max_subtask_iterations", max_subtask_iterations),
            ("max_subtask_loops", max_subtask_loops),
        ):
            if value < 1:
                raise ValueError(
                    f"{name} must be at least 1, got {value}"
                )
        self.max_planning_attempts = max_planning_attempts
        self.max_subtask_iterations = max_subtask_iterations
        self.max_subtask_loops = max_subtask_loops
        self.reasoning_enabled = reasoning_enabled
        self.handoffs = handoffs
        self.capabilities = capabilities
        self.mode = mode
        self.publish_to_marketplace = publish_to_marketplace
        self.marketplace_prompt_id = marketplace_prompt_id

        mcp_settings = (
            self.mcp_url,
            self.mcp_urls,
            self.mcp_config,
            self.mcp_configs,
            self.mcp_oauth,
        )
        if any(setting is not None for setting in mcp_settings):
            # Invalid MCP settings raise here, not on first use.
            self.mcp_manager = self._build_mcp_manager()

        if self.random_models_on is True:
            self.model_name = set_random_models_for_agents()

        if self.context_length is None:
            self.context_length = self._default_context_length()

        if self.max_tokens is None:
            self.max_tokens = self._default_max_tokens()

        if self.max_loops == "auto":
            # Without this the prompt tells the model to call a think tool it lacks
            autonomous_prompt = get_autonomous_agent_prompt(
                include_think_tool=self.think_tool
            )
            self.system_prompt = (
                f"{self.system_prompt}\n\n{autonomous_prompt}"
                if self.system_prompt
                else autonomous_prompt
            )

        # When False the agent does not read or write MEMORY.md across sessions.
        self.persistent_memory = persistent_memory

        # Prior turns, seeded into short_memory and re-sent as context on every run.
        self.messages = messages

        self.context_compression = context_compression
        self.auto_context_management = auto_context_management

        # Initialize autonomous loop tracking structures
        self.autonomous_subtasks = []  # List of subtasks from plan
        self.subtask_status = {}  # Track status of each subtask
        self.plan_created = False  # Whether a plan has been created
        self.think_call_count = (
            0  # Track consecutive think calls to prevent loops
        )
        self.max_consecutive_thinks = (
            2  # Maximum consecutive think calls
        )

        # Async subagent support
        self._subagent_registry = None

        # Load prompt from marketplace if marketplace_prompt_id is provided
        if self.marketplace_prompt_id:
            self._load_prompt_from_marketplace()

        # Initialize transforms
        if transforms is None:
            self.transforms = None
        elif isinstance(transforms, TransformConfig):
            self.transforms = MessageTransforms(transforms)
        elif isinstance(transforms, dict):
            config = TransformConfig(**transforms)
            self.transforms = MessageTransforms(config)
        else:
            pass

        self.fallback_models = list(fallback_models or [])
        if not self.fallback_models and fallback_model_name:
            self.fallback_models = [
                self.model_name,
                fallback_model_name,
            ]
        elif self.fallback_models and model_name:
            self.fallback_models.insert(0, self.model_name)
        self.fallback_models = list(
            dict.fromkeys(self.fallback_models)
        )
        if self.fallback_models:
            self.model_name = self.fallback_models[0]

        # Reads config off this agent, so it must come after the config is set
        self.llm_manager = LLMManager(agent=self)
        self.tool_manager = ToolManager(agent=self)
        self._autonomous_loop: Optional[AutonomousAgentLoop] = None

        self.setup_config()

        self._auto_context_manager: Optional[
            AutoContextManagement
        ] = self._init_auto_context_management(
            self.auto_context_management
        )

        # Resolved after setup_config, which can switch max_loops to "auto"
        if self.context_compression is None:
            self.context_compression = (
                self.max_loops == "auto"
                and self._auto_context_manager is None
            )
        self._context_compressor = (
            ContextCompressor(threshold=0.9)
            if self.context_compression
            else None
        )

        if self.safety_prompt_on is True:
            self.system_prompt += f"\n\n{SAFETY_PROMPT}"

        # Conversation owns MEMORY.md under $WORKSPACE_DIR/agents/{agent_name}-{id}/.
        self.short_memory = self.short_memory_init()

        # Tools are validated now; an agent without any builds the executor on first use.
        if (
            self.tools is not None
            or exists(self.tool_schema)
            or exists(self.list_base_models)
        ):
            self.tool_manager.setup_tools()

        if self.interactive is True:
            self.reasoning_prompt_on = False

        if (
            self.reasoning_prompt_on is True
            and isinstance(self.max_loops, int)
            and self.max_loops >= 2
        ):
            self.system_prompt += generate_reasoning_prompt(
                self.max_loops
            )

        if self.react_on is True:
            self.system_prompt += REACT_SYS_PROMPT

        self.tool_manager.load_tools()

        if self.llm is None:
            self.llm = self.llm_handling()
        elif getattr(
            self.llm, "usage_hook", None
        ) is None and hasattr(self.llm, "usage_hook"):
            # A caller-supplied LiteLLM reports into this agent too.
            self.llm.usage_hook = self._add_usage

        if self.dashboard is True:
            self.print_dashboard()

        self.reliability_check()

        if self.mode == "fast":
            self.print_on = False
            self.verbose = False

        if self.publish_to_marketplace is True:
            self.handle_publish_to_marketplace()

        # Capture the full __init__ configuration if telemetry is enabled.
        capture_init(self)

    def handle_publish_to_marketplace(self):
        """
        Publish this agent's prompt and metadata to the Swarms Marketplace.

        Requires `use_cases` to be set and SWARMS_API_KEY to be present.
        """
        return self.marketplace.publish()

    @cached_property
    def skills(self) -> SkillsManager:
        """The agent's skills manager, built on first access."""
        return SkillsManager()

    @cached_property
    def marketplace(self) -> AgentMarketplaceHandler:
        """The agent's Swarms Marketplace handler, built on first access."""
        return AgentMarketplaceHandler(agent=self)

    @cached_property
    def tool_struct(self) -> BaseTool:
        """The agent's tool executor, built on first access."""
        return BaseTool(tools=self.tools, verbose=self.verbose)

    @cached_property
    def mcp_manager(self) -> MCPManager:
        """The agent's MCP manager, built on first access."""
        return self._build_mcp_manager()

    def _build_mcp_manager(self) -> MCPManager:
        """Build the MCP manager from the agent's MCP settings.

        Returns:
            MCPManager: A manager holding the configured connections.
        """
        return MCPManager(
            mcp_url=self.mcp_url,
            mcp_urls=self.mcp_urls,
            mcp_config=self.mcp_config,
            mcp_configs=self.mcp_configs,
            api_key=self.mcp_api_key,
            authorization_token=self.mcp_authorization_token,
            oauth=self.mcp_oauth,
            headers=self.mcp_headers,
            transport=self.mcp_transport,
            timeout=self.mcp_timeout,
            agent_name=self.agent_name,
            verbose=self.verbose,
            retry_attempts=self.tool_retry_attempts,
        )

    @property
    def skills_dir(self) -> Optional[str]:
        """Directory the agent loads Agent Skills from."""
        skills = self.__dict__.get("skills")
        return skills.skills_dir if skills is not None else None

    @skills_dir.setter
    def skills_dir(self, skills_dir: Optional[str]) -> None:
        self.skills.set_skills_dir(skills_dir)

    @property
    def skills_metadata(self) -> List[Dict[str, str]]:
        """Metadata for the skills loaded so far."""
        return self.skills.metadata

    @skills_metadata.setter
    def skills_metadata(self, metadata: List[Dict[str, str]]) -> None:
        self.skills.metadata = metadata

    def handle_skills(self, task: Optional[str] = None):
        """
        Select the Agent Skills for this run.

        The rendered section is sent with every LLM call by :meth:`call_llm`.
        ``system_prompt`` is left unchanged: the LLM copies it once at
        construction, so text appended to it here never reached the model,
        and each run appended another copy.

        Args:
            task: Optional task description. If provided, loads skills dynamically
                  based on similarity to the task. If not provided, loads all skills statically.
        """
        self._skills_prompt = self.skills.prompt_for_task(task)

    @property
    def workspace(self) -> "WorkspaceManager":
        """
        This agent's workspace manager, created on first access.

        Returns:
            WorkspaceManager: Rooted at ``{workspace}/agents/{name}-{uuid}``.
        """
        if self._workspace is None:
            self._workspace = WorkspaceManager.for_agent(
                self, verbose=self.verbose
            )
        return self._workspace

    @property
    def autonomous_loop(self) -> AutonomousAgentLoop:
        """
        This agent's max_loops="auto" loop, created on first access.

        Returns:
            AutonomousAgentLoop: The loop that runs this agent autonomously.
        """
        if self._autonomous_loop is None:
            self._autonomous_loop = AutonomousAgentLoop(agent=self)
        return self._autonomous_loop

    @property
    def auto_context_manager(
        self,
    ) -> Optional[AutoContextManagement]:
        """This agent's AutoContextManagement instance, or None when disabled.

        Returns:
            Optional[AutoContextManagement]: Active CLM context manager.
        """
        return self._auto_context_manager

    def _init_auto_context_management(
        self,
        setting: Union[bool, str, AutoContextManagement],
    ) -> Optional[AutoContextManagement]:
        """Resolve auto_context_management, bind it, and register its prompt and tools.

        Args:
            setting: False to disable, True for defaults, a steering prompt
                string, or a configured AutoContextManagement instance.

        Returns:
            Optional[AutoContextManagement]: Bound manager, or None.

        Raises:
            TypeError: If setting is not a bool, str, or AutoContextManagement.
        """
        if setting is False or setting is None:
            return None
        if setting is True:
            manager = AutoContextManagement()
        elif isinstance(setting, str):
            manager = AutoContextManagement(steering_prompt=setting)
        elif isinstance(setting, AutoContextManagement):
            manager = setting
        else:
            raise TypeError(
                "auto_context_management must be a bool, str, or "
                f"AutoContextManagement, got {type(setting).__name__}"
            )

        manager.bind_agent(self)

        acm_prompt = manager.build_system_prompt()
        self.system_prompt = (
            f"{self.system_prompt}\n\n{acm_prompt}"
            if self.system_prompt
            else acm_prompt
        )

        # Copy caller's list before appending so shared tool lists are not mutated.
        existing_tools = list(self.tools) if self.tools else []
        existing_names = {
            getattr(tool, "__name__", None) for tool in existing_tools
        }
        for tool in manager.get_tools():
            if getattr(tool, "__name__", None) not in existing_names:
                existing_tools.append(tool)
                existing_names.add(getattr(tool, "__name__", None))
        self.tools = existing_tools
        return manager

    def _get_agent_workspace_dir(self) -> str:
        """
        Get the agent-specific workspace directory path.

        Creates a unique subdirectory for each agent instance in the format:
        workspace_dir/agents/{name-of-agent}-{uuid}/

        Returns:
            str: The full path to the agent-specific workspace directory.
        """
        return self.workspace.dir

    def short_memory_init(self):
        # Keyed on agent_name, not self.id, which is a fresh uuid per run and would orphan MEMORY.md.
        memory_md_path = None
        if self.persistent_memory:
            try:
                base = get_workspace_dir() or os.path.join(
                    os.getcwd(), "agent_workspace"
                )
                memory_md_path = os.path.join(
                    base, "agents", self.agent_name, "MEMORY.md"
                )
            except Exception as e:
                logger.error(f"Failed to resolve MEMORY.md path: {e}")

        # Initialize the short term memory
        memory = Conversation(
            name=f"{self.agent_name}_id_{self.id}_conversation",
            system_prompt=self.system_prompt,
            user=self.user_name,
            rules=self.rules,
            token_count=False,
            message_id_on=True,
            time_enabled=True,
            dynamic_context_window=self.dynamic_context_window,
            tokenizer_model_name=self.model_name,
            context_length=self.context_length,
            memory_md_path=memory_md_path,
            messages=self.messages,
        )

        return memory

    def llm_handling(self, *args, **kwargs):
        """Initialize the LiteLLM instance with combined configuration from all sources.

        This method combines llm_args, tools_list_dictionary, MCP tools, and any additional
        arguments passed to this method into a single unified configuration.

        Args:
            *args: Positional arguments that can be used for additional configuration.
                  If a single dictionary is passed, it will be merged into the configuration.
                  Other types of args will be stored under 'additional_args' key.
            **kwargs: Keyword arguments that will be merged into the LiteLLM configuration.
                     These take precedence over existing configuration.

        Returns:
            LiteLLM: The initialized LiteLLM instance
        """
        self.llm = self.llm_manager.build(*args, **kwargs)
        return self.llm

    @property
    def mcp_enabled(self) -> bool:
        """
        Whether this agent has at least one MCP server configured.

        Backed by the agent's :class:`MCPManager`, which normalizes
        ``mcp_url``, ``mcp_urls``, ``mcp_config`` and ``mcp_configs`` into a
        single list of connections.
        """
        manager = self.__dict__.get("mcp_manager")
        return manager is not None and manager.enabled

    def _load_prompt_from_marketplace(self) -> None:
        """
        Load a prompt from the Swarms marketplace using the marketplace_prompt_id.

        Appends the marketplace prompt to this agent's system prompt and
        back-fills `agent_name` / `agent_description` when they are still at
        their defaults.

        Raises:
            ValueError: If the prompt cannot be found in the marketplace.
            Exception: If there's an error fetching the prompt from the API.

        Note:
            Requires the SWARMS_API_KEY environment variable to be set for
            authenticated API access.
        """
        self.marketplace.load_prompt()

    def setup_config(self):
        # The max_loops will be set dynamically if the dynamic_loop
        if self.dynamic_loops is True:
            logger.info("Dynamic loops enabled")
            self.max_loops = "auto"

        # The default is False, so an "is not None" check gave every agent the preset.
        if self.preset_stopping_token:
            self.stopping_token = "<DONE>"

    def check_model_supports_utilities(
        self, img: Optional[str] = None
    ) -> bool:
        """
        Check if the current model supports vision capabilities.

        Args:
            img (str, optional): Image input to check vision support for. Defaults to None.

        Returns:
            bool: True if model supports vision and image is provided, False otherwise.
        """
        return self.llm_manager.check_model_supports_utilities(
            img=img
        )

    def check_if_no_prompt_then_autogenerate(
        self, task: Optional[str] = None
    ) -> None:
        """Auto-generate a system prompt when auto_generate_prompt is enabled.

        Args:
            task: Fallback text used when agent details are missing.
        """
        if not self.auto_generate_prompt:
            return

        parts = (
            self.agent_name,
            self.agent_description,
            self.system_prompt,
        )
        prompt_source = " ".join(p for p in parts if p) or task or ""

        self.system_prompt = self.llm.run(
            task=f"{OPENAI_PROMPT_GENERATOR_SYS_PROMPT} \n\n Task: {prompt_source}"
        )
        self.short_memory.add(
            role="System", content=self.system_prompt
        )

    def _check_stopping_condition(self, response: str) -> bool:
        """Check if the stopping condition is met."""
        try:
            if self.stopping_condition:
                return self.stopping_condition(response)
            return False
        except Exception as error:
            logger.error(
                f"Error checking stopping condition: {error}"
            )

    def dynamic_temperature(self):
        """
        Randomly reset the LLM's temperature on a 0.0-1.0 scale between loops.
        Falls back to 0.5 when the LLM exposes no temperature attribute.
        """
        self.llm_manager.randomize_temperature()

    def print_dashboard(self):
        """
        Print a dashboard displaying the agent's current status and configuration.
        Uses square brackets instead of emojis for section headers and bullet points.
        """
        tools_activated = True if self.tools is not None else False
        mcp_activated = self.mcp_enabled
        formatter.print_panel(
            f"""
            
            [Agent {self.agent_name} Dashboard]
            ===========================================================
            
            [Agent {self.agent_name} Status]: ONLINE & OPERATIONAL
            -----------------------------------------------------------
            
            [Agent Identity]
            - [Name]: {self.agent_name}
            - [Description]: {self.agent_description}
            
            [Technical Specifications]
            - [Model]: {self.model_name}
            - [Internal Loops]: {self.max_loops}
            - [Max Tokens]: {self.max_tokens}
            - [Dynamic Temperature]: {self.dynamic_temperature_enabled}
            
            [System Modules]
            - [Tools Activated]: {tools_activated}
            - [MCP Activated]: {mcp_activated}
            
            ===========================================================
            [Ready for Tasks]
                              
            """,
            title=f"Agent {self.agent_name} Dashboard",
        )

    # Main function
    def _run(
        self,
        task: Optional[Union[str, Any]] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[Callable[[str], None]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ) -> Any:
        """
        Execute the agent's main loop for a given task.

        This is the core execution method that manages the agent's reasoning and action loop.
        It handles the complete lifecycle of task execution, from initialization to completion.

        **Execution Flow:**

        1. **Initialization:**
           - Auto-generates prompt if enabled
           - Validates model supports required utilities (vision, function calling)
           - Adds task to conversation memory
           - Handles RAG query if long_term_memory is configured (once or every loop)

        2. **Planning (if enabled):**
           - Creates strategic plan using plan() method
           - Breaks down task into manageable steps

        3. **Main Loop:**
           - Runs for max_loops iterations (or until stopping condition)
           - Each iteration:
             * Applies dynamic temperature if enabled
             * Applies message transforms if configured
             * Calls LLM with task prompt
             * Parses and validates LLM response
             * Executes tools if tool calls are present
             * Handles MCP tools if configured
             * Handles handoff tool calls if configured
             * Checks stopping conditions
             * Handles interactive mode if enabled
             * Autosaves state if configured

        4. **Output Formatting:**
           - Formats output based on output_type configuration
           - Returns formatted result (string, list, JSON, dict, YAML, XML, etc.)

        **Stopping Conditions:**
        The loop stops when:
        - Maximum loops reached (if max_loops is an integer)
        - Stopping condition function returns True
        - Stopping function returns True
        - Interactive mode exit command entered
        - The model call fails

        **Error Handling:**
        - A failed model call drops this run's turns and raises AgentLLMError
        - Autosaves state on errors if enabled
        - Logs detailed error information

        **Memory Management:**
        - Adds task to conversation memory
        - Adds LLM responses to memory
        - Adds tool execution results to memory
        - Handles RAG queries and adds results to memory

        Args:
            task (Optional[Union[str, Any]]): The task or prompt for the agent to process.
                Can be a string or any format that can be converted to string. This is
                the main input that drives the agent's execution.
            img (Optional[str]): Optional image path or data to be processed by the agent.
                Used for vision-enabled models. Can be a file path or image data string.
            streaming_callback (Optional[Callable[[str], None]]): Optional callback function
                to receive streaming tokens in real-time. Useful for dashboard integration
                or real-time UI updates. Defaults to None.
            *args: Additional positional arguments passed to LLM calls. Used for extensibility.
            **kwargs: Additional keyword arguments passed to LLM calls. Used for extensibility.

        Returns:
            Any: The agent's output, formatted according to output_type configuration:
                - "str" or "string": String representation
                - "list": List format
                - "json": JSON string
                - "dict": Dictionary
                - "yaml": YAML string
                - "final": Comprehensive final summary (for autonomous loop)
                - Other types: As configured

        Raises:
            AgentLLMError: If the model call fails. run() then tries the next fallback model.
            KeyboardInterrupt: If interrupted by user (handles gracefully with autosave).

        Note:
            - This method is called by run() which handles autonomous loop routing
            - Autosave is performed at start, each loop, and on errors if enabled
            - Tool execution is handled automatically when tool calls are detected
            - MCP tools are handled automatically if MCP is configured
            - Handoff tools are handled automatically if handoffs are configured
            - Interactive mode allows user input between loops

        Examples:
            >>> # Simple text task
            >>> response = agent._run("What is the capital of France?")
            >>> print(response)

            >>> # Multimodal task
            >>> response = agent._run(
            ...     "Describe this image",
            ...     img="path/to/image.jpg"
            ... )

            >>> # With streaming callback
            >>> def on_token(token):
            ...     print(f"Token: {token}")
            >>> response = agent._run(
            ...     "Tell me a story",
            ...     streaming_callback=on_token
            ... )
        """
        history_start = len(self.short_memory.conversation_history)
        try:
            if messages:
                self.short_memory.add_messages(messages)

            self.check_if_no_prompt_then_autogenerate(task)

            self.check_model_supports_utilities(img=img)

            self.short_memory.add(role=self.user_name, content=task)

            if self.plan_enabled is True:
                self.plan(task)

            # Set the loop count
            loop_count = 0

            # A caller's messages stand in for the earlier history.
            request_start = 0 if messages is None else history_start

            # Clear the short memory
            response = None

            # Autosave
            if self.autosave:
                self.save()
                self._autosave_config_step(loop_count=0)

            while (
                self.max_loops == "auto"
                or loop_count < self.max_loops
            ):
                loop_count += 1

                if (
                    self._context_compressor is not None
                    and self._context_compressor.maybe_compress(self)
                    is not None
                ):
                    # The history is now the compressed summary, so the request starts over.
                    request_start = 0
                    if self._auto_context_manager is not None:
                        self._auto_context_manager.sync_to_file(
                            self.short_memory, start=request_start
                        )

                # Autosave config at the start of each loop step
                if self.autosave:
                    self._autosave_config_step(loop_count=loop_count)

                # Dynamic temperature
                if self.dynamic_temperature_enabled is True:
                    self.dynamic_temperature()

                # Task prompt with optional transforms.
                task_prompt = None

                if self.transforms is not None:
                    task_prompt = handle_transforms(
                        transforms=self.transforms,
                        short_memory=self.short_memory,
                        model_name=self.model_name,
                    )

                # Outside the try: except must answer tool calls.
                turn_calls = []
                turn_results = {}
                acm = self._auto_context_manager
                if acm is not None:
                    acm.before_llm_call(
                        self.short_memory, start=request_start
                    )
                try:
                    show_loading = (
                        self.interactive
                        and not self.streaming_on
                        and not self.stream
                    )
                    loading_ctx = (
                        formatter.loading_status(
                            f"👾 Agent: {self.agent_name} is thinking..."
                        )
                        if show_loading
                        else nullcontext()
                    )

                    with loading_ctx:
                        llm_kwargs = dict(kwargs)
                        if self.transforms is None:
                            llm_kwargs["messages"] = (
                                self.short_memory.to_messages(
                                    self.agent_name,
                                    request_start,
                                    # Only this run's rows, so an earlier run's task never takes the images.
                                    task_turn=request_start
                                    == history_start
                                    and isinstance(self.llm, LiteLLM),
                                )
                            )

                        try:
                            response = self.call_llm(
                                task=task_prompt,
                                img=img,
                                imgs=imgs,
                                current_loop=loop_count,
                                streaming_callback=streaming_callback,
                                *args,
                                **llm_kwargs,
                            )
                        except AgentLLMError as llm_error:
                            if (
                                acm is not None
                                and acm.is_overflow_error(llm_error)
                                and acm.rollback_last_turn(
                                    self.short_memory,
                                    reason=str(llm_error),
                                )
                            ):
                                loop_count -= 1
                                continue
                            raise

                    response = self.tool_manager.parse_response(
                        response
                    )

                    # Every tool call in this turn needs a matching result before the next request.
                    turn_calls = self.short_memory.record_assistant(
                        response, self.agent_name
                    )

                    # Tool calls print in execute_tools and streams print as they arrive.
                    if self.print_on and not (
                        isinstance(response, list)
                        or self.streaming_on
                        or self.stream
                    ):
                        self.pretty_print(response, loop_count)

                    self.tool_manager.handle_tool_calls(
                        response,
                        loop_count,
                        turn_calls=turn_calls,
                        turn_results=turn_results,
                    )

                    if acm is not None:
                        acm.after_tool_calls(
                            self.short_memory,
                            turn_calls,
                            turn_results,
                            start=request_start,
                        )

                except AgentToolExecutionError as e:
                    # A tool failure is not a provider failure, re-running the model cannot fix it
                    self.short_memory.flush_tool_results(
                        turn_calls, turn_results
                    )

                    capture_error(
                        e,
                        self,
                        name="Agent.tool_error",
                        loop=loop_count,
                    )

                    self.short_memory.add(
                        role="Tool Executor",
                        content=(
                            f"Tool execution failed after "
                            f"{self.tool_retry_attempts} attempts: {e}"
                        ),
                    )
                    if acm is not None:
                        acm.sync_to_file(
                            self.short_memory, start=request_start
                        )

                if self.autosave:
                    self._autosave_config_step(loop_count=loop_count)

                # Check stopping conditions
                if (
                    self.stopping_condition is not None
                    and self._check_stopping_condition(response)
                ):
                    logger.info(
                        f"Agent '{self.agent_name}' stopping condition met. "
                        f"Loop: {loop_count}, Response length: {len(str(response)) if response else 0}"
                    )
                    break
                elif (
                    self.stopping_func is not None
                    and self.stopping_func(response)
                ):
                    logger.info(
                        f"Agent '{self.agent_name}' stopping function condition met. "
                        f"Loop: {loop_count}, Response length: {len(str(response)) if response else 0}"
                    )
                    break

                if self.interactive:

                    # logger.info("Interactive mode enabled.")
                    formatter.console.print()
                    try:
                        user_input = formatter.console.input(
                            "[bold cyan]You[/bold cyan] [bold green]❯[/bold green] "
                        )
                    except (KeyboardInterrupt, EOFError):
                        # Ctrl+C / Ctrl+D during input exits without a traceback
                        formatter.console.print()
                        self.pretty_print(
                            "Session ended by user. Goodbye.",
                            loop_count=loop_count,
                        )
                        break

                    # User-defined exit command
                    if (
                        user_input.lower()
                        == self.custom_exit_command.lower()
                    ):
                        self.pretty_print(
                            "Exiting as per user request.",
                            loop_count=loop_count,
                        )
                        break

                    self.short_memory.add(
                        role=self.user_name, content=user_input
                    )

                if self.loop_interval:
                    logger.info(
                        f"Sleeping for {self.loop_interval} seconds"
                    )
                    time.sleep(self.loop_interval)

            if self.autosave is True:
                self.save()
                self._autosave_config_step(loop_count=loop_count)

            # Output formatting based on output_type
            return history_output_formatter(
                self.short_memory, type=self.output_type
            )

        except Exception as error:
            # Drop this run's turns so a fallback model starts from clean history.
            while (
                len(self.short_memory.conversation_history)
                > history_start
            ):
                self.short_memory.delete(-1)
            self._handle_run_error(error)

        except KeyboardInterrupt as error:
            # Save config on interrupt
            if self.autosave:
                try:
                    self._autosave_config_step(loop_count=None)
                except Exception:
                    pass  # Don't let autosave errors mask the interrupt
            self._handle_run_error(error)

    def _autosave_config_step(
        self, loop_count: Optional[int] = None
    ) -> None:
        """
        Write a config snapshot to the agent workspace, once per step.

        Args:
            loop_count (Optional[int]): Current loop, recorded in the
                saved metadata and used only for logging. Defaults to None.

        Note:
            Writes ``config.json`` under
            workspace_dir/agents/{name-of-agent}-{uuid}/. Never raises -
            autosave must not interrupt a run.
        """
        if not self.autosave:
            return

        path = self.workspace.save_config(
            additional_metadata={"loop_count": loop_count}
        )

        if path and self.verbose and loop_count is not None:
            logger.debug(
                f"Autosaved config at loop {loop_count} to {path}"
            )

    def _handle_run_error(self, error: any):
        if self.autosave is True:
            # Save full state
            self.save()
            # Also save config step on error
            self._autosave_config_step(loop_count=None)

        # Lazy args: an f-string with exc_info makes loguru str.format provider JSON and raise KeyError.
        logger.opt(exception=True).error(
            "{} error: {}", self.agent_name, error
        )
        raise error

    def _run_autonomous_loop(
        self,
        task: str,
        img: Optional[str] = None,
        streaming_callback: Optional[Callable[[str], None]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ):
        """
        Run the plan-execute-summarize loop used when ``max_loops="auto"``.

        Delegates to :class:`~swarms.agents.autonomous_loop.AutonomousAgentLoop`,
        which owns the loop's planning, execution, and tool-dispatch logic.

        Args:
            task (str): The task for the agent to work through autonomously.
            img (Optional[str]): Optional image input for multimodal models.
            streaming_callback (Optional[Callable[[str], None]]): Callback
                receiving streaming tokens in real time.
            messages (Optional[List[Dict[str, Any]]]): Prior turns in chat
                format that the loop's transcript starts from.
            *args: Passed through to the loop.
            **kwargs: Passed through to the loop.

        Returns:
            The agent's final answer once it determines the task is complete.
        """
        return self.autonomous_loop._run_autonomous_loop(
            task=task,
            img=img,
            streaming_callback=streaming_callback,
            messages=messages,
            *args,
            **kwargs,
        )

    def _generate_final_summary(
        self,
        streaming_callback: Optional[Callable[[str], None]] = None,
        messages: Optional[List[dict]] = None,
    ) -> Any:
        """
        Generate a comprehensive final summary of the autonomous task execution.

        Args:
            streaming_callback: Optional callback receiving streaming tokens.
            messages: The autonomous loop's structured transcript. When given,
                the summary is requested against the real conversation - with
                its tool calls and tool results intact - rather than against a
                flattened string rendering of it.

        Returns:
            Any: The conversation shaped by output_type.

        Raises:
            AgentLLMError: If the summary call fails, so run() can try the next fallback model.
        """
        summary_prompt = get_summary_prompt()
        self.short_memory.add(
            role=self.user_name, content=summary_prompt
        )

        try:
            if messages is not None:
                call_kwargs = {
                    "task": None,
                    "messages": messages
                    + [{"role": "user", "content": summary_prompt}],
                }
            else:
                call_kwargs = {
                    "task": self.short_memory.return_history_as_string()
                }

            response = self.call_llm(
                current_loop=0,
                streaming_callback=streaming_callback,
                **call_kwargs,
            )

            response = self.tool_manager.parse_llm_output(response)

            # Add LLM response to memory
            self.short_memory.add(
                role=self.agent_name, content=str(response)
            )

            if (
                self.tool_manager.handle_complete_task(response)
                is not None
            ):
                return history_output_formatter(
                    self.short_memory, type=self.output_type
                )

            # If complete_task wasn't called, generate summary manually
            comprehensive_summary = f"""Task Execution Summary

Original Task: {self.short_memory.conversation_history[0].get('content', 'N/A') if self.short_memory.conversation_history else 'N/A'}

Subtask Breakdown:
"""
            for subtask in self.autonomous_subtasks:
                comprehensive_summary += (
                    f"\n{subtask['step_id']}: {subtask['status']}\n"
                )
                comprehensive_summary += (
                    f"  Description: {subtask['description']}\n"
                )
                if "summary" in subtask:
                    comprehensive_summary += (
                        f"  Summary: {subtask['summary']}\n"
                    )

            comprehensive_summary += f"\nFinal Response:\n{response}"

            self.short_memory.add(
                role=self.agent_name, content=comprehensive_summary
            )

            if self.print_on:
                formatter.print_panel(
                    comprehensive_summary,
                    title="Task Execution Summary",
                )

            return history_output_formatter(
                self.short_memory, type=self.output_type
            )

        except AgentLLMError:
            raise

        except Exception as e:
            if self.verbose:
                logger.error(f"Error generating final summary: {e}")
            # Return basic summary
            return history_output_formatter(
                self.short_memory, type=self.output_type
            )

    @trace_run(
        "Agent.run",
        input_params=("task", "img", "imgs"),
        usage=lambda agent: agent.usage,
    )
    async def arun(
        self,
        task: Optional[Union[str, Any]] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[Callable[[str], Any]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ) -> Any:
        """
        Run the agent on the event loop, with everything run does.

        Model calls, streaming and MCP tools are awaited. Callable tools and
        handoffs are blocking, so they run on worker threads, as does the
        autonomous loop used when max_loops is "auto".

        Args:
            task (Optional[str|Any]): Task for the agent to process.
            img (Optional[str]): Path, URL, data URI or base64 string of one image.
            imgs (Optional[List[str]]): Several images.
            streaming_callback (Optional[Callable[[str], Any]]): A sync or async
                function that receives each token as the provider sends it.
                Defaults to the agent's own streaming_callback.
            messages (Optional[List[Dict[str, Any]]]): Prior turns in chat format
                that this task continues from.
            *args: Passed through to the model call.
            **kwargs: Passed through to the model call.

        Returns:
            Any: The agent's output, shaped by output_type.

        Raises:
            ValueError: If no task is given outside interactive mode.
            AgentLLMError: If the model call fails on every fallback model.
        """
        if self._task_missing(task):
            task = await asyncio.to_thread(self._prompt_for_task)
            if task is None:
                return None

        # Channels read and write files or sockets, so they stay off the loop.
        if self.channel is not None:
            task, streaming_callback, messages = (
                await asyncio.to_thread(
                    self._prepare_run,
                    task,
                    streaming_callback,
                    messages,
                )
            )
        else:
            task, streaming_callback, messages = self._prepare_run(
                task, streaming_callback, messages
            )

        if self.max_loops == "auto":
            streaming_callback = _threadsafe_callback(
                streaming_callback
            )
            self._run_streaming_callback = streaming_callback

        models = self.fallback_models or [self.model_name]
        try:
            for i, model in enumerate(models):
                if model != self.model_name:
                    self.model_name = model
                    self.llm_handling()
                try:
                    output = await self._adispatch(
                        task,
                        img,
                        imgs,
                        streaming_callback,
                        messages,
                        *args,
                        **kwargs,
                    )
                    if self.channel is not None:
                        await asyncio.to_thread(
                            self.channel.post,
                            self.agent_name,
                            agent_answer(self, output),
                        )
                    return output
                except AgentLLMError as error:
                    if i + 1 == len(models):
                        raise
                    logger.warning(
                        f"Agent '{self.agent_name}': '{model}' failed, "
                        f"trying '{models[i + 1]}': {error}"
                    )
        finally:
            self._run_streaming_callback = None

    async def _adispatch(
        self,
        task,
        img,
        imgs,
        streaming_callback,
        messages,
        *args,
        **kwargs,
    ):
        """Await the task on the current model: the autonomous loop or a single pass.

        Args:
            task: The task to run.
            img: A single image input.
            imgs: Several image inputs.
            streaming_callback: Receives streamed tokens.
            messages: Prior turns the task continues from.

        Returns:
            Any: The run's output.
        """
        if self.max_loops == "auto":
            if messages:
                self.short_memory.add_messages(messages)
            # The autonomous loop is blocking code, so it runs on a worker thread.
            return await asyncio.to_thread(
                self._run_autonomous_loop,
                task,
                img,
                streaming_callback,
                messages,
                *args,
                **kwargs,
            )
        output = await self._arun(
            task=task,
            img=img,
            imgs=imgs,
            streaming_callback=streaming_callback,
            messages=messages,
            *args,
            **kwargs,
        )
        return self._validated_output(output)

    async def _arun(
        self,
        task: Optional[Union[str, Any]] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[Callable[[str], Any]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ) -> Any:
        """
        Await the agent's main loop for a task, step for step what _run does.

        Args:
            task (Optional[Union[str, Any]]): The task for the agent to process.
            img (Optional[str]): One image for vision models.
            imgs (Optional[List[str]]): Several images.
            streaming_callback (Optional[Callable[[str], Any]]): A sync or async
                function receiving streamed tokens.
            messages (Optional[List[Dict[str, Any]]]): Prior turns in chat format.
            *args: Passed through to the model call.
            **kwargs: Passed through to the model call.

        Returns:
            Any: The conversation shaped by output_type.

        Raises:
            AgentLLMError: If the model call fails. arun then tries the next fallback model.
        """
        history_start = len(self.short_memory.conversation_history)
        try:
            if messages:
                self.short_memory.add_messages(messages)

            if self.auto_generate_prompt is True:
                await asyncio.to_thread(
                    self.check_if_no_prompt_then_autogenerate, task
                )

            self.check_model_supports_utilities(img=img)

            self.short_memory.add(role=self.user_name, content=task)

            if self.plan_enabled is True:
                await self.aplan(task)

            loop_count = 0
            # A caller's messages stand in for the earlier history.
            request_start = 0 if messages is None else history_start
            response = None

            if self.autosave:
                self.save()
                self._autosave_config_step(loop_count=0)

            while (
                self.max_loops == "auto"
                or loop_count < self.max_loops
            ):
                loop_count += 1

                compressor = self._context_compressor
                if (
                    compressor is not None
                    and compressor.should_compress(self)
                    and await asyncio.to_thread(
                        compressor.maybe_compress, self
                    )
                    is not None
                ):
                    # The history is now the compressed summary, so the request starts over.
                    request_start = 0
                    if self._auto_context_manager is not None:
                        self._auto_context_manager.sync_to_file(
                            self.short_memory, start=request_start
                        )

                if self.autosave:
                    self._autosave_config_step(loop_count=loop_count)

                if self.dynamic_temperature_enabled is True:
                    self.dynamic_temperature()

                task_prompt = None
                if self.transforms is not None:
                    task_prompt = handle_transforms(
                        transforms=self.transforms,
                        short_memory=self.short_memory,
                        model_name=self.model_name,
                    )

                # Outside the try: except must answer tool calls.
                turn_calls = []
                turn_results = {}
                acm = self._auto_context_manager
                if acm is not None:
                    acm.before_llm_call(
                        self.short_memory, start=request_start
                    )
                try:
                    show_loading = (
                        self.interactive
                        and not self.streaming_on
                        and not self.stream
                    )
                    loading_ctx = (
                        formatter.loading_status(
                            f"👾 Agent: {self.agent_name} is thinking..."
                        )
                        if show_loading
                        else nullcontext()
                    )

                    with loading_ctx:
                        llm_kwargs = dict(kwargs)
                        if self.transforms is None:
                            llm_kwargs["messages"] = (
                                self.short_memory.to_messages(
                                    self.agent_name,
                                    request_start,
                                    # Only this run's rows, so an earlier run's task never takes the images.
                                    task_turn=request_start
                                    == history_start
                                    and isinstance(self.llm, LiteLLM),
                                )
                            )

                        try:
                            response = await self.acall_llm(
                                task=task_prompt,
                                img=img,
                                imgs=imgs,
                                current_loop=loop_count,
                                streaming_callback=streaming_callback,
                                *args,
                                **llm_kwargs,
                            )
                        except AgentLLMError as llm_error:
                            if (
                                acm is not None
                                and acm.is_overflow_error(llm_error)
                                and acm.rollback_last_turn(
                                    self.short_memory,
                                    reason=str(llm_error),
                                )
                            ):
                                loop_count -= 1
                                continue
                            raise

                    response = self.tool_manager.parse_response(
                        response
                    )

                    # Every tool call in this turn needs a matching result before the next request.
                    turn_calls = self.short_memory.record_assistant(
                        response, self.agent_name
                    )

                    # Tool calls print in execute_tools and streams print as they arrive.
                    if self.print_on and not (
                        isinstance(response, list)
                        or self.streaming_on
                        or self.stream
                    ):
                        self.pretty_print(response, loop_count)

                    await self.tool_manager.ahandle_tool_calls(
                        response,
                        loop_count,
                        turn_calls=turn_calls,
                        turn_results=turn_results,
                    )

                    if acm is not None:
                        acm.after_tool_calls(
                            self.short_memory,
                            turn_calls,
                            turn_results,
                            start=request_start,
                        )

                except AgentToolExecutionError as e:
                    # A tool failure is not a provider failure, re-running the model cannot fix it
                    self.short_memory.flush_tool_results(
                        turn_calls, turn_results
                    )

                    capture_error(
                        e,
                        self,
                        name="Agent.tool_error",
                        loop=loop_count,
                    )

                    self.short_memory.add(
                        role="Tool Executor",
                        content=(
                            f"Tool execution failed after "
                            f"{self.tool_retry_attempts} attempts: {e}"
                        ),
                    )
                    if acm is not None:
                        acm.sync_to_file(
                            self.short_memory, start=request_start
                        )

                if self.autosave:
                    self._autosave_config_step(loop_count=loop_count)

                if (
                    self.stopping_condition is not None
                    and self._check_stopping_condition(response)
                ):
                    logger.info(
                        f"Agent '{self.agent_name}' stopping condition met. "
                        f"Loop: {loop_count}, Response length: {len(str(response)) if response else 0}"
                    )
                    break
                elif (
                    self.stopping_func is not None
                    and self.stopping_func(response)
                ):
                    logger.info(
                        f"Agent '{self.agent_name}' stopping function condition met. "
                        f"Loop: {loop_count}, Response length: {len(str(response)) if response else 0}"
                    )
                    break

                if self.interactive:
                    formatter.console.print()
                    try:
                        user_input = await asyncio.to_thread(
                            formatter.console.input,
                            "[bold cyan]You[/bold cyan] [bold green]❯[/bold green] ",
                        )
                    except (KeyboardInterrupt, EOFError):
                        formatter.console.print()
                        self.pretty_print(
                            "Session ended by user. Goodbye.",
                            loop_count=loop_count,
                        )
                        break

                    if (
                        user_input.lower()
                        == self.custom_exit_command.lower()
                    ):
                        self.pretty_print(
                            "Exiting as per user request.",
                            loop_count=loop_count,
                        )
                        break

                    self.short_memory.add(
                        role=self.user_name, content=user_input
                    )

                if self.loop_interval:
                    logger.info(
                        f"Sleeping for {self.loop_interval} seconds"
                    )
                    await asyncio.sleep(self.loop_interval)

            if self.autosave is True:
                self.save()
                self._autosave_config_step(loop_count=loop_count)

            return history_output_formatter(
                self.short_memory, type=self.output_type
            )

        except Exception as error:
            # Drop this run's turns so a fallback model starts from clean history.
            while (
                len(self.short_memory.conversation_history)
                > history_start
            ):
                self.short_memory.delete(-1)
            self._handle_run_error(error)

    def __call__(
        self,
        task: Optional[str] = None,
        img: Optional[str] = None,
        *args,
        **kwargs,
    ) -> Any:
        """Call the agent

        Args:
            task (Optional[str]): The task to be performed. Defaults to None.
            img (Optional[str]): The image to be processed. Defaults to None.
        """
        return self.run(
            task=task,
            img=img,
            *args,
            **kwargs,
        )

    def receive_message(
        self, agent_name: str, task: str, *args, **kwargs
    ):
        improved_prompt = (
            f"You have received a message from agent '{agent_name}':\n\n"
            f'"{task}"\n\n'
            "Please process this message and respond appropriately."
        )
        return self.run(task=improved_prompt, *args, **kwargs)

    def add_memory(self, message: str):
        """Add a memory to the agent

        Args:
            message (str): _description_

        Returns:
            _type_: _description_
        """
        logger.info(f"Adding memory: {message}")

        return self.short_memory.add(
            role=self.agent_name, content=message
        )

    def plan(self, task: str, *args, **kwargs) -> None:
        """
        Create a strategic plan for executing the given task.

        This method generates a step-by-step plan by combining the conversation
        history, planning prompt, and current task. The plan is then added to
        the agent's short-term memory for reference during execution.

        Args:
            task (str): The task to create a plan for
            *args: Additional positional arguments passed to the LLM
            **kwargs: Additional keyword arguments passed to the LLM

        Returns:
            None: The plan is stored in memory rather than returned

        Raises:
            Exception: If planning fails, the original exception is re-raised
        """
        try:
            # Get the current conversation history
            history = self.short_memory.get_str()

            plan_prompt = f"Create a comprehensive step-by-step plan to complete the following task: \n\n {task}"

            # Construct the planning prompt by combining history, planning prompt, and task
            if exists(self.planning_prompt):
                planning_prompt = f"{history}\n\n{self.planning_prompt}\n\nTask: {task}"
            else:
                planning_prompt = (
                    f"{history}\n\n{plan_prompt}\n\nTask: {task}"
                )

            # Generate the plan using the LLM
            plan = self.llm.run(task=planning_prompt, *args, **kwargs)

            # Store the generated plan in short-term memory
            self.short_memory.add(role=self.agent_name, content=plan)

            return None

        except Exception as error:
            logger.error(
                f"Failed to create plan for task '{task}': {error}"
            )
            raise error

    async def aplan(self, task: str, *args, **kwargs) -> None:
        """
        Await a step-by-step plan for the task and add it to short-term memory.

        Args:
            task (str): The task to create a plan for.
            *args: Passed through to the model call.
            **kwargs: Passed through to the model call.

        Raises:
            Exception: If planning fails, the original exception is re-raised.
        """
        try:
            history = self.short_memory.get_str()
            prompt = (
                self.planning_prompt
                if exists(self.planning_prompt)
                else f"Create a comprehensive step-by-step plan to complete the following task: \n\n {task}"
            )
            planning_prompt = f"{history}\n\n{prompt}\n\nTask: {task}"

            if hasattr(self.llm, "arun"):
                plan = await self.llm.arun(
                    planning_prompt, *args, **kwargs
                )
            else:
                plan = await asyncio.to_thread(
                    self.llm.run, planning_prompt, *args, **kwargs
                )
            self.short_memory.add(role=self.agent_name, content=plan)
        except Exception as error:
            logger.error(
                f"Failed to create plan for task '{task}': {error}"
            )
            raise error

    def run_concurrent_tasks(self, tasks: List[str], *args, **kwargs):
        """
        Run multiple tasks concurrently.

        Args:
            tasks (List[str]): A list of tasks to run.

        Returns:
            List[Any]: One result per task, in the order the tasks were given.

        Raises:
            Exception: Whatever the underlying runs raise. Failures are logged
                and re-raised rather than swallowed, so a caller never receives
                None in place of results.
        """
        try:
            logger.info(f"Running concurrent tasks: {tasks}")
            # Call-scoped pool, as in heavy_swarm: no idle threads per agent.
            with ContextThreadPoolExecutor(
                max_workers=max(1, len(tasks))
            ) as executor:
                futures = [
                    executor.submit(
                        self.run, *args, task=task, **kwargs
                    )
                    for task in tasks
                ]
                results = [future.result() for future in futures]
            logger.info(f"Completed tasks: {results}")
            return results
        except Exception as error:
            logger.error(f"Error running concurrent tasks: {error}")
            raise

    def _default_context_length(self) -> int:
        """
        Returns the maximum input token window for the agent's underlying model.

        Attempts to determine the input (context) window based on the current model name by checking
        for the "max_input_tokens" property. If the value can't be determined (e.g., unknown model or
        missing field), defaults to 16000.

        Returns:
            int: The maximum number of input tokens for the model. Returns 16000 if undetermined.

        Notes:
            - Do NOT use ``get_max_tokens`` for context (input window). That reports max *output* tokens,
              which may not correspond to available context for input (e.g., 32768 for gpt-4.1 output, but
              over a million for certain input windows).
        """
        return (
            _model_info(self.model_name).get("max_input_tokens")
            or 16000
        )

    def _default_max_tokens(self) -> int:
        """
        Returns the maximum output token count for the agent's underlying model.

        Determines the model's output window (number of output tokens) by checking for
        the "max_output_tokens" property in the model info. Returns 16000 as default if the
        property does not exist or can't be determined.

        Returns:
            int: The maximum number of output tokens for the model. Returns 16000 if undetermined.
        """
        return (
            _model_info(self.model_name).get("max_output_tokens")
            or 16000
        )

    def reliability_check(self):

        if self.agent_name is None:
            logger.warning(
                "The agent name is not set. Please set an agent name to improve reliability."
            )

        if self.max_loops != "auto" and (
            not isinstance(self.max_loops, int) or self.max_loops <= 0
        ):
            raise AgentInitializationError(
                "max_loops must be a positive integer or 'auto', "
                f"got {self.max_loops!r}."
            )

        for name in ("max_tokens", "context_length"):
            value = getattr(self, name)
            if value <= 0:
                raise AgentInitializationError(
                    f"{name} must be a positive integer, or None to "
                    f"look it up from the model, got {value!r}."
                )

        if (
            os.getenv("SWARMS_STRICT_MODEL_CHECK", "").lower()
            != "true"
        ):
            return

        # Truthiness, not "is not None": tools is normalised to [], so the None check never matched.
        if self.tools_list_dictionary:
            if not llm_backend.supports_function_calling(
                self.model_name
            ):
                logger.warning(
                    f"The model '{self.model_name}' does not support function calling. Please use a model that supports function calling."
                )

        try:
            if self.max_tokens > llm_backend.get_max_tokens(
                self.model_name
            ):
                logger.warning(
                    f"Max tokens is set to {self.max_tokens}, but the model '{self.model_name}' may or may not support {llm_backend.get_max_tokens(self.model_name)} tokens. Please set max tokens to {llm_backend.get_max_tokens(self.model_name)} or less."
                )

        except Exception:
            pass

        model_list = llm_backend.model_list
        # Empty when RouteHub cannot reach OpenRouter, which says nothing about the model.
        if model_list and self.model_name not in model_list:
            logger.warning(
                f"The model '{self.model_name}' may not be supported. Please use a supported model, or override the model name with the 'llm' parameter, which should be a class with a 'run(task: str)' method or a '__call__' method."
            )

    def save(self, file_path: str = None) -> None:
        """
        Save the agent state to a file using SafeStateManager with atomic writing
        and backup functionality. Automatically handles complex objects and class instances.
        Files are saved in the agent-specific workspace directory: workspace_dir/agent-{agent_name}-{uuid}/

        Args:
            file_path (str, optional): Custom path to save the state. If relative, will be saved in
                                    the agent-specific workspace directory. If None, uses configured paths.

        Raises:
            OSError: If there are filesystem-related errors
            Exception: For other unexpected errors
        """
        try:
            # Get agent-specific workspace directory
            agent_workspace = self._get_agent_workspace_dir()

            # Determine the save path
            resolved_path = (
                file_path
                or self.saved_state_path
                or f"{self.agent_name}_state.json"
            )

            # Ensure path has .json extension
            if not resolved_path.endswith(".json"):
                resolved_path += ".json"

            # If file_path is absolute, use it as-is; otherwise, use agent workspace
            if file_path and os.path.isabs(file_path):
                full_path = file_path
            else:
                # Create full path in agent-specific workspace directory
                full_path = os.path.join(
                    agent_workspace, resolved_path
                )

            backup_path = full_path + ".backup"
            temp_path = f"{full_path}.{uuid.uuid4().hex}.temp"

            # Ensure directory exists
            os.makedirs(os.path.dirname(full_path), exist_ok=True)

            # A Conversation is not a safe type, so save its messages as a list.
            state = SafeLoaderUtils.create_state_dict(self)
            state["short_memory"] = (
                self.short_memory.conversation_history
            )

            with open(temp_path, "w") as f:
                json.dump(state, f, indent=4, default=str)

            # If current file exists, create backup
            if os.path.exists(full_path):
                try:
                    os.replace(full_path, backup_path)
                except Exception as e:
                    logger.warning(f"Could not create backup: {e}")

            # Move temporary file to final location
            os.replace(temp_path, full_path)

            # Clean up old backup if everything succeeded
            if os.path.exists(backup_path):
                try:
                    os.remove(backup_path)
                except Exception as e:
                    logger.warning(
                        f"Could not remove backup file: {e}"
                    )

            # Log saved state information if verbose
            if self.verbose:
                self._log_state_info(full_path, saved=True)

            logger.info(
                f"Successfully saved agent state to: {full_path}"
            )

            # Handle additional component saves
            self._save_additional_components(full_path)

        except OSError as e:
            logger.error(
                f"Filesystem error while saving agent state: {e}"
            )
            raise
        except Exception as e:
            logger.error(f"Unexpected error saving agent state: {e}")
            raise

    def _save_additional_components(self, base_path: str) -> None:
        """Save additional agent components like memory."""
        try:
            # Save long term memory if it exists
            if (
                hasattr(self, "long_term_memory")
                and self.long_term_memory is not None
            ):
                memory_path = (
                    f"{os.path.splitext(base_path)[0]}_memory.json"
                )
                try:
                    self.long_term_memory.save(memory_path)
                    logger.info(
                        f"Saved long-term memory to: {memory_path}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not save long-term memory: {e}"
                    )

            # Save memory manager if it exists
            if (
                hasattr(self, "memory_manager")
                and self.memory_manager is not None
            ):
                manager_path = f"{os.path.splitext(base_path)[0]}_memory_manager.json"
                try:
                    self.memory_manager.save_memory_snapshot(
                        manager_path
                    )
                    logger.info(
                        f"Saved memory manager state to: {manager_path}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not save memory manager: {e}"
                    )

        except Exception as e:
            logger.warning(f"Error saving additional components: {e}")

    def load(self, file_path: str = None) -> None:
        """
        Load agent state from a file using SafeStateManager.
        Automatically preserves class instances and complex objects.

        Args:
            file_path (str, optional): Path to load state from.
                                    If None, uses default path from agent config.

        Raises:
            FileNotFoundError: If state file doesn't exist
            Exception: If there's an error during loading
        """
        try:
            # Resolve load path conditionally with a check for self.load_state_path
            resolved_path = (
                file_path
                or self.load_state_path
                or (
                    f"{self.saved_state_path}.json"
                    if self.saved_state_path
                    else (
                        f"{self.agent_name}.json"
                        if self.agent_name
                        else (
                            f"{self.workspace_dir}/{self.agent_name}_state.json"
                            if self.workspace_dir and self.agent_name
                            else None
                        )
                    )
                )
            )

            # Load state using SafeStateManager
            state = SafeStateManager.load_state(self, resolved_path)

            # Reinitialize any necessary runtime components
            self._reinitialize_after_load()

            # Files saved before the history was written have none to restore.
            history = state.get("short_memory")
            if history is not None:
                self.short_memory.clear()
                self.short_memory.batch_add(history)

            if self.verbose:
                self._log_state_info(resolved_path, saved=False)

        except FileNotFoundError:
            logger.error(f"State file not found: {resolved_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading agent state: {e}")
            raise

    def _reinitialize_after_load(self) -> None:
        """
        Reinitialize necessary components after loading state.
        Called automatically after load() to ensure all components are properly set up.
        """
        try:
            # Reinitialize conversation if needed
            if (
                not hasattr(self, "short_memory")
                or self.short_memory is None
            ):
                self.short_memory = Conversation(
                    system_prompt=self.system_prompt,
                    time_enabled=False,
                    user=self.user_name,
                    rules=self.rules,
                )

            # Nothing to restore: concurrent work builds its own call-scoped pool.

        except Exception as e:
            logger.error(f"Error reinitializing components: {e}")
            raise

    def _log_state_info(self, file_path: str, *, saved: bool) -> None:
        """Log information about saved or loaded state for debugging."""
        try:
            state_dict = SafeLoaderUtils.create_state_dict(self)
            preserved = SafeLoaderUtils.preserve_instances(self)

            verb = "Saved" if saved else "Loaded"
            logger.info(
                f"{verb} agent state {'to' if saved else 'from'}: {file_path}"
            )
            logger.debug(
                f"{verb} {len(state_dict)} configuration values"
            )
            logger.debug(
                f"Preserved {len(preserved)} class instances"
            )

            if self.verbose:
                logger.debug(
                    "Preserved instances:"
                    if saved
                    else "Current class instances:"
                )
                for name, instance in preserved.items():
                    logger.debug(
                        f"  - {name}: {type(instance).__name__}"
                    )
        except Exception as e:
            logger.error(f"Error logging state info: {e}")

    def get_saveable_state(self) -> Dict[str, Any]:
        """
        Get a dictionary of all saveable state values.
        Useful for debugging or manual state inspection.

        Returns:
            Dict[str, Any]: Dictionary of saveable values
        """
        return SafeLoaderUtils.create_state_dict(self)

    def get_preserved_instances(self) -> Dict[str, Any]:
        """
        Get a dictionary of all preserved class instances.
        Useful for debugging or manual state inspection.

        Returns:
            Dict[str, Any]: Dictionary of preserved instances
        """
        return SafeLoaderUtils.preserve_instances(self)

    def save_to_yaml(self, file_path: str) -> None:
        """
        Save the agent to a YAML file

        Args:
            file_path (str): The path to the YAML file
        """
        import yaml

        try:
            logger.info(f"Saving agent to YAML file: {file_path}")
            with open(file_path, "w") as f:
                yaml.dump(self.to_dict(), f)
        except Exception as error:
            logger.error(f"Error saving agent to YAML: {error}")
            raise error

    def get_llm_parameters(self):
        return self.llm_manager.get_parameters()

    def update_system_prompt(self, system_prompt: str):
        """Upddate the system message"""
        self.system_prompt = system_prompt

    def update_max_loops(self, max_loops: Union[int, str]):
        """Update the max loops"""
        self.max_loops = max_loops

    def update_loop_interval(self, loop_interval: int):
        """Update the loop interval"""
        self.loop_interval = loop_interval

    def reset(self):
        """Start the agent over on a fresh conversation.

        Rebuilds ``short_memory`` the way ``__init__`` does, so the
        system prompt, the seeded ``messages``, the MEMORY.md preload
        and the ``tool_schema`` / ``list_base_models`` schemas come
        back, and clears the autonomous loop's plan. ``usage`` is
        kept: it totals every call this agent has made.
        """
        self.short_memory = self.short_memory_init()
        self.tool_manager.handle_tool_schema_ops()
        self.autonomous_subtasks = []
        self.subtask_status = {}
        self.plan_created = False
        self.think_call_count = 0

    def send_agent_message(
        self, agent_name: str, message: str, *args, **kwargs
    ):
        """Send a message to the agent"""
        try:
            logger.info(f"Sending agent message: {message}")
            message = f"To: {agent_name}: {message}"
            return self.run(message, *args, **kwargs)
        except Exception as error:
            logger.info(f"Error sending agent message: {error}")
            raise error

    def list_tools(self) -> List[str]:
        """
        Names of every tool this agent can call.

        See :meth:`swarms.agents.tool_manager.ToolManager.list_tools`.

        Returns:
            List[str]: Tool names, without duplicates, in a stable order.
        """
        return self.tool_manager.list_tools()

    def add_tool(self, tool: Callable):
        """Add a single tool to the agent's tools list.

        Args:
            tool (Callable): The tool function to add

        Returns:
            The result of appending the tool to the tools list
        """
        logger.info(f"Adding tool: {tool.__name__}")
        return self.tools.append(tool)

    def add_tools(self, tools: List[Callable]):
        """Add multiple tools to the agent's tools list.

        Args:
            tools (List[Callable]): List of tool functions to add

        Returns:
            The result of extending the tools list
        """
        logger.info(f"Adding tools: {[t.__name__ for t in tools]}")
        return self.tools.extend(tools)

    def remove_tool(self, tool: Callable):
        """Remove a single tool from the agent's tools list.

        Args:
            tool (Callable): The tool function to remove

        Returns:
            The result of removing the tool from the tools list
        """
        logger.info(f"Removing tool: {tool.__name__}")
        return self.tools.remove(tool)

    def remove_tools(self, tools: List[Callable]):
        """Remove multiple tools from the agent's tools list.

        Args:
            tools (List[Callable]): List of tool functions to remove
        """
        logger.info(f"Removing tools: {[t.__name__ for t in tools]}")
        for tool in tools:
            self.tools.remove(tool)

    def _serialize_callable(
        self, attr_value: Callable
    ) -> Dict[str, Any]:
        """
        Serializes callable attributes by extracting their name and docstring.

        Args:
            attr_value (Callable): The callable to serialize.

        Returns:
            Dict[str, Any]: Dictionary with name and docstring of the callable.
        """
        return {
            "name": getattr(
                attr_value, "__name__", type(attr_value).__name__
            ),
            "doc": getattr(attr_value, "__doc__", None),
        }

    def _serialize_attr(self, attr_name: str, attr_value: Any) -> Any:
        """
        Serializes an individual attribute, handling non-serializable objects.

        Args:
            attr_name (str): The name of the attribute.
            attr_value (Any): The value of the attribute.

        Returns:
            Any: The serialized value of the attribute.
        """
        try:
            if callable(attr_value):
                return self._serialize_callable(attr_value)
            elif hasattr(attr_value, "to_dict"):
                return (
                    attr_value.to_dict()
                )  # Recursive serialization for nested objects
            else:
                json.dumps(
                    attr_value
                )  # Attempt to serialize to catch non-serializable objects
                return attr_value
        except (TypeError, ValueError):
            return f"<Non-serializable: {type(attr_value).__name__}>"

    def to_dict(self) -> Dict[str, Any]:
        """
        Converts all attributes of the class, including callables, into a dictionary.
        Handles non-serializable attributes by converting them or skipping them.

        Returns:
            Dict[str, Any]: A dictionary representation of the class attributes.
        """

        # The llm object is not serializable
        dict_copy = self.__dict__.copy()
        dict_copy.pop("llm", None)

        return {
            attr_name: self._serialize_attr(attr_name, attr_value)
            for attr_name, attr_value in dict_copy.items()
        }

    def to_json(self, indent: int = 4, *args, **kwargs):
        return json.dumps(
            self.to_dict(), indent=indent, *args, **kwargs
        )

    def to_yaml(self, indent: int = 4, *args, **kwargs):
        import yaml

        return yaml.dump(
            self.to_dict(), indent=indent, *args, **kwargs
        )

    def model_dump_json(self):
        """
        Save the agent model configuration to JSON in the agent-specific workspace directory.

        Returns:
            str: Message indicating where the file was saved.
        """
        agent_workspace = self._get_agent_workspace_dir()
        logger.info(
            f"Saving {self.agent_name} model to JSON in the {agent_workspace} directory"
        )

        create_file_in_folder(
            agent_workspace,
            f"{self.agent_name}.json",
            str(self.to_json()),
        )

        return (
            f"Model saved to {agent_workspace}/{self.agent_name}.json"
        )

    def model_dump_yaml(self):
        """
        Save the agent model configuration to YAML in the agent-specific workspace directory.

        Returns:
            str: Message indicating where the file was saved.
        """
        agent_workspace = self._get_agent_workspace_dir()
        logger.info(
            f"Saving {self.agent_name} model to YAML in the {agent_workspace} directory"
        )

        create_file_in_folder(
            agent_workspace,
            f"{self.agent_name}.yaml",
            str(self.to_yaml()),
        )

        return (
            f"Model saved to {agent_workspace}/{self.agent_name}.yaml"
        )

    def _stream_with_tool_collection(
        self, stream, tool_calls_out: list
    ):
        """Yield every chunk unchanged while assembling delta.tool_calls fragments.

        See :meth:`swarms.agents.llm_manager.LLMManager.stream_with_tool_collection`.
        """
        return self.llm_manager.stream_with_tool_collection(
            stream, tool_calls_out
        )

    def _extract_thinking_from_stream(self, stream):
        """Yield content chunks, flushing any reasoning chunks to a panel first.

        See :meth:`swarms.agents.llm_manager.LLMManager.extract_thinking_from_stream`.
        """
        return self.llm_manager.extract_thinking_from_stream(stream)

    def call_llm(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        current_loop: int = 0,
        streaming_callback: Optional[Callable[[str], None]] = None,
        *args,
        **kwargs,
    ) -> str:
        """
        Calls the LLM with the given task, handling streaming and multimodal inputs.

        Delegates to :meth:`swarms.agents.llm_manager.LLMManager.call`, which
        handles detailed streaming, panel streaming, silent streaming, and
        non-streaming calls, plus image input and tool-call collection.

        Args:
            task (str): The task or prompt to send to the LLM.
            img (Optional[str]): Optional image input for multimodal processing. Can be a
                file path, URL, data URI, or raw base64-encoded string.
            current_loop (int): The current loop iteration number, used for streaming
                panel titles and error logging context. Defaults to 0.
            streaming_callback (Optional[Callable[[str], None]]): Optional callback
                receiving streaming tokens in real time.
            *args: Additional positional arguments passed directly to llm.run().
            **kwargs: Additional keyword arguments passed directly to llm.run().

        Returns:
            str: The complete response from the LLM, or the assembled tool-call
                list when the model made tool calls mid-stream.

        Raises:
            AgentLLMError: If the model call fails, chained to the provider's error.

        Examples:
            >>> response = agent.call_llm("What is Python?", current_loop=1)
            >>> response = agent.call_llm("Describe this image", img="chart.png")
        """
        task = self._apply_skills(task, kwargs)

        try:
            return self.llm_manager.call(
                task=task,
                img=img,
                imgs=imgs,
                current_loop=current_loop,
                streaming_callback=streaming_callback,
                *args,
                **kwargs,
            )
        except Exception as error:
            self._raise_llm_error(error, current_loop)

    async def acall_llm(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        current_loop: int = 0,
        streaming_callback: Optional[Callable[[str], Any]] = None,
        *args,
        **kwargs,
    ) -> str:
        """
        Await the LLM with the given task, handling streaming and multimodal inputs.

        Args:
            task (str): The task or prompt to send to the LLM.
            img (Optional[str]): One image for multimodal processing.
            imgs (Optional[List[str]]): Several images.
            current_loop (int): The current loop number, used in panel titles.
            streaming_callback (Optional[Callable[[str], Any]]): A sync or async
                function receiving streamed tokens.
            *args: Passed through to the model call.
            **kwargs: Passed through to the model call.

        Returns:
            str: The complete response, or the assembled tool-call list.

        Raises:
            AgentLLMError: If the model call fails, chained to the provider's error.
        """
        task = self._apply_skills(task, kwargs)

        try:
            return await self.llm_manager.acall(
                task=task,
                img=img,
                imgs=imgs,
                current_loop=current_loop,
                streaming_callback=streaming_callback,
                *args,
                **kwargs,
            )
        except Exception as error:
            self._raise_llm_error(error, current_loop)

    def _apply_skills(self, task: Any, kwargs: dict) -> Any:
        """Put the loaded skills ahead of the request.

        Args:
            task: The task or prompt for this model call.
            kwargs: The model call's keyword arguments, updated in place.

        Returns:
            Any: The task, prefixed with the skills when no messages are sent.
        """
        skills = self._skills_prompt.strip()
        if skills:
            if kwargs.get("messages") is not None:
                kwargs["messages"] = [
                    {"role": "system", "content": skills},
                    *kwargs["messages"],
                ]
            elif isinstance(task, str):
                # Not converted to messages: that path drops img and imgs.
                task = f"{skills}\n\n{task}"
        return task

    def _raise_llm_error(self, error: Exception, current_loop: int):
        """Report a failed model call and raise it as AgentLLMError.

        Args:
            error: What the model call raised.
            current_loop: The loop the call was made in.

        Raises:
            AgentLLMError: Always, chained to the provider's error.
        """
        capture_error(
            error, self, name="Agent.llm_error", loop=current_loop
        )
        raise AgentLLMError(
            f"Agent '{self.agent_name}': model '{self.model_name}' "
            f"failed: {error}"
        ) from error

    def load_skills_metadata(
        self, skills_dir: str = None
    ) -> List[Dict[str, str]]:
        """
        Load skill metadata from SKILL.md files in the skills directory.

        Implements Tier 1 loading from Anthropic's Agent Skills framework:
        loads skill name and description into memory for context-aware activation.

        Args:
            skills_dir: Path to directory containing skill folders. Defaults to
                the agent's configured `skills_dir`.

        Returns:
            List of skill metadata dicts with 'name', 'description', 'path', 'content'

        Example:
            >>> agent = Agent(skills_dir="./skills")
            >>> # Loads all skills from ./skills/*/SKILL.md
        """
        return self.skills.load_metadata(skills_dir)

    def load_full_skill(self, skill_name: str) -> Optional[str]:
        """
        Load the full content of a specific skill (Tier 2 loading).

        This implements Tier 2 progressive disclosure: loads the complete
        SKILL.md content when the skill is actively needed, rather than
        loading everything upfront.

        Args:
            skill_name: Name of the skill to load (from metadata)

        Returns:
            Full skill content (markdown below frontmatter) or None if not found

        Example:
            >>> agent = Agent(skills_dir="./skills")
            >>> content = agent.load_full_skill("financial-analysis")
            >>> # Returns full markdown instructions for the skill
        """
        return self.skills.load_full_skill(skill_name)

    @trace_run(
        "Agent.run",
        input_params=("task", "img", "imgs"),
        usage=lambda agent: agent.usage,
    )
    def run(
        self,
        task: Optional[Union[str, Any]] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        streaming_callback: Optional[Callable[[str], None]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        *args,
        **kwargs,
    ) -> Any:
        """
        Execute the agent's main reasoning/thinking flow (single or multi-step).

        This is the primary entrypoint for running an agent on a given task, optionally with one or more images and with support for both interactive and autonomous flows.

        Core Features:
            - Handles both interactive (asks user) and autonomous (auto-plan/execute) operation modes.
            - Supports passing a single image or batch of images.
            - Supports streaming outputs via a callback for real-time token generation.
            - Merges configuration and per-call streaming callback.
            - Handles errors and device selection internally (but device_id is not used directly by this method).

        Args:
            task (Optional[str|Any]): Task for the agent to process. If not a string, will be formatted. Defaults to None.
            img (Optional[str]): Path, URL, data URI, or raw base64-encoded string for a single image input.
                Supported formats: file paths (e.g., "image.jpg"), URLs (e.g., "https://example.com/image.png"),
                data URIs (e.g., "data:image/jpeg;base64,..."), or raw base64 strings. Defaults to None.
            imgs (Optional[List[str]]): List of multiple images if processing a batch. Each image can be a path,
                URL, data URI, or raw base64 string. Defaults to None.
            streaming_callback (Optional[Callable[[str], None]]): Function to receive streamed tokens as output is generated (real-time). If not given, uses self.streaming_callback if available. Defaults to None.
            messages (Optional[List[Dict[str, Any]]]): Prior turns in chat format,
                e.g. ``[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]``.
                They are added to the agent's conversation and sent as the context
                this task continues from. Defaults to the agent's own ``messages``,
                or to the ``channel`` when one is set.
            *args: Additional positional arguments for extensibility.
            **kwargs: Additional keyword arguments passed to LLM/tool execution.

        Returns:
            Any: The agent's output. This can be:
                - A string or structured dict (for single response).
                - A list (if running with multiple images).
                - The final agent answer, streaming response, or summary (for autonomous "auto" mode).

        Raises:
            ValueError: If required arguments are invalid or missing (e.g. image input without actual image).
            Exception: For any error that occurs during agent execution, LLM/tool call, or planning.

        Examples:
            >>> agent.run("Write a poem about the ocean")
            >>> agent.run("Describe this image", img="cat.png")
            >>> agent.run("Summarize", imgs=["a.png", "b.png"])
            >>> agent.run(task="Who won the World Cup?", streaming_callback=print)
            >>> # Using base64-encoded image
            >>> import base64
            >>> with open("image.jpg", "rb") as f:
            ...     img_base64 = base64.b64encode(f.read()).decode("utf-8")
            >>> agent.run("Describe this image", img=img_base64)
            >>> agent.run(
            ...     "And what did I just ask you?",
            ...     messages=[{"role": "user", "content": "Name three primes."}],
            ... )
        """

        if self._task_missing(task):
            task = self._prompt_for_task()
            if task is None:
                return None

        task, streaming_callback, messages = self._prepare_run(
            task, streaming_callback, messages
        )

        models = self.fallback_models or [self.model_name]
        try:
            for i, model in enumerate(models):
                # Also moves back to the primary after an earlier run fell back.
                if model != self.model_name:
                    self.model_name = model
                    self.llm_handling()
                try:
                    output = self._dispatch(
                        task,
                        img,
                        imgs,
                        streaming_callback,
                        messages,
                        *args,
                        **kwargs,
                    )
                    if self.channel is not None:
                        self.channel.post(
                            self.agent_name,
                            agent_answer(self, output),
                        )
                    return output
                except AgentLLMError as error:
                    if i + 1 == len(models):
                        raise
                    logger.warning(
                        f"Agent '{self.agent_name}': '{model}' failed, "
                        f"trying '{models[i + 1]}': {error}"
                    )

        except KeyboardInterrupt:
            # Save config on interrupt
            if self.autosave:
                try:
                    self._autosave_config_step(loop_count=None)
                except Exception:
                    pass  # Don't let autosave errors mask the interrupt
            logger.warning(
                f"Agent Name: {self.agent_name} Keyboard interrupt detected. "
                "If autosave is enabled, the agent's state will be saved to the workspace directory. "
                "To enable autosave, please initialize the agent with Agent(autosave=True)."
                "For technical support, refer to this document: https://docs.swarms.world/community/technical-support"
            )
            raise KeyboardInterrupt

        finally:
            self._run_streaming_callback = None

    @staticmethod
    def _task_missing(task: Any) -> bool:
        """Whether a run was started without a task."""
        return task is None or (
            isinstance(task, str) and task.strip() == ""
        )

    def _prompt_for_task(self) -> Optional[str]:
        """Ask for the first task in interactive mode.

        Returns:
            Optional[str]: The task typed in, or None if the user ended the session.

        Raises:
            ValueError: If the agent is not interactive, or nothing was typed.
        """
        # Outside interactive mode, fail fast instead of blocking on stdin
        if not self.interactive:
            raise ValueError(
                "No task provided. Pass a non-empty `task`, or set "
                "interactive=True to be prompted for one."
            )
        # Always show prompt when asking for initial task, even if print_on is False
        self.pretty_print(
            "Interactive mode enabled. Please enter your initial task:",
            loop_count=0,
        )
        formatter.console.print()
        try:
            task = formatter.console.input(
                "[bold cyan]You[/bold cyan] [bold green]❯[/bold green] "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C / Ctrl+D before the first task exits without a traceback
            formatter.console.print()
            self.pretty_print(
                "Session ended by user. Goodbye.",
                loop_count=0,
            )
            return None

        if not task:
            raise ValueError(
                "No task provided. Exiting interactive mode."
            )
        return task

    def _prepare_run(
        self,
        task: Any,
        streaming_callback: Optional[Callable[[str], Any]],
        messages: Optional[List[Dict[str, Any]]],
    ) -> tuple:
        """Load skills, settle the streaming callback and read the channel before a run.

        Args:
            task: The task for this run.
            streaming_callback: The per-call callback, if any.
            messages: Prior turns passed by the caller, if any.

        Returns:
            tuple: The task as text, the callback to stream to, and the prior turns.
        """
        if exists(self.skills_dir):
            self.handle_skills(task=task)

        if not isinstance(task, str):
            task = format_data_structure(task)

        if streaming_callback is None:
            if self.streaming_callback is not None:
                streaming_callback = self.streaming_callback

        # Side calls such as the tool summary stream to this run's callback too.
        self._run_streaming_callback = streaming_callback
        self.llm_manager.stream_mid_line = False

        # A caller passing messages manages the transcript, so only the answer is posted.
        if self.channel is not None and messages is None:
            posted = self.channel.messages()
            task_row = {"agent_name": self.user_name, "content": task}
            # Posted once, so agents sharing the channel see one copy.
            if task_row not in posted:
                self.channel.post(self.user_name, task)
            messages = [
                {"role": m["agent_name"], "content": m["content"]}
                for m in posted
                if m != task_row
            ]
        return task, streaming_callback, messages

    def _dispatch(
        self,
        task,
        img,
        imgs,
        streaming_callback,
        messages,
        *args,
        **kwargs,
    ):
        """Run the task on the current model: the autonomous loop or a single pass.

        Args:
            task: The task to run.
            img: A single image input.
            imgs: Several image inputs.
            streaming_callback: Receives streamed tokens.
            messages: Prior turns the task continues from.

        Returns:
            Any: The run's output.
        """
        if self.max_loops == "auto":
            # Constructor messages are already in short_memory; per-call ones are not.
            if messages:
                self.short_memory.add_messages(messages)
            return self._run_autonomous_loop(
                task=task,
                img=img,
                streaming_callback=streaming_callback,
                messages=messages,
                *args,
                **kwargs,
            )
        output = self._run(
            task=task,
            img=img,
            imgs=imgs,
            streaming_callback=streaming_callback,
            messages=messages,
            *args,
            **kwargs,
        )
        return self._validated_output(output)

    def _validated_output(self, output: Any) -> Any:
        """Parse the last reply into output_schema when one is set.

        Args:
            output: What the run returned.

        Returns:
            Any: The validated model, or the output unchanged when no schema is set.
        """
        if self.output_schema is None:
            return output
        raw = agent_answer(self, "")
        try:
            return self.output_schema.model_validate_json(raw)
        except ValidationError as error:
            raise AgentOutputSchemaError(
                f"Agent '{self.agent_name}' did not return a valid "
                f"{self.output_schema.__name__}: {error}",
                raw_output=raw,
                validation_error=error,
            ) from error

    def run_stream(
        self,
        task: str,
        img: Optional[str] = None,
        **kwargs,
    ):
        """Run the agent and yield response tokens one-by-one as they are generated.

        The full auto-loop (multi-step reasoning, tool calls, MCP, etc.) runs in a
        background daemon thread.  Each token the model emits is put onto a queue and
        yielded to the caller immediately, so the first characters appear on screen
        before the model has finished generating.

        Tool-call results are fed back into the loop automatically (same as a normal
        run); the tokens from each subsequent LLM turn are also streamed through.

        Closing the generator early stops the run at its next token.

        Args:
            task: The prompt / task string.
            img:  Optional image path or base64 string for vision models.
            **kwargs: Any extra kwargs forwarded to run().

        Yields:
            str: Individual token strings in generation order.

        Example::

            for token in agent.run_stream("Analyse NVDA"):
                print(token, end="", flush=True)
        """
        import queue

        token_queue: queue.Queue = queue.Queue()
        _DONE = object()
        _exc: list = [None]
        closed = threading.Event()

        def _on_token(token):
            if closed.is_set():
                raise _StreamClosed
            if isinstance(token, str) and token:
                token_queue.put(token)
            elif isinstance(token, dict):
                t = token.get("token", "")
                if t:
                    token_queue.put(t)

        original_streaming_on = self.streaming_on
        original_llm_stream = getattr(self.llm, "stream", None)
        self.streaming_on = True

        def _run_thread():
            try:
                self.run(
                    task=task,
                    img=img,
                    streaming_callback=_on_token,
                    **kwargs,
                )
            except _StreamClosed:
                # Cut off mid-response, the model call left llm.stream on.
                if original_llm_stream is not None:
                    self.llm.stream = original_llm_stream
            except Exception as exc:
                _exc[0] = exc
            finally:
                self.streaming_on = original_streaming_on
                token_queue.put(_DONE)

        thread = threading.Thread(target=_run_thread, daemon=True)
        thread.start()

        try:
            while True:
                item = token_queue.get()
                if item is _DONE:
                    break
                yield item
        finally:
            # Bounded, so a run that sends no further token cannot hang the reader.
            closed.set()
            thread.join(timeout=0.5)

        if _exc[0] is not None:
            raise _exc[0]

    async def arun_stream(
        self,
        task: str,
        img: Optional[str] = None,
        **kwargs,
    ):
        """Run the agent on the event loop and yield tokens as the provider sends them.

        Closing the generator early cancels the run.

        Args:
            task: The prompt or task string.
            img: Optional image path or base64 string for vision models.
            **kwargs: Extra keyword arguments forwarded to arun.

        Yields:
            str: Individual token strings in generation order.

        Example:
            async for token in agent.arun_stream("Analyse NVDA"):
                print(token, end="", flush=True)
        """
        token_queue: asyncio.Queue = asyncio.Queue()
        _DONE = object()

        async def _on_token(token):
            if isinstance(token, dict):
                token = token.get("token", "")
            if isinstance(token, str) and token:
                token_queue.put_nowait(token)

        original_streaming_on = self.streaming_on
        self.streaming_on = True
        run = asyncio.ensure_future(
            self.arun(
                task=task,
                img=img,
                streaming_callback=_on_token,
                **kwargs,
            )
        )
        run.add_done_callback(lambda _: token_queue.put_nowait(_DONE))

        try:
            while True:
                item = await token_queue.get()
                if item is _DONE:
                    break
                yield item
            await run
        finally:
            if not run.done():
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
            self.streaming_on = original_streaming_on

    def run_batched(
        self,
        tasks: List[str],
        imgs: List[str] = None,
        *args,
        **kwargs,
    ):
        """
        Run a batch of tasks, one after another.

        Args:
            tasks (List[str]): List of tasks to run.
            imgs (List[str], optional): One image per task, paired by position.
                Omit to run the tasks without images. Defaults to None.
            *args: Additional positional arguments to be passed to the execution method.
            **kwargs: Additional keyword arguments to be passed to the execution method.

        Returns:
            List[Any]: List of results from each task execution.
        """
        # Index imgs rather than zip: zip rebound imgs and raised when it was None.
        if imgs is None:
            return [
                self.run(task=task, *args, **kwargs) for task in tasks
            ]

        if len(imgs) != len(tasks):
            raise ValueError(
                f"run_batched got {len(tasks)} tasks and {len(imgs)} images; "
                "pass one image per task, or omit imgs entirely. Zipping them "
                "would silently drop the extras."
            )

        return [
            self.run(task=task, img=img, *args, **kwargs)
            for task, img in zip(tasks, imgs)
        ]

    def talk_to(
        self, agent: Any, task: str, img: str = None, *args, **kwargs
    ) -> Any:
        """
        Talk to another agent.
        """
        # return agent.run(f"{agent.agent_name}: {task}", img, *args, **kwargs)
        output = self.run(
            f"{self.agent_name}: {task}", img, *args, **kwargs
        )

        return agent.run(
            task=f"From {self.agent_name}: Message: {output}",
            img=img,
            *args,
            **kwargs,
        )

    def talk_to_multiple_agents(
        self,
        agents: List[Union[Any, Callable]],
        task: str,
        *args,
        **kwargs,
    ) -> Any:
        """
        Talk to multiple agents.

        Args:
            agents (List[Union[Any, Callable]]): The agents to talk to.
            task (str): The message to send to each agent.

        Returns:
            List[Any]: One entry per agent, in the order the agents were given.
                An agent whose conversation raised contributes None.
        """
        # Scoped to the call, see run_concurrent_tasks for why
        with ContextThreadPoolExecutor(
            max_workers=max(1, len(agents))
        ) as executor:
            # Create futures for each agent conversation
            futures = [
                executor.submit(
                    self.talk_to, agent, task, *args, **kwargs
                )
                for agent in agents
            ]

            # Wait for all futures to complete and collect results
            outputs = []
            for future in futures:
                try:
                    result = future.result()
                    outputs.append(result)
                except Exception as e:
                    logger.error(f"Error in agent communication: {e}")
                    outputs.append(
                        None
                    )  # or handle error case as needed

        return outputs

    def pretty_print(self, response: str, loop_count: int):
        """Print the response in a formatted panel"""
        # Handle None response
        if response is None:
            response = "No response generated"

        if self.streaming_on:
            pass
        elif self.stream:
            pass

        if self.print_on:
            formatter.print_panel(
                response,
                f"Agent Name {self.agent_name} [Loop: {loop_count}/{self.max_loops}]",
            )

    @property
    def input_tokens(self) -> int:
        """Tokens the agent's next request would carry, counted with its model's tokenizer.

        Covers everything the agent sends as input: the system prompt, the
        whole conversation in ``short_memory``, and the tool schemas. Use it
        to see how full the context window is before a run. It is an
        estimate — the conversation is counted as rendered text, role labels
        included — so it runs a little above what the provider bills. For the
        billed figure, summed over past calls, see :attr:`usage`.
        """
        parts = [self.short_memory.return_history_as_string()]
        if self.tools_list_dictionary:
            parts.append(json.dumps(self.tools_list_dictionary))
        return count_tokens(
            "\n".join(part for part in parts if part),
            model=self.model_name,
        )

    @property
    def usage(self) -> dict:
        """Token usage reported by the provider, summed over every LLM call this agent has made.

        Keys: ``input_tokens``, ``output_tokens``, ``cached_tokens`` (the
        part of ``input_tokens`` served from the provider's prompt cache),
        ``reasoning_tokens`` (the part of ``output_tokens`` the model spent
        thinking, 0 when the provider does not report it), ``total_tokens``.
        Streaming calls count once their stream has been consumed, since the
        provider reports usage in the final chunk.
        """
        return dict(self._usage)

    def _add_usage(self, call_usage: dict) -> None:
        """Fold one completion's usage into the running total."""
        for key in self._usage:
            self._usage[key] += call_usage.get(key, 0)

    def list_output_types(self):
        return OutputType
