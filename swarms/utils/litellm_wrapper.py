"""LiteLLM wrapper for chat completions, streaming, tools, and vision."""

import copy
import re
import traceback
from typing import Any, Callable, List, Optional, Union

from loguru import logger
from pydantic import BaseModel

from swarms.utils import llm_backend
from swarms.utils.formatter import formatter
from swarms.utils.image_file_b64 import (
    get_image_base64,
    is_base64_encoded,
    save_base64_as_image,
)
from swarms.utils.llm_backend import acompletion, completion

# Only a yes is remembered: RouteHub answers no while OpenRouter's model list is unreachable.
_VISION_MODELS = set()

# Marks the user's task turn, where images go; removed before the request is sent.
TASK_TURN_KEY = "swarms_task_turn"

# OpenAI models that accept function tools only on the Responses API.
_RESPONSES_ONLY_TOOL_MODELS = re.compile(
    r"^(?:openai/)?(gpt-[\d.]+-(?:sol|astra).*)$"
)

_CLAUDE_VERSION = re.compile(
    r"claude-(?:[a-z]+-)?(\d+)(?:[-.](\d{1,2})(?!\d))?"
)

_ANTHROPIC_ROUTES = ("anthropic", "bedrock", "vertex_ai")


def _rejects_thinking_budget(model: str) -> bool:
    """Return whether the model takes adaptive thinking only.

    Anthropic documents a 400 for a thinking budget on Claude 4.7 and
    later.

    Args:
        model: The model name, on any route.

    Returns:
        True for Claude 4.7 and later.
    """
    match = _CLAUDE_VERSION.search(model.lower())
    if match is None:
        return False

    return (int(match[1]), int(match[2] or 0)) >= (4, 7)


def _model_supports_vision(model: str) -> bool:
    """Return whether the model accepts images.

    Args:
        model: The model name.

    Returns:
        True if the model is known to accept images.
    """
    if model in _VISION_MODELS:
        return True
    if llm_backend.supports_vision(model=model):
        _VISION_MODELS.add(model)
        return True
    return False


class NetworkConnectionError(Exception):
    """Raised when the wrapper cannot reach the LLM API."""


def gemini_output_img_handler(response: any):
    """Save a Gemini base64 image to disk, or return the text content.

    Args:
        response: The Gemini completion response.

    Returns:
        The saved image path, or the original message content.
    """
    response_content = response.choices[0].message.content

    base64_prefixes = [
        "data:image/jpeg;base64,",
        "data:image/jpg;base64,",
        "data:image/png;base64,",
        "data:image/gif;base64,",
        "data:image/webp;base64,",
        "data:image/bmp;base64,",
        "data:image/tiff;base64,",
        "data:image/svg+xml;base64,",
    ]

    if isinstance(response_content, str) and any(
        response_content.strip().startswith(prefix)
        for prefix in base64_prefixes
    ):
        return save_base64_as_image(base64_data=response_content)
    else:
        return response_content


def empty_usage() -> dict:
    """Return a zeroed usage dict matching Agent.usage.

    Returns:
        Token counts all set to 0.
    """
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }


def add_usage(total: dict, call_usage: dict) -> None:
    """Add token counts to a running total, in place.

    Args:
        total: The running total to update.
        call_usage: Token counts to add. A missing or None count adds 0,
            and keys that total lacks are ignored.
    """
    for key in total:
        total[key] += call_usage.get(key) or 0


def _field(obj: any, name: str, default: any = None) -> any:
    """Return a named field from a dict or object, or default.

    Args:
        obj: A dict or object to read from.
        name: The field name.
        default: Value returned when the field is missing.

    Returns:
        The field value, or default.
    """
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def usage_from_response(response: any) -> Optional[dict]:
    """Normalise a completion usage block into Agent.usage fields.

    Cache reads and reasoning tokens are breakdowns of the input and
    output counts, not additions. A missing breakdown is recorded as 0.

    Args:
        response: A completion response, as a dict or object.

    Returns:
        Token counts keyed like Agent.usage, or None if usage is absent.
    """
    usage = _field(response, "usage")
    if not usage:
        return None
    prompt_details = _field(usage, "prompt_tokens_details")
    cached = (
        _field(prompt_details, "cached_tokens", 0)
        if prompt_details
        else 0
    )
    completion_details = _field(usage, "completion_tokens_details")
    reasoning = (
        _field(completion_details, "reasoning_tokens", 0)
        if completion_details
        else 0
    )
    input_tokens = _field(usage, "prompt_tokens", 0) or 0
    output_tokens = _field(usage, "completion_tokens", 0) or 0
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached or 0,
        "reasoning_tokens": reasoning or 0,
        "total_tokens": _field(usage, "total_tokens", 0)
        or input_tokens + output_tokens,
    }


def _pop_task_turn(messages: List[dict]) -> Optional[int]:
    """Remove the task-turn mark from every message and return where it was.

    Args:
        messages: The request messages, changed in place.

    Returns:
        Index of the first marked message, or None when none is marked.
    """
    task_turn = None
    for index, message in enumerate(messages):
        if isinstance(message, dict) and TASK_TURN_KEY in message:
            if task_turn is None and message[TASK_TURN_KEY]:
                task_turn = index
            messages[index] = {
                key: value
                for key, value in message.items()
                if key != TASK_TURN_KEY
            }
    return task_turn


def _image_blocks(message: Any) -> List[dict]:
    """Return the image blocks in one message.

    Args:
        message: A request message.

    Returns:
        The message's image_url blocks, in order.
    """
    content = (
        message.get("content") if isinstance(message, dict) else None
    )
    if not isinstance(content, list):
        return []
    return [
        block
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "image_url"
    ]


class LiteLLM:
    """Wrapper that calls language models through LiteLLM.

    Args:
        model_name: LiteLLM model id. Defaults to claude-sonnet-5-6.
        system_prompt: System message. Defaults to None.
        stream: Stream tokens as they arrive. Defaults to False.
        temperature: Sampling temperature. None uses the provider
            default.
        max_tokens: Output token cap. Defaults to 4000.
        ssl_verify: Verify TLS certificates. Defaults to False.
        tools_list_dictionary: OpenAI-format tool definitions.
        tool_choice: auto, none, or a tool name. Defaults to auto.
        parallel_tool_calls: Allow parallel tool calls. Defaults to
            False.
        retries: Retry attempts for failed calls. Defaults to 3.
        verbose: Enable verbose logging. Defaults to False.
        caching: Cache identical full responses. Defaults to False.
        prompt_caching: Insert provider prompt-cache breakpoints.
            Defaults to False.
        cache_config: Prompt-caching options used when
            prompt_caching is True. Keys: ttl, cache_system_prompt,
            cache_messages, cache_tools, override, prompt_cache_key,
            prompt_cache_retention.
        mcp_call: Format tool calls for MCP. Defaults to False.
        top_p: Nucleus sampling. None uses the provider default.
        functions: Legacy function definitions. Defaults to None.
        return_all: Return the full response object. Defaults to
            False.
        base_url: Custom API base URL. Defaults to None.
        api_key: API key. Defaults to env or LiteLLM config.
        api_version: Provider API version. Defaults to None.
        reasoning_effort: low, medium, or high. Claude 4.7 and later
            also take xhigh and max. Defaults to None.
        drop_params: Drop unsupported parameters. Defaults to True.
        thinking_tokens: Thinking token budget. Claude 4.7 and later
            take no budget, so set reasoning_effort there. Defaults to
            None.
        reasoning_enabled: Enable reasoning mode. Defaults to False.
        response_format: Provider response format, such as JSON
            mode.
        agent_name: Name used in thinking-panel titles.
        usage_hook: Called after each non-streaming call with its
            token usage.
        *args: Extra positional args stored for run.
        **kwargs: Extra keyword args stored for run.
    """

    def __init__(
        self,
        model_name: str = "claude-sonnet-5-6",
        system_prompt: str = None,
        stream: bool = False,
        temperature: Optional[float] = None,
        max_tokens: int = 4000,
        ssl_verify: bool = False,
        tools_list_dictionary: List[dict] = None,
        tool_choice: str = "auto",
        parallel_tool_calls: bool = False,
        retries: int = 3,
        verbose: bool = False,
        caching: bool = False,
        prompt_caching: bool = False,
        cache_config: dict = None,
        mcp_call: bool = False,
        top_p: Optional[float] = None,
        functions: List[dict] = None,
        return_all: bool = False,
        base_url: str = None,
        api_key: str = None,
        api_version: str = None,
        reasoning_effort: str = None,
        drop_params: bool = True,
        thinking_tokens: int = None,
        reasoning_enabled: bool = False,
        response_format: any = None,
        agent_name: str = None,
        usage_hook: Optional[Callable[[dict], None]] = None,
        *args,
        **kwargs,
    ):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.stream = stream
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ssl_verify = ssl_verify
        self.tools_list_dictionary = tools_list_dictionary
        self.tool_choice = tool_choice
        self.parallel_tool_calls = parallel_tool_calls
        self.caching = caching
        self.prompt_caching = prompt_caching
        self.cache_config = cache_config or {}
        self.mcp_call = mcp_call
        self.top_p = top_p
        self.functions = functions
        self.return_all = return_all
        self.base_url = base_url
        self.api_key = api_key
        self.api_version = api_version
        self.reasoning_effort = reasoning_effort
        self.thinking_tokens = thinking_tokens
        self.reasoning_enabled = reasoning_enabled
        self.verbose = verbose
        self.response_format = response_format
        self.agent_name = agent_name
        self.usage_hook = usage_hook
        self.usage = empty_usage()
        self.last_finish_reason: Optional[str] = None
        self.last_response_model: Optional[str] = None
        self.last_request: Optional[dict] = None
        self.last_response: Any = None
        self.messages = []  # Initialize messages list

        # litellm reads these from module globals shared by every agent; RouteHub takes them per call.
        self._backend_options = {}
        self.retries = retries
        backend_options = {
            "set_verbose": verbose,
            "ssl_verify": ssl_verify,
            "drop_params": drop_params,
        }
        if llm_backend.BACKEND == "litellm":
            litellm = llm_backend.backend_module()
            for name, value in backend_options.items():
                setattr(litellm, name, value)
        else:
            self._backend_options = backend_options

        # Add system prompt if present (Anthropic rejects empty system blocks)
        if isinstance(self.system_prompt, str):
            self.system_prompt = self.system_prompt.strip()
            if self.system_prompt:
                self.messages.append(
                    {"role": "system", "content": self.system_prompt}
                )
        elif self.system_prompt is not None:
            # Non-string system prompt (rare) - only include if not None
            self.messages.append(
                {"role": "system", "content": self.system_prompt}
            )

        # Store additional args and kwargs for use in run method
        self.init_args = args
        self.init_kwargs = kwargs

    def _process_additional_args(
        self, completion_params: dict, runtime_args: tuple
    ):
        """Merge init and runtime extra arguments into completion_params.

        Args:
            completion_params: Parameters to update in place.
            runtime_args: Positional arguments passed to run.
        """
        # Process initialization args
        if self.init_args:
            if len(self.init_args) == 1 and isinstance(
                self.init_args[0], dict
            ):
                # If init_args contains a single dictionary, merge it
                completion_params.update(self.init_args[0])
            else:
                # Store other types of init_args for debugging
                completion_params["init_args"] = self.init_args

        # Process runtime args
        if runtime_args:
            if len(runtime_args) == 1 and isinstance(
                runtime_args[0], dict
            ):
                # If runtime_args contains a single dictionary, merge it (highest priority)
                completion_params.update(runtime_args[0])
            else:
                # Store other types of runtime_args for debugging
                completion_params["runtime_args"] = runtime_args

    def output_for_tools(self, response: any):
        """Extract tool calls from a completion response.

        Args:
            response: The LLM completion response.

        Returns:
            MCP-formatted function dicts, or the raw tool_calls list.
        """
        if self.mcp_call is True:
            tool_calls = response.choices[0].message.tool_calls

            # Check if there are multiple tool calls
            if len(tool_calls) > 1:
                # Return all tool calls if there are multiple
                return [
                    {
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        }
                    }
                    for tool_call in tool_calls
                ]
            else:
                # Single tool call
                out = tool_calls[0].function
                output = {
                    "function": {
                        "name": out.name,
                        "arguments": out.arguments,
                    }
                }
                return output
        else:
            out = response.choices[0].message.tool_calls

            if isinstance(out, BaseModel):
                out = out.model_dump()

            return out

    def output_for_reasoning(self, response: any):
        """Print reasoning or thinking content and return the main text.

        Args:
            response: The LLM completion response.

        Returns:
            The message content, or an empty string.
        """
        message = response.choices[0].message
        thinking_parts = []

        has_thinking_blocks = bool(
            hasattr(message, "thinking_blocks")
            and message.thinking_blocks
        )

        # Anthropic carries the same text in both fields, so collect only one.
        if has_thinking_blocks:
            for block in message.thinking_blocks:
                thinking = block.get("thinking", "")
                if thinking:
                    thinking_parts.append(thinking)
        elif (
            hasattr(message, "reasoning_content")
            and message.reasoning_content
        ):
            thinking_parts.append(message.reasoning_content)

        # Display all thinking content in a dedicated panel
        if thinking_parts:
            title = (
                f"{self.agent_name} | Thinking"
                if self.agent_name
                else "Thinking"
            )
            formatter.print_thinking_panel(
                "\n\n".join(thinking_parts),
                title=title,
            )

        # Return only the main content so memory stays clean
        return message.content or ""

    def _prepare_messages(
        self,
        task: Optional[str] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        messages: Optional[List[dict]] = None,
    ):
        """Build the message list for a completion call.

        Args:
            task: Text prompt. Omitted when None.
            img: One image path, URL, data URI, or base64 string.
            imgs: Additional images in the same formats.
            messages: Prebuilt OpenAI chat messages. When set, task is
                ignored and these messages are used instead.

        Returns:
            Messages ready to send, including the system prompt when set.
        """
        # An empty System section ("System: \n\nHuman: hi") makes Anthropic reject the system block.
        if isinstance(task, str) and "Human:" in task:
            stripped = task.lstrip()
            if stripped.startswith("System:"):
                try:
                    system_part, human_part = stripped.split(
                        "Human:", 1
                    )
                    # Remove the leading "System:" label and surrounding whitespace
                    system_content = system_part[
                        len("System:") :
                    ].strip()
                    if not system_content:
                        # No real system content → keep only the human text
                        task = human_part.strip()
                except ValueError:
                    # If splitting fails for any reason, fall back to original task
                    pass

        # Named `base` so it cannot shadow the `messages` parameter below.
        base = []
        for m in self.messages:
            if not isinstance(m, dict):
                continue
            if m.get("role") != "system":
                base.append(m)
                continue
            content = m.get("content")
            if content is None:
                continue
            if isinstance(content, str) and not content.strip():
                continue
            base.append(m)

        images = [
            i for i in ([img] if img else []) + (imgs or []) if i
        ]
        if images:
            self.check_if_model_supports_vision(img=images[0])

        # A prebuilt body is already structured, so only this instance's system prompt is added.
        if messages is not None:
            prepared = base + list(messages)
            task_turn = _pop_task_turn(prepared)
            if images:
                self._attach_images(prepared, images, task_turn)
            if self.prompt_caching and prepared:
                self._apply_prompt_caching(prepared)
            if (
                prepared
                and prepared[-1].get("role") == "assistant"
                and self._needs_closing_user_turn()
            ):
                prepared.append(
                    {"role": "user", "content": "Continue."}
                )
            return prepared

        messages = base

        if images:
            # Handle vision case - this includes the task and every image
            messages = self.vision_processing(
                task=task, image=images, messages=messages
            )
        elif task is not None:
            # Only add task message if no image (since vision_processing handles both)
            messages.append({"role": "user", "content": task})

        # Insert prompt-caching breakpoints on the stable prefix if enabled.
        if self.prompt_caching and messages:
            self._apply_prompt_caching(messages)

        return messages

    def _cache_opt(self, key: str, default):
        """Read one cache_config option, or return default.

        Args:
            key: The cache_config key.
            default: Value used when the key is missing or None.

        Returns:
            The configured value, or default.
        """
        if isinstance(self.cache_config, dict):
            val = self.cache_config.get(key, default)
            return default if val is None else val
        return default

    def _supports_prompt_caching(self) -> bool:
        """Return whether to inject cache_control breakpoints.

        True for Anthropic Claude models unless cache_config override
        forces the result.

        Returns:
            True when prompt-cache markers should be added.
        """
        override = self._cache_opt("override", None)
        if override is not None:
            return bool(override)
        return self._is_anthropic_model()

    # OpenAI families that reject max_tokens and require max_completion_tokens
    _COMPLETION_TOKEN_FAMILIES = ("o1", "o3", "o4", "gpt-5", "gpt-6")

    def _output_token_key(self) -> str:
        """Return the output-token parameter name for this model.

        Returns:
            max_completion_tokens for OpenAI reasoning-era models,
            otherwise max_tokens.
        """
        name = (self.model_name or "").lower().split("/")[-1]
        if name.startswith(self._COMPLETION_TOKEN_FAMILIES):
            return "max_completion_tokens"
        return "max_tokens"

    @staticmethod
    def _swap_token_key_for(
        error: Exception, params: dict
    ) -> Optional[dict]:
        """Rename the output-token key when the error asks for the other one.

        Args:
            error: The provider rejection.
            params: The completion parameters that were sent.

        Returns:
            A copy of params with the key swapped, or None if the error
            is unrelated.
        """
        text = str(error)
        if "max_tokens" in params and "max_completion_tokens" in text:
            swapped = dict(params)
            swapped["max_completion_tokens"] = swapped.pop(
                "max_tokens"
            )
            return swapped
        if (
            "max_completion_tokens" in params
            and "max_completion_tokens" in text
            and "max_tokens" in text
        ):
            swapped = dict(params)
            swapped["max_tokens"] = swapped.pop(
                "max_completion_tokens"
            )
            return swapped
        return None

    def _is_anthropic_model(self) -> bool:
        """Return whether the model is an Anthropic Claude model.

        Returns:
            True for Claude names, including Bedrock and Vertex routes.
        """
        name = (self.model_name or "").lower()
        return "claude" in name or "anthropic" in name

    def _is_gemini_model(self) -> bool:
        """Return whether the model is a Google Gemini model.

        Returns:
            True for a Gemini model name on any route.
        """
        return "gemini" in (self.model_name or "").lower()

    def _needs_closing_user_turn(self) -> bool:
        """Return whether a trailing assistant turn needs a user turn after it.

        Returns:
            True for Gemini, and for Claude models without assistant
            prefill.
        """
        if self._is_gemini_model():
            return True

        if not self._is_anthropic_model():
            return False

        try:
            model_info = llm_backend.get_model_info(self.model_name)
        except Exception:
            return True

        return not model_info.get("supports_assistant_prefill")

    def _cache_control_value(self) -> dict:
        """Return the cache_control marker for the configured TTL.

        Returns:
            An ephemeral cache_control dict, with ttl set when not 5m.
        """
        marker = {"type": "ephemeral"}
        ttl = self._cache_opt("ttl", "5m")
        if ttl and ttl != "5m":
            marker["ttl"] = ttl
        return marker

    def _add_cache_control(self, message: dict) -> None:
        """Attach a cache_control breakpoint to one message in place.

        Args:
            message: The message to mark.
        """
        content = message.get("content")
        if content is None:
            return

        marker = self._cache_control_value()
        if isinstance(content, str):
            if not content.strip():
                return
            message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": marker,
                }
            ]
        elif isinstance(content, list) and content:
            # Prefer marking the last text block; otherwise the last block.
            for block in reversed(content):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                ):
                    block["cache_control"] = marker
                    return
            last = content[-1]
            if isinstance(last, dict):
                last["cache_control"] = marker

    def _apply_prompt_caching(self, messages: list) -> None:
        """Insert cache_control breakpoints when the provider needs them.

        Args:
            messages: The request messages, changed in place.
        """
        if not self._supports_prompt_caching():
            return

        # Cache the system prompt — the largest stable prefix of the request.
        if self._cache_opt("cache_system_prompt", True):
            for i, m in enumerate(messages):
                if isinstance(m, dict) and m.get("role") == "system":
                    messages[i] = copy.deepcopy(m)
                    self._add_cache_control(messages[i])
                    break

        # Cache through the images, so a later request with new text after them reuses them.
        if self._cache_opt("cache_messages", True):
            for i, m in enumerate(messages):
                if _image_blocks(m):
                    messages[i] = copy.deepcopy(m)
                    _image_blocks(messages[i])[-1][
                        "cache_control"
                    ] = self._cache_control_value()
                    break

        # Cache through the final message for incremental multi-turn caching.
        if self._cache_opt("cache_messages", True):
            messages[-1] = copy.deepcopy(messages[-1])
            self._add_cache_control(messages[-1])

    def _maybe_cache_tools(self, tools: list) -> list:
        """Return tools with a cache_control marker on the last tool.

        Args:
            tools: Tool definitions to send.

        Returns:
            The original list, or a copy with the last tool marked.
        """
        if not tools:
            return tools
        if not (
            self.prompt_caching and self._supports_prompt_caching()
        ):
            return tools
        if not self._cache_opt("cache_tools", True):
            return tools

        # Copy so we never mutate the shared tools_list_dictionary in place.
        cached = [
            dict(t) if isinstance(t, dict) else t for t in tools
        ]
        if isinstance(cached[-1], dict):
            cached[-1]["cache_control"] = self._cache_control_value()
        return cached

    def _apply_cache_request_params(
        self, completion_params: dict
    ) -> None:
        """Add request-level cache parameters from cache_config.

        Args:
            completion_params: Parameters to update in place.
        """
        if not self.prompt_caching:
            return

        # OpenAI-style controls, ignored by providers that lack them
        key = self._cache_opt("prompt_cache_key", None)
        if key is not None:
            completion_params["prompt_cache_key"] = key
        retention = self._cache_opt("prompt_cache_retention", None)
        if retention is not None:
            completion_params["prompt_cache_retention"] = retention

        # Anthropic 1-hour cache requires the extended-TTL beta header.
        if (
            self._supports_prompt_caching()
            and self._cache_opt("ttl", "5m") == "1h"
        ):
            headers = completion_params.get("extra_headers") or {}
            headers.setdefault(
                "anthropic-beta", "extended-cache-ttl-2025-04-11"
            )
            completion_params["extra_headers"] = headers

    # Anthropic accepts only these image formats; others fall back to JPEG.
    ANTHROPIC_IMAGE_FORMATS = frozenset(
        ["image/jpeg", "image/png", "image/gif", "image/webp"]
    )

    def _build_image_block(self, image: str) -> dict:
        """Build one image_url content block for an image.

        Args:
            image: File path, URL, data URI, or raw base64 string.

        Returns:
            An image_url content block.
        """
        if self._should_use_direct_url(image):
            image_block = {
                "type": "image_url",
                "image_url": {"url": image},
            }
        else:
            # get_image_base64 returns a data URI, the MIME type is in it
            image_url = get_image_base64(image)
            mime_type = "image/jpeg"
            if "data:" in image_url and ";base64," in image_url:
                mime_type = image_url.split(";base64,")[0].split(
                    "data:"
                )[1]
            if (
                self._is_anthropic_model()
                and mime_type not in self.ANTHROPIC_IMAGE_FORMATS
            ):
                mime_type = "image/jpeg"
            image_block = {
                "type": "image_url",
                "image_url": {"url": image_url, "format": mime_type},
            }

        return image_block

    def _build_vision_message(
        self, task: str, images: Union[str, List[str]]
    ) -> dict:
        """Build one user message with the task text and every image.

        Args:
            task: The text prompt.
            images: One image or a list of images.

        Returns:
            A user message whose content holds images then the text.
        """
        if isinstance(images, str):
            images = [images]

        # Images before the text, so a later request with new text keeps the same prefix.
        return {
            "role": "user",
            "content": [self._build_image_block(i) for i in images]
            + [{"type": "text", "text": task}],
        }

    def _attach_images(
        self,
        messages: List[dict],
        images: List[str],
        task_turn: Optional[int] = None,
    ) -> None:
        """Add the images to one user message of a prebuilt body.

        Args:
            messages: The request messages, changed in place.
            images: Image sources in any supported format.
            task_turn: Index of the user's task turn. None picks the
                last user message.
        """
        blocks = [self._build_image_block(image) for image in images]
        users = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]

        if not users:
            messages.append({"role": "user", "content": blocks})
            return

        target = task_turn if task_turn in users else users[-1]
        message = messages[target]
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]

        # A new dict, so the caller's own message is left as it was.
        messages[target] = {
            **message,
            "content": blocks + list(content or []),
        }

    def _should_use_direct_url(self, image: str) -> bool:
        """Return whether to pass the image URL through without base64.

        Args:
            image: URL, file path, or base64 string.

        Returns:
            True when a remote URL can be sent as-is.
        """
        # Don't use direct URL for base64 strings (data URI or raw base64)
        if is_base64_encoded(image):
            return False

        # Only use direct URL for HTTP/HTTPS URLs
        if not image.startswith(("http://", "https://")):
            return False

        # Check for local/custom models that might not support direct URLs
        model_lower = self.model_name.lower()
        local_indicators = [
            "localhost",
            "127.0.0.1",
            "local",
            "custom",
            "ollama",
            "llama-cpp",
        ]

        is_local = any(
            indicator in model_lower for indicator in local_indicators
        ) or (
            self.base_url is not None
            and any(
                indicator in self.base_url.lower()
                for indicator in local_indicators
            )
        )

        if is_local:
            return False

        # Use LiteLLM's supports_vision to check if model supports vision and direct URLs
        try:
            return _model_supports_vision(self.model_name)
        except Exception as e:
            logger.debug(
                f"Could not determine vision support for '{self.model_name}': {e}"
            )
            return False

    def vision_processing(
        self,
        task: str,
        image: Union[str, List[str]],
        messages: Optional[list] = None,
    ) -> list:
        """Append a vision user message to messages.

        Args:
            task: The text prompt.
            image: One image or a list of images.
            messages: Message list to append to. None starts a new list.

        Returns:
            The messages list with the vision message appended.
        """
        if messages is None:
            messages = []

        logger.info(f"Processing image for model: {self.model_name}")
        messages.append(self._build_vision_message(task, image))
        return messages

    def check_if_model_supports_vision(self, img: str = None):
        """Warn when the backend cannot confirm that the model accepts images.

        Args:
            img: The image about to be sent. None skips the check.
        """
        if img is None or _model_supports_vision(self.model_name):
            return

        logger.warning(
            f"Can't confirm that {self.model_name} accepts images, sending the image anyway."
        )

    def _route_tools_through_responses_api(
        self, params: dict
    ) -> None:
        """Rewrite a tool call for OpenAI models that require the Responses API.

        Args:
            params: Completion parameters, changed in place.
        """
        match = _RESPONSES_ONLY_TOOL_MODELS.match(
            self.model_name or ""
        )
        if match is None:
            return

        params["model"] = f"openai/responses/{match.group(1)}"
        # The Responses API always reports usage and rejects this option.
        params.pop("stream_options", None)
        params["tools"] = [
            (
                {"type": "function", **tool["function"]}
                if isinstance(tool.get("function"), dict)
                else tool
            )
            for tool in params["tools"]
        ]

        choice = params.get("tool_choice")
        if isinstance(choice, dict) and isinstance(
            choice.get("function"), dict
        ):
            name = choice["function"].get("name")
            params["tools"] = [
                tool
                for tool in params["tools"]
                if tool.get("name") == name
            ]
            params["tool_choice"] = "required"

    @staticmethod
    def _keep_effort_on_responses_api(params: dict) -> None:
        """Stop litellm dropping reasoning_effort on the Responses API.

        litellm maps no level above high there, so those become high.

        Args:
            params: Completion parameters, changed in place.
        """
        if not params["model"].startswith("openai/responses/"):
            return

        params["allowed_openai_params"] = ["reasoning_effort"]
        effort = params["reasoning_effort"]
        if effort in ("xhigh", "ultra", "max"):
            logger.warning(
                f"litellm cannot send effort {effort!r} to "
                f"{params['model']}, using 'high'"
            )
            params["reasoning_effort"] = "high"

    def _build_completion_params(
        self,
        task: str,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        runtime_args: tuple = (),
        runtime_kwargs: Optional[dict] = None,
        messages: Optional[List[dict]] = None,
    ) -> dict:
        """Assemble the parameter dict for a completion call.

        Runtime args and kwargs override init args and kwargs.

        Args:
            task: Text prompt.
            img: Optional image.
            imgs: Optional extra images.
            runtime_args: Positional args from run.
            runtime_kwargs: Keyword args from run.
            messages: Optional prebuilt chat messages.

        Returns:
            Parameters ready to pass to completion.
        """
        completion_params = {
            **self._backend_options,
            "model": self.model_name,
            "messages": self._prepare_messages(
                task=task, img=img, imgs=imgs, messages=messages
            ),
            "stream": self.stream,
            self._output_token_key(): self.max_tokens,
            "caching": self.caching,
            # Per request: litellm drops its module-level count after the first retried call.
            "num_retries": self.retries,
        }

        # Only include temperature if explicitly set (None = provider
        # default) — some models (e.g. Claude Sonnet 5.5) reject any
        # temperature value with HTTP 400 (issue #2390).
        if self.temperature is not None:
            completion_params["temperature"] = self.temperature

        # Only include top_p if explicitly set (not None)
        if self.top_p is not None:
            completion_params["top_p"] = self.top_p

        # A stream carries no usage unless asked, it then arrives as a final chunk
        if self.stream:
            completion_params["stream_options"] = {
                "include_usage": True
            }

        # Runtime kwargs override init kwargs
        if self.init_kwargs:
            completion_params.update(self.init_kwargs)
        if runtime_kwargs:
            completion_params.update(runtime_kwargs)

        if self.api_version is not None:
            completion_params["api_version"] = self.api_version

        if self.tools_list_dictionary is not None:
            completion_params.update(
                {
                    "tools": self._maybe_cache_tools(
                        self.tools_list_dictionary
                    ),
                    "tool_choice": self.tool_choice,
                    "parallel_tool_calls": self.parallel_tool_calls,
                }
            )
            self._route_tools_through_responses_api(completion_params)

        if self.functions is not None:
            completion_params["functions"] = self.functions

        if self.base_url is not None:
            completion_params["base_url"] = self.base_url

        # An explicit None would override litellm's env-var fallback
        if self.api_key is not None:
            completion_params["api_key"] = self.api_key

        if self.response_format is not None:
            completion_params["response_format"] = (
                self.response_format
            )

        # Forwarded even for models LiteLLM's registry lacks, drop_params covers the rest
        if self.reasoning_effort is not None:
            completion_params["reasoning_effort"] = (
                self.reasoning_effort
            )
            self._keep_effort_on_responses_api(completion_params)
            # litellm maps reasoning_effort to a thinking budget that max_tokens must exceed.
            self._apply_anthropic_thinking_constraints(
                completion_params, threshold=16000, target=16000
            )

        if (
            self.reasoning_enabled is True
            and self.thinking_tokens is not None
        ):
            completion_params["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_tokens,
            }
            # max_tokens must be greater than thinking budget_tokens.
            self._apply_anthropic_thinking_constraints(
                completion_params,
                threshold=self.thinking_tokens + 1,
                target=self.thinking_tokens + 1024,
            )

        # Apply request-level caching params (OpenAI keys, 1h TTL header)
        self._apply_cache_request_params(completion_params)

        # Merge init/runtime positional-dict args (highest priority)
        self._process_additional_args(completion_params, runtime_args)
        self._use_adaptive_thinking(completion_params)

        return completion_params

    @staticmethod
    def _use_adaptive_thinking(params: dict) -> None:
        """Replace a thinking budget on Claude models that reject one.

        Sends adaptive thinking instead, and no sampling settings. The
        effort moves to output_config on the Anthropic, Bedrock and
        Vertex routes. RouteHub maps it itself. Other routes keep
        reasoning_effort, which litellm still turns into a budget for
        Databricks. An effort of none changes nothing.

        Args:
            params: Completion parameters, changed in place.
        """
        model = params.get("model") or ""
        effort = params.get("reasoning_effort")
        thinking = params.get("thinking") or {}
        has_budget = thinking.get("type") == "enabled"
        if effort in ("none", "None") or not (effort or has_budget):
            return
        if not _rejects_thinking_budget(model):
            return

        for setting in ("temperature", "top_p", "top_k"):
            params.pop(setting, None)

        if has_budget:
            params["thinking"] = {**thinking, "type": "adaptive"}
            params["thinking"].pop("budget_tokens", None)

        route, separator, _ = model.partition("/")
        if separator and route not in _ANTHROPIC_ROUTES:
            return
        if not effort or llm_backend.BACKEND != "litellm":
            return

        del params["reasoning_effort"]
        params.setdefault("thinking", {"type": "adaptive"})
        params["output_config"] = {
            "effort": effort,
            **(params.get("output_config") or {}),
        }

    def _apply_anthropic_thinking_constraints(
        self, completion_params: dict, threshold: int, target: int
    ) -> None:
        """Set Anthropic thinking constraints on completion_params.

        Args:
            completion_params: Parameters to update in place.
            threshold: Minimum max_tokens required.
            target: max_tokens value applied when below threshold.
        """
        if not self._is_anthropic_model():
            return
        completion_params["temperature"] = 1
        completion_params.pop("top_p", None)
        if completion_params.get("max_tokens", 0) < threshold:
            completion_params["max_tokens"] = target

    def _accumulate_usage(self, call_usage: Optional[dict]) -> None:
        """Add one call's token counts into self.usage and notify the hook.

        Args:
            call_usage: Token counts for one call, or None to skip.
        """
        if call_usage is None:
            return
        add_usage(self.usage, call_usage)
        if self.usage_hook is not None:
            self.usage_hook(call_usage)

    def _record_usage(self, response: any) -> None:
        """Record token counts and finish metadata from one response.

        Args:
            response: A non-streaming completion response, or None.
        """
        if self.stream or response is None:
            return
        self._accumulate_usage(usage_from_response(response))
        choices = _field(response, "choices") or []
        self.last_finish_reason = (
            _field(choices[0], "finish_reason") if choices else None
        )
        self.last_response_model = _field(response, "model")

    def _track_streaming_usage(self, stream: any):
        """Yield stream chunks while recording the trailing usage chunk.

        Args:
            stream: The provider chunk stream.

        Yields:
            Each chunk that carries choices.
        """
        self.last_finish_reason = None
        self.last_response_model = None
        for chunk in stream:
            if self._note_stream_chunk(chunk):
                yield chunk

    async def _atrack_streaming_usage(self, stream: any):
        """Yield async stream chunks while recording the trailing usage chunk.

        Args:
            stream: The async chunk stream from the provider.

        Yields:
            Each chunk that carries choices.
        """
        self.last_finish_reason = None
        self.last_response_model = None
        async for chunk in stream:
            if self._note_stream_chunk(chunk):
                yield chunk

    def _note_stream_chunk(self, chunk: any) -> bool:
        """Record one chunk's finish reason, model, and usage.

        Args:
            chunk: A chunk from the provider stream.

        Returns:
            False for the usage-only trailing chunk, which is not
            forwarded.
        """
        choices = _field(chunk, "choices") or []
        if choices and _field(choices[0], "finish_reason"):
            self.last_finish_reason = _field(
                choices[0], "finish_reason"
            )
        self.last_response_model = (
            _field(chunk, "model") or self.last_response_model
        )
        if _field(chunk, "usage"):
            self._accumulate_usage(usage_from_response(chunk))
            if not choices:
                return False
        return True

    def _process_response(self, response: any):
        """Route a completion response to the matching output handler.

        Args:
            response: The completion response.

        Returns:
            Processed output, or None if the response is empty.
        """
        if not response:
            logger.error(
                "Received empty response from completion call"
            )
            return None

        # Streaming: hand back the generator, with usage recorded as it drains
        if self.stream:
            return self._track_streaming_usage(response)

        # Before the reasoning branch: reasoning models still emit tool_calls, which would be dropped.
        if self.tools_list_dictionary is not None and getattr(
            response.choices[0].message, "tool_calls", None
        ):
            return self.output_for_tools(response)

        if (
            self.reasoning_enabled
            or self.reasoning_effort is not None
            or self.thinking_tokens is not None
        ):
            return self.output_for_reasoning(response)

        if self.tools_list_dictionary is not None:
            return self.output_for_tools(response)
        if self.return_all is True:
            return response.model_dump()
        if "gemini" in self.model_name.lower():
            return gemini_output_img_handler(response)
        return response.choices[0].message.content

    def _raise_network_error(self, network_error: Exception):
        """Raise NetworkConnectionError with the original network error.

        Args:
            network_error: The low-level connectivity exception.

        Raises:
            NetworkConnectionError: Always, wrapping network_error.
        """
        error_msg = (
            f"Network error while connecting to '{self.model_name}': "
            f"{type(network_error).__name__}: {network_error}\n\n"
            "Check your connection, base_url, proxy and TLS settings, or\n"
            "consider a local model as a fallback:\n"
            "  model = LiteLLM(model_name='ollama/llama2')\n"
        )
        logger.error(error_msg)
        raise NetworkConnectionError(error_msg) from network_error

    @staticmethod
    def _network_errors() -> tuple:
        """Return the exception classes reported as NetworkConnectionError.

        Built only once a call has failed, so importing swarms does not
        load requests.

        Returns:
            Connection and timeout errors from image downloads, the
            standard library and the LLM backend.
        """
        from requests.exceptions import RequestException

        return (
            RequestException,
            ConnectionError,
            TimeoutError,
            llm_backend.APIConnectionError,
            llm_backend.Timeout,
        )

    def run(
        self,
        task: Optional[str] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        messages: Optional[List[dict]] = None,
        *args,
        **kwargs,
    ):
        """Run the model on a task, optionally with images.

        Args:
            task: Text prompt. Ignored when messages is set.
            img: Image path, URL, data URI, or base64 string.
            imgs: Additional images in the same formats.
            messages: Prebuilt OpenAI chat messages. When set, task is
                ignored.
            *args: A single dict is merged into completion parameters
                with highest priority.
            **kwargs: Runtime overrides of init parameters.

        Returns:
            Text content, a stream generator, tool-call data, the full
            response dict, or a Gemini image file path, depending on
            configuration.

        Raises:
            NetworkConnectionError: On connectivity failures.
        """
        self.last_request = None
        self.last_response = None
        try:
            completion_params = self._build_completion_params(
                task,
                img=img,
                imgs=imgs,
                runtime_args=args,
                runtime_kwargs=kwargs,
                messages=messages,
            )
            self.last_request = completion_params
            try:
                response = completion(**completion_params)
            except Exception as error:
                retry_params = self._swap_token_key_for(
                    error, completion_params
                )
                if retry_params is None:
                    raise
                logger.warning(
                    f"{self.model_name} rejected the output-token key, retrying: {error}"
                )
                self.last_request = retry_params
                response = completion(**retry_params)
            if not self.stream:
                self.last_response = response
            self._record_usage(response)
            return self._process_response(response)
        except self._network_errors() as network_error:
            self._raise_network_error(network_error)
        except Exception as error:
            logger.error(
                f"Unexpected error in LiteLLM run: {error} Traceback: {traceback.format_exc()}"
            )
            raise

    async def arun(
        self,
        task: Optional[str] = None,
        img: Optional[str] = None,
        imgs: Optional[List[str]] = None,
        messages: Optional[List[dict]] = None,
        *args,
        **kwargs,
    ):
        """Run the model asynchronously.

        Same arguments as run. When stream is True, returns an async
        generator of chunks instead of a sync generator.

        Args:
            task: Text prompt. Ignored when messages is set.
            img: Image path, URL, data URI, or base64 string.
            imgs: Additional images in the same formats.
            messages: Prebuilt OpenAI chat messages. When set, task is
                ignored.
            *args: A single dict is merged into completion parameters
                with highest priority.
            **kwargs: Runtime overrides of init parameters.

        Returns:
            The same values as run, or an async generator when streaming.

        Raises:
            NetworkConnectionError: On connectivity failures.
        """
        self.last_request = None
        self.last_response = None
        try:
            completion_params = self._build_completion_params(
                task,
                img=img,
                imgs=imgs,
                runtime_args=args,
                runtime_kwargs=kwargs,
                messages=messages,
            )
            self.last_request = completion_params
            try:
                response = await acompletion(**completion_params)
            except Exception as error:
                retry_params = self._swap_token_key_for(
                    error, completion_params
                )
                if retry_params is None:
                    raise
                logger.warning(
                    f"{self.model_name} rejected the output-token key, retrying: {error}"
                )
                self.last_request = retry_params
                response = await acompletion(**retry_params)
            if not self.stream:
                self.last_response = response
            self._record_usage(response)
            # An async stream needs an async generator around it.
            if self.stream and response:
                return self._atrack_streaming_usage(response)
            return self._process_response(response)
        except self._network_errors() as network_error:
            self._raise_network_error(network_error)
        except Exception as error:
            logger.error(
                f"Unexpected error in LiteLLM arun: {error} Traceback: {traceback.format_exc()}"
            )
            raise

    def __call__(self, task: str, *args, **kwargs):
        """Run a task by calling the instance.

        Args:
            task: The task to run.
            *args: Passed through to run.
            **kwargs: Passed through to run.

        Returns:
            The same value run returns.
        """
        return self.run(task, *args, **kwargs)

    def batched_run(self, tasks: List[str], batch_size: int = 10):
        """Run tasks in sequential batches of concurrent calls.

        Args:
            tasks: Prompts to process.
            batch_size: Concurrent tasks per batch. Defaults to 10.

        Returns:
            Responses in the same order as tasks.
        """
        from swarms.structs.execution_utils import run_concurrently

        return run_concurrently(
            self.run, tasks, max_workers=batch_size
        )
