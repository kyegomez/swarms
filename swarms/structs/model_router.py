import os
from functools import partial
from typing import Any

from pydantic import BaseModel, Field

from swarms.structs.conversation import Conversation
from swarms.structs.multi_agent_exec import copy_for_task
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.utils.any_to_str import any_to_str
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import (
    LiteLLM,
    add_usage,
    empty_usage,
)

model_recommendations = {
    "gpt-6.3-astra": {
        "description": "OpenAI's flagship model (1.05M context) for the hardest reasoning, complex coding, visual design, and multi-step research",
        "best_for": [
            "Complex reasoning",
            "Complex coding and architecture",
            "Multi-step research and agentic work",
        ],
        "provider": "openai",
    },
    "gpt-6.2-sol": {
        "description": "OpenAI's recommended everyday workhorse model (1.05M context) for coding, analysis, and agent workflows",
        "best_for": [
            "Everyday coding and debugging",
            "General reasoning and analysis",
            "Agentic workflows",
        ],
        "provider": "openai",
    },
    "gpt-6.1-terra": {
        "description": "OpenAI's fast, efficient model (1.05M context) built for visual reasoning and computer-use tasks",
        "best_for": [
            "Computer use and UI automation",
            "Visual reasoning",
            "Fast multimodal workflows",
        ],
        "provider": "openai",
    },
    "gpt-6-luna": {
        "description": "OpenAI's fastest, lowest-cost GPT-6 model (1.05M context) for everyday tasks and high-volume workloads",
        "best_for": [
            "Quick responses",
            "High-volume workloads",
            "Cost-sensitive everyday tasks",
        ],
        "provider": "openai",
    },
    "claude-fable-5-2": {
        "description": "Anthropic's flagship model (1M context) for the hardest reasoning, long-horizon agentic coding, and large refactors",
        "best_for": [
            "Hardest reasoning tasks",
            "Long-horizon agentic coding",
            "Large refactors",
        ],
        "provider": "anthropic",
    },
    "claude-opus-5-6": {
        "description": "Anthropic's recommended default frontier model (1M context) for deep analysis, research, technical writing, and complex code",
        "best_for": [
            "Research",
            "Complex analysis",
            "Technical writing",
            "Code generation",
        ],
        "provider": "anthropic",
    },
    "claude-sonnet-5-6": {
        "description": "Balanced Claude model (1M context) with strong everyday coding and agent tool-use skills at half the price of Opus",
        "best_for": [
            "Everyday coding",
            "Detailed analysis",
            "Agentic tool use",
        ],
        "provider": "anthropic",
    },
    "claude-haiku-5-5": {
        "description": "Fastest and cheapest Claude model (1M context) for simple, high-volume tasks",
        "best_for": [
            "Classification",
            "Summarization",
            "Simple queries",
        ],
        "provider": "anthropic",
    },
    "gemini/gemini-4-carbon": {
        "description": "Google's flagship Gemini 4 reasoning model for the heaviest reasoning, research, and long asynchronous tasks",
        "best_for": [
            "Deep reasoning",
            "Complex research",
            "Long asynchronous tasks",
        ],
        "provider": "gemini",
    },
    "gemini/gemini-4-neon": {
        "description": "Google's balanced Gemini 4 model for interactive software engineering, dense knowledge work, and multimodal analysis",
        "best_for": [
            "Interactive software engineering",
            "Dense knowledge work",
            "Multimodal analysis",
        ],
        "provider": "gemini",
    },
    "gemini/gemini-helium": {
        "description": "Google's fast everyday Gemini model (1M context) for multimodal work, parallel subagents, and computer use at low cost",
        "best_for": [
            "Multimodal tasks",
            "Parallel subagents and computer use",
            "Very long documents",
        ],
        "provider": "gemini",
    },
    "gemini/gemini-3.5-flash-lite": {
        "description": "Google's fastest and cheapest general model for high-volume, latency-sensitive workloads",
        "best_for": [
            "High-volume classification",
            "Fast extraction and summarization",
            "Ultra-low-cost workloads",
        ],
        "provider": "gemini",
    },
    "xai/grok-4.7": {
        "description": "xAI's flagship multimodal reasoning model (500K context) for complex analysis, coding, and research",
        "best_for": [
            "Complex analysis and reasoning",
            "Coding",
            "Research and synthesis",
        ],
        "provider": "xai",
    },
    "deepseek/deepseek-v4-pro": {
        "description": "DeepSeek's flagship reasoning model (1M context) for complex problem solving, mathematics, and deep analysis at low cost",
        "best_for": [
            "Complex problem solving",
            "Logical reasoning",
            "Mathematical analysis",
        ],
        "provider": "deepseek",
    },
    "deepseek/deepseek-flash": {
        "description": "DeepSeek's fast multimodal V4.1 Flash model (1M context) with parallel tool calling for coding agents and computer use at ultra-low cost",
        "best_for": [
            "Coding agents and terminal tasks",
            "Parallel tool use",
            "Ultra-low-cost high-volume work",
        ],
        "provider": "deepseek",
    },
    "groq/openai/gpt-oss-120b": {
        "description": "OpenAI's open-weight model served by Groq for ultra-fast, low-cost inference",
        "best_for": [
            "Low-latency responses",
            "Simple classification",
            "Cost-sensitive workloads",
        ],
        "provider": "groq",
    },
    "openrouter/minimax/minimax-m4": {
        "description": "MiniMax's flagship multimodal reasoning model (1M context) served through OpenRouter, built for complex software engineering and long-horizon agentic tasks",
        "best_for": [
            "Long-horizon agentic tasks",
            "Complex software engineering",
            "Very long documents",
        ],
        "provider": "openrouter",
    },
    "openrouter/z-ai/glm-5.4": {
        "description": "Z.ai's flagship native-vision GLM model (1M context) served through OpenRouter, built for software engineering, multimodal reasoning, and agent tasks",
        "best_for": [
            "Complex software engineering",
            "Long-horizon agent tasks",
            "Multimodal step-by-step reasoning",
        ],
        "provider": "openrouter",
    },
    "openrouter/moonshotai/kimi-k3.2-flash": {
        "description": "Moonshot AI's fast multimodal reasoning model (1M context) served through OpenRouter, built for high-volume coding, research, and agentic workflows",
        "best_for": [
            "High-volume coding assistance",
            "Multimodal research and browser automation",
            "Latency-sensitive agentic tasks",
        ],
        "provider": "openrouter",
    },
    "openrouter/qwen/qwen4-max": {
        "description": "Alibaba's flagship multimodal Qwen 4 model (1M context) served through OpenRouter, strong at reasoning, coding, and multilingual tasks",
        "best_for": [
            "Multilingual reasoning and writing",
            "Multimodal understanding",
            "General coding and analysis",
        ],
        "provider": "openrouter",
    },
}

providers = {
    "openai": "Primary provider for GPT-6 models",
    "anthropic": "Provider of Claude 5 models",
    "gemini": "Provider of Gemini 4 and Flash models",
    "xai": "Provider of Grok models",
    "deepseek": "Provider of DeepSeek V4 reasoning and Flash models",
    "groq": "High-performance low-latency inference provider",
    "openrouter": "Gateway to many providers' models, including MiniMax, Z.ai GLM, Moonshot Kimi, and Qwen",
}


class ModelOutput(BaseModel):
    model: str = Field(
        description=(
            "The model to be used for the task. It should be a key "
            "of Model Recommendations, exactly as written."
        )
    )
    rationale: str = Field(
        description=(
            "The rationale for the model selection. It should be a "
            "clear, concise, and detailed rationale for the model "
            "selection."
        )
    )


data = f"Providers: {any_to_str(providers)}\nModel Recommendations: {any_to_str(model_recommendations)}"

model_router_system_prompt = f"""
You are an expert model router responsible for recommending the optimal AI model for specific tasks.

Provider Considerations:
- OpenAI: Industry standard with consistent performance across GPT-6 tiers
- Anthropic: Known for safety, deep analysis, and strong agentic coding
- Google: Strong reasoning, long-context, and native multimodal support
- xAI: Strong reasoning and multimodal analysis with Grok
- DeepSeek: High reasoning and coding performance at low cost
- Groq: Optimized for ultra-fast, low-latency inference
- OpenRouter: Unified access to leading open-weight and third-party models

Data:
{data}

When Making Recommendations Consider:
1. Task requirements (complexity, creativity, technical needs)
2. Performance characteristics needed (speed, accuracy, reliability)
3. Special capabilities required (code generation, analysis, etc)
4. Cost and efficiency tradeoffs
5. Provider-specific strengths and limitations

Set model to a key of Model Recommendations, exactly as written.

Provide clear rationale for your model selection based on the specific task requirements. Output only the chosen model name and rationale, nothing else.
"""


class ModelRouter:
    """Selects the optimal AI model and rationale for a given task.

    Uses a structured-output model call to choose a model from the
    recommendations catalog and explain why, without executing the
    chosen model.

    Attributes:
        system_prompt: The system prompt for the model router.
        max_tokens: The maximum tokens for the router model output.
        temperature: The sampling temperature for the router model.
        verbose: Whether to print verbose output.
        output_type: Output format passed to history_output_formatter
            when return_model_name is False.
        return_model_name: When True, return only the chosen model
            name string; when False, return the formatted conversation
            output containing the chosen model and rationale.
    """

    def __init__(
        self,
        system_prompt: str = model_router_system_prompt,
        max_tokens: int = 4000,
        temperature: float | None = None,
        model_name: str = "claude-sonnet-5-6",
        verbose: bool = False,
        output_type: str | None = None,
        return_model_name: bool = True,
        *args,
        **kwargs,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.verbose = verbose
        self.output_type = output_type
        self.return_model_name = return_model_name

        self._usage = empty_usage()

        self.model_caller = LiteLLM(
            model_name=model_name,
            response_format=ModelOutput,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            usage_hook=partial(add_usage, self._usage),
        )

        self.conversation = Conversation()

        capture_init(self)

    def step(self, task: str) -> Any:
        """Select a model and rationale for a single task.

        Args:
            task: The task to route.

        Returns:
            The chosen model name string when return_model_name is
            True, otherwise the formatted router output containing
            only the chosen model name and rationale.
        """
        # Each call routes one task; the output holds only this choice
        self.conversation.clear()
        self.conversation.add(role="user", content=task)

        model_router_output = ModelOutput.model_validate_json(
            self.model_caller.run(task)
        )
        if model_router_output.model not in model_recommendations:
            raise ValueError(
                f"Router chose {model_router_output.model!r}, which is not "
                "one of the recommended models."
            )

        self.conversation.add(
            role="assistant",
            content=model_router_output.model_dump_json(),
        )

        if self.return_model_name:
            return model_router_output.model
        else:
            return history_output_formatter(
                self.conversation, self.output_type or "final"
            )

    @property
    def usage(self) -> dict[str, int]:
        """Provider token usage summed over every routing call.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens, and total_tokens.
        """
        return dict(self._usage)

    @trace_run(
        "ModelRouter.run",
        usage=lambda router: router.usage,
    )
    def run(self, task: str) -> Any:
        """Select a model and rationale for a task.

        Args:
            task: The task to route.

        Returns:
            Formatted router output containing only the chosen model
            name and rationale.

        Raises:
            RuntimeError: If model selection fails.
        """
        try:
            return self.step(task)
        except Exception as e:
            raise RuntimeError(f"Failed to run task: {e!s}") from e

    def batch_run(
        self,
        tasks: list[str],
        concurrent: bool = True,
    ) -> list[Any]:
        """Route multiple tasks sequentially or concurrently.

        Args:
            tasks: List of tasks to route.
            concurrent: Whether to route tasks concurrently using a
                thread pool. Defaults to True.

        Returns:
            List of routing outputs for each task, in input order.
        """
        if not tasks:
            return []

        try:
            if not concurrent:
                return [self.run(task) for task in tasks]

            with ContextThreadPoolExecutor(
                max_workers=os.cpu_count() or 1,
            ) as executor:
                return list(
                    executor.map(
                        lambda task: copy_for_task(self).run(task),
                        tasks,
                    )
                )
        except Exception as e:
            raise RuntimeError(f"Batch execution failed: {e}") from e

    def __call__(self, task: str) -> Any:
        """Route a task by calling the router instance directly.

        Args:
            task: Task to route.

        Returns:
            Formatted router output containing only the chosen model
            name and rationale.
        """
        return self.run(task)
