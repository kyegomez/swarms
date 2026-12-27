import copy
import os
import threading
from typing import Any

from pydantic import BaseModel, Field

from swarms.structs.conversation import Conversation
from swarms.telemetry.otel import (
    ContextThreadPoolExecutor,
    capture_init,
    trace_run,
)
from swarms.utils.any_to_str import any_to_str
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_wrapper import LiteLLM, empty_usage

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
    "gemini-4-carbon": {
        "description": "Google's flagship Gemini 4 reasoning model for the heaviest reasoning, research, and long asynchronous tasks",
        "best_for": [
            "Deep reasoning",
            "Complex research",
            "Long asynchronous tasks",
        ],
        "provider": "gemini",
    },
    "gemini-4-neon": {
        "description": "Google's balanced Gemini 4 model for interactive software engineering, dense knowledge work, and multimodal analysis",
        "best_for": [
            "Interactive software engineering",
            "Dense knowledge work",
            "Multimodal analysis",
        ],
        "provider": "gemini",
    },
    "gemini-helium": {
        "description": "Google's fast everyday Gemini model (1M context) for multimodal work, parallel subagents, and computer use at low cost",
        "best_for": [
            "Multimodal tasks",
            "Parallel subagents and computer use",
            "Very long documents",
        ],
        "provider": "gemini",
    },
    "gemini-3.5-flash-lite": {
        "description": "Google's fastest and cheapest general model for high-volume, latency-sensitive workloads",
        "best_for": [
            "High-volume classification",
            "Fast extraction and summarization",
            "Ultra-low-cost workloads",
        ],
        "provider": "gemini",
    },
    "grok-4.7": {
        "description": "xAI's flagship multimodal reasoning model (500K context) for complex analysis, coding, and research",
        "best_for": [
            "Complex analysis and reasoning",
            "Coding",
            "Research and synthesis",
        ],
        "provider": "xai",
    },
    "deepseek-v4-pro": {
        "description": "DeepSeek's flagship reasoning model (1M context) for complex problem solving, mathematics, and deep analysis at low cost",
        "best_for": [
            "Complex problem solving",
            "Logical reasoning",
            "Mathematical analysis",
        ],
        "provider": "deepseek",
    },
    "deepseek-flash": {
        "description": "DeepSeek's fast multimodal V4.1 Flash model (1M context) with parallel tool calling for coding agents and computer use at ultra-low cost",
        "best_for": [
            "Coding agents and terminal tasks",
            "Parallel tool use",
            "Ultra-low-cost high-volume work",
        ],
        "provider": "deepseek",
    },
    "openai/gpt-oss-120b": {
        "description": "OpenAI's open-weight model served by Groq for ultra-fast, low-cost inference",
        "best_for": [
            "Low-latency responses",
            "Simple classification",
            "Cost-sensitive workloads",
        ],
        "provider": "groq",
    },
    "minimax/minimax-m4": {
        "description": "MiniMax's flagship multimodal reasoning model (1M context) served through OpenRouter, built for complex software engineering and long-horizon agentic tasks",
        "best_for": [
            "Long-horizon agentic tasks",
            "Complex software engineering",
            "Very long documents",
        ],
        "provider": "openrouter",
    },
    "z-ai/glm-5.4": {
        "description": "Z.ai's flagship native-vision GLM model (1M context) served through OpenRouter, built for software engineering, multimodal reasoning, and agent tasks",
        "best_for": [
            "Complex software engineering",
            "Long-horizon agent tasks",
            "Multimodal step-by-step reasoning",
        ],
        "provider": "openrouter",
    },
    "moonshotai/kimi-k3.2-flash": {
        "description": "Moonshot AI's fast multimodal reasoning model (1M context) served through OpenRouter, built for high-volume coding, research, and agentic workflows",
        "best_for": [
            "High-volume coding assistance",
            "Multimodal research and browser automation",
            "Latency-sensitive agentic tasks",
        ],
        "provider": "openrouter",
    },
    "qwen/qwen4-max": {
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
        description="The model to be used for the task. It should be a key of Model Recommendations and provider to that entry's provider, exactly as written."
    )
    rationale: str = Field(
        description="The rationale for the model selection. It should be a clear, concise, and detailed rationale for the model selection."
    )

    provider: str = Field(
        description="The provider of the model. It should be a key of Providers, exactly as written."
    )

    task: str = Field(
        description="The task to be executed for the model. It should be a clear, concise, and detailed task that the model can execute. It should only include details of the task, not the reasoning or the rationale, model, provider, or anything else. Do not include any other information in the task."
    )


data = f"Providers: {any_to_str(providers)}\nModel Recommendations: {any_to_str(model_recommendations)}"

model_router_system_prompt = f"""
You are an expect model router responsible for recommending the optimal AI model for specific tasks.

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

Set model to a key of Model Recommendations and provider to that entry's provider, exactly as written.

Provide clear rationale for your model selection based on the specific task requirements.
"""


class ModelRouter:
    """
    A router class that intelligently selects and executes AI models based on task requirements.

    The ModelRouter uses a function calling model to analyze tasks and recommend the optimal
    model and provider combination, then executes the task using the selected model.

    Attributes:
        system_prompt: str = The system prompt for the model router
        max_tokens: int = The maximum tokens for the model outputs
        temperature: float | None = The temperature for the model randomness
        model_name: str = The name of the model to be used for the task
        verbose: bool = Whether to print verbose output
        output_type: str = The type of output to be returned
        run_chosen_model: bool = Whether to run the chosen model
    """

    def __init__(
        self,
        system_prompt: str = model_router_system_prompt,
        max_tokens: int = 4000,
        temperature: float | None = None,
        model_name: str = "gpt-6.2-sol",
        verbose: bool = False,
        output_type: str = "final",
        run_chosen_model: bool = True,
        *args,
        **kwargs,
    ):
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.verbose = verbose
        self.output_type = output_type
        self.run_chosen_model = run_chosen_model

        self._usage = empty_usage()
        self._usage_lock = threading.Lock()

        self.model_caller = LiteLLM(
            model_name=model_name,
            response_format=ModelOutput,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            usage_hook=self._add_usage,
        )

        self.conversation = Conversation()

        capture_init(self)

    def step(self, task: str):
        """
        Run a single task through the model router.

        Args:
            task (str): The task to be executed

        Returns:
            str: The model's output for the task

        Raises:
            RuntimeError: If model selection or execution fails
        """
        # Add the user's task to the conversation
        self.conversation.add(role="user", content=task)

        model_router_output = ModelOutput.model_validate_json(
            self.model_caller.run(task)
        )

        # Add the model router output to the conversation
        self.conversation.add(
            role="assistant",
            content=model_router_output.model_dump_json(),
        )

        # Parse the model router output
        selected_model = model_router_output.model
        selected_provider = model_router_output.provider
        selected_task = model_router_output.task

        if self.run_chosen_model:
            chosen_model_output = self.call_model(
                provider=selected_provider,
                model=selected_model,
                task=selected_task,
                system_prompt=self.system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            self.conversation.add(
                role="assistant", content=chosen_model_output
            )

            output = history_output_formatter(
                self.conversation, self.output_type
            )
        else:
            output = selected_model

        return output

    def call_model(
        self,
        provider: str,
        model: str,
        task: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float | None = None,
    ):
        new_model = LiteLLM(
            model_name=f"{provider}/{model}",
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
            usage_hook=self._add_usage,
        )

        return new_model.run(task)

    def _add_usage(self, call_usage: dict) -> None:
        with self._usage_lock:
            for key in self._usage:
                self._usage[key] += call_usage.get(key, 0)

    @property
    def usage(self) -> dict[str, int]:
        """Provider token usage summed over every routed call.

        Includes both the routing model calls and any chosen model
        executions made by this router.

        Returns:
            A new dict with input_tokens, output_tokens, cached_tokens,
            reasoning_tokens, and total_tokens.
        """
        with self._usage_lock:
            return dict(self._usage)

    @trace_run(
        "ModelRouter.run",
        usage=lambda router: router.usage,
    )
    def run(self, task: str):
        """Route a task to the selected model and return its output.

        Args:
            task: The task to execute.

        Returns:
            The selected model's output for the task.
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
        """Run multiple tasks sequentially or concurrently.

        Args:
            tasks: List of tasks to execute.
            concurrent: Whether to execute tasks concurrently using a
                thread pool. Defaults to True.

        Returns:
            List of outputs for each task, in input order.
        """
        if not tasks:
            return []

        try:
            if not concurrent:
                return [self.run(task) for task in tasks]

            def run_isolated(task: str) -> Any:
                # One conversation per worker; _usage and _usage_lock stay shared.
                worker = copy.copy(self)
                worker.conversation = Conversation()
                return worker.run(task)

            with ContextThreadPoolExecutor(
                max_workers=os.cpu_count() or 1,
            ) as executor:
                return list(executor.map(run_isolated, tasks))
        except Exception as e:
            raise RuntimeError(f"Batch execution failed: {e}") from e

    def __call__(self, task: str):
        """
        Make the class callable to directly execute tasks.

        Args:
            task (str): Task to execute

        Returns:
            str: Model output
        """
        return self.run(task)
