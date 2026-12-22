"""
Run a Swarms agent on a local model served by Rapid-MLX on Apple Silicon.

Rapid-MLX serves MLX models behind an OpenAI-compatible API. Install it
(Python 3.12+) and start the server in its own terminal, since it runs in
the foreground:

    pip install rapid-mlx
    rapid-mlx serve qwen3.5-4b-4bit --port 8000

Then run this script from another terminal. The server needs no API key,
but LiteLLM expects a non-empty value.
"""

from swarms import Agent

agent = Agent(
    agent_name="Local-MLX-Agent",
    agent_description="Agent running on a local Rapid-MLX server",
    model_name="openai/qwen3.5-4b-4bit",
    llm_base_url="http://localhost:8000/v1",
    llm_api_key="not-needed",
    max_loops=1,
)

out = agent.run(
    "List three benefits of running language models locally on a Mac."
)

print(out)
