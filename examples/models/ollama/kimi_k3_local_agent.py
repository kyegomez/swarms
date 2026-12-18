"""
Run Kimi K3 through the local Ollama client using cloud inference.

Unlike a fully local model, ``kimi-k3:cloud`` sends inference requests to
Ollama's cloud service. Internet access and an Ollama account are required;
usage limits or charges may apply. Do not use this example for offline
inference. See https://docs.ollama.com/cloud for details.

Sign in to Ollama and run the model first:
    ollama run kimi-k3:cloud

Then run:
    uv run examples/models/ollama/kimi_k3_local_agent.py
"""

from swarms import Agent

agent = Agent(
    agent_name="Research-Agent",
    agent_description="A concise research and analysis assistant",
    system_prompt=(
        "You are a sharp research analyst. Answer clearly, cite the key "
        "trade-offs, and state any assumptions you make."
    ),
    model_name="ollama/kimi-k3:cloud",  # cloud inference via Ollama
    max_loops=1,
    reasoning_effort="low",
)

result = agent.run(
    task="Explain the trade-offs between vector databases and keyword search for RAG."
)

print(result)
