from swarms.utils.litellm_wrapper import LiteLLM

# Initialize the LiteLLM wrapper with reasoning support
llm = LiteLLM(
    model_name="gpt-6.3-astra",  # OpenAI reasoning model
    reasoning_effort="low",  # Keep reasoning effort low
    max_tokens=2000,
    stream=False,
)

# Example task that would benefit from reasoning
task = "Solve this step-by-step: A farmer has 17 sheep and all but 9 die. How many sheep does he have left?"

print("=== Running reasoning model ===")
response = llm.run(task)
print(response)
