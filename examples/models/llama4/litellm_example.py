from swarms.utils.litellm_wrapper import LiteLLM

model = LiteLLM(
    model_name="openrouter/meta-llama/llama-4-maverick",
    verbose=True,
)

print(model.run("What is your purpose in life?"))
