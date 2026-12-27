from swarms import Agent, GraphWorkflow

analyst = Agent(agent_name="Analyst", model_name="gpt-5.4")
writer = Agent(agent_name="Writer", model_name="claude-sonnet-4-6")

# Build workflow
wf = GraphWorkflow()
wf.add_nodes([analyst, writer])
wf.add_edge(analyst, writer)

# Save topology to JSON
wf.save("my_workflow.json")

# Later: reconstruct from JSON. The file names its agents, so pass them in.
wf2 = GraphWorkflow.load(
    "my_workflow.json",
    agent_registry={"Analyst": analyst, "Writer": writer},
)
print(wf2.run("Analyze Q3 earnings and write a summary"))
