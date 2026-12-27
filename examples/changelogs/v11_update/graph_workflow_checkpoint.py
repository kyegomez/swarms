from swarms import Agent, GraphWorkflow

researcher = Agent(agent_name="Researcher", model_name="gpt-5.4")
writer = Agent(agent_name="Writer", model_name="gpt-5.4")

wf = GraphWorkflow(checkpoint_dir="./checkpoints")
wf.add_nodes([researcher, writer])
wf.add_edge(researcher, writer)

task = "Write a short report on solid-state batteries"

# Each finished layer is saved. If the run is interrupted, running the
# same task again loads the finished layers and continues from there.
print(wf.run(task))

wf.clear_checkpoints(task)
