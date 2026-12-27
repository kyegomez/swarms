"""GraphWorkflow composition and parallelism (PRs #1620, #1623, #1605).

- add_node accepts a GraphWorkflow, which becomes one node in the outer one.
- max_parallel_nodes caps how many nodes execute concurrently.
- validate(raise_on_error=True) fails fast on cycles, orphans, and missing
  entry/end points before anything runs.
"""

from swarms import Agent, Edge, GraphWorkflow

# Inner workflow becomes a single node in the outer one
inner = GraphWorkflow(name="research")
inner.add_node(
    Agent(agent_name="Researcher", model_name="gpt-5.4", max_loops=1)
)
inner.set_entry_points(["Researcher"])
inner.set_end_points(["Researcher"])

outer = GraphWorkflow(
    max_parallel_nodes=4
)  # at most 4 nodes run at once
outer.add_node(inner)  # nested subgraph node
outer.add_node(
    Agent(agent_name="Writer", model_name="gpt-5.4", max_loops=1)
)
outer.add_edge(Edge(source="research", target="Writer"))
outer.set_entry_points(["research"])
outer.set_end_points(["Writer"])

# Fail fast on cycles, orphans, missing entry points
outer.validate(raise_on_error=True)

result = outer.run(task="Write a brief on AI chips.")
print(result)
