from swarms import Agent, GraphWorkflow

if __name__ == "__main__":
    # Two agents work on the task in parallel
    optimist = Agent(
        agent_name="Optimist",
        system_prompt="Argue for the upside of the task's proposal.",
        model_name="gpt-5.4-mini",
        max_loops=1,
    )
    skeptic = Agent(
        agent_name="Skeptic",
        system_prompt="Argue for the risks of the task's proposal.",
        model_name="gpt-5.4-mini",
        max_loops=1,
    )

    # A third agent receives both outputs and merges them
    summarizer = Agent(
        agent_name="Summarizer",
        system_prompt="Weigh both arguments and give a recommendation.",
        model_name="gpt-5.4-mini",
        max_loops=1,
    )

    wf_graph = GraphWorkflow()
    for agent in [optimist, skeptic, summarizer]:
        wf_graph.add_node(agent)

    wf_graph.add_edge(optimist, summarizer)
    wf_graph.add_edge(skeptic, summarizer)

    wf_graph.set_entry_points(["Optimist", "Skeptic"])
    wf_graph.set_end_points(["Summarizer"])

    # Text view of the graph; needs no Graphviz
    print(wf_graph.visualize_simple())

    results = wf_graph.run(
        "Should a small team rewrite its backend in Rust?"
    )
    print("Execution results:", results)
