from swarms import Agent


def _agent(name, input_tokens, output_tokens):
    agent = Agent(
        agent_name=name,
        model_name="gpt-5.4-mini",
        max_loops=1,
        print_on=False,
    )
    agent._usage.update(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    return agent


def test_usage_includes_sub_agents_once():
    parent = _agent("Parent", 10, 5)
    helper = _agent("Helper", 3, 2)
    grandchild = _agent("Grandchild", 1, 1)
    helper.sub_agents = {"g": {"agent": grandchild}}
    # The same sub-agent listed twice is still counted once.
    parent.sub_agents = {"h": {"agent": helper}, "h2": {"agent": helper}}

    usage = parent.usage

    assert usage["input_tokens"] == 14
    assert usage["output_tokens"] == 8
    assert usage["total_tokens"] == 22
    assert helper.usage["total_tokens"] == 7


def test_usage_without_sub_agents_is_unchanged():
    agent = _agent("Solo", 4, 4)

    assert agent.usage["total_tokens"] == 8
