from swarms import Agent, aggregate


def test_aggregator_runs_on_opus_unless_a_model_is_named(monkeypatch):
    models = []

    def record_model(self, *args, **kwargs):
        models.append(self.model_name)
        return "answer"

    monkeypatch.setattr(Agent, "run", record_model)
    worker = Agent(agent_name="Worker", model_name="gpt-5.4")

    for options in ({}, {"aggregator_model_name": "gpt-5.4-mini"}):
        aggregate(workers=[worker], task="Question?", **options)

    assert models[1::2] == ["claude-opus-5-6", "gpt-5.4-mini"]
