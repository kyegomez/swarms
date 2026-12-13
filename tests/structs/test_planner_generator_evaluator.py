"""Retries reported by the PGE harness match the retries it actually ran."""

from types import SimpleNamespace

import pytest

from swarms.structs.planner_generator_evaluator import (
    EvaluationReport,
    PlannerGeneratorEvaluator,
)


@pytest.mark.parametrize("max_retries", [0, 2])
def test_failed_step_counts_only_executed_retries(
    tmp_path, monkeypatch, max_retries
):
    harness = PlannerGeneratorEvaluator(
        model_name="gpt-5.4",
        max_retries_per_step=max_retries,
        working_directory=str(tmp_path),
    )
    monkeypatch.setattr(
        harness, "_run_planner", lambda prompt: "plan"
    )
    monkeypatch.setattr(harness, "_extract_step_count", lambda p: 1)
    monkeypatch.setattr(harness, "_extract_thresholds", lambda p: {})
    monkeypatch.setattr(
        harness,
        "_negotiate_contract",
        lambda step_number: SimpleNamespace(to_dict=lambda: {}),
    )
    monkeypatch.setattr(
        harness, "_execute_step", lambda *a, **k: None
    )
    monkeypatch.setattr(
        harness,
        "_evaluate_step",
        lambda *a, **k: EvaluationReport(step_number=1, passed=False),
    )

    harness.run("write a haiku about rain")

    assert harness.last_result.total_retries == max_retries
    assert harness.last_result.step_logs[0]["retries"] == max_retries


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
