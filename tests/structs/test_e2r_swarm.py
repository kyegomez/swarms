from unittest.mock import Mock

from swarms import E2RSwarm


def agent(reply):
    return Mock(agent_name="w", **{"run.return_value": reply})


def test_run_stops_at_max_depth_and_retries_rejected_leaves():
    planner = agent('{"subtasks": [{"task": "a"}, {"task": "b"}]}')
    reviewer = agent('{"approved": false, "feedback": "redo"}')
    worker = agent("done")

    result = E2RSwarm([worker], planner, reviewer, 2, 1).run("root")

    tasks = [c.kwargs["task"] for c in worker.run.call_args_list]
    assert len(tasks) == 4 * 2
    assert sum("Feedback: redo" in t for t in tasks) == 4
    assert result.count("done") == 4
