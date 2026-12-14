import os
import json
import csv
import threading
import time
from datetime import datetime
from unittest.mock import patch

import pytest

from swarms.structs.agent import Agent
from swarms.structs.spreadsheet_swarm import SpreadSheetSwarm


@pytest.fixture
def temp_workspace(tmp_path):
    """Create a temporary workspace directory for test isolation."""
    workspace = tmp_path / "test_workspace"
    workspace.mkdir()
    workspace_path = str(workspace)
    # Set environment variable for workspace_dir
    original_value = os.environ.get("WORKSPACE_DIR")
    os.environ["WORKSPACE_DIR"] = workspace_path
    yield workspace_path
    # Restore original value
    if original_value is None:
        os.environ.pop("WORKSPACE_DIR", None)
    else:
        os.environ["WORKSPACE_DIR"] = original_value


@pytest.fixture
def sample_csv_file(tmp_path):
    """Create a sample CSV file with agent configurations."""
    csv_path = tmp_path / "test_agents.csv"
    csv_content = [
        [
            "agent_name",
            "description",
            "system_prompt",
            "task",
            "model_name",
        ],
        [
            "agent_1",
            "First test agent",
            "You are a helpful assistant. Respond with exactly 'Task completed.'",
            "Say hello",
            "gpt-5.4",
        ],
        [
            "agent_2",
            "Second test agent",
            "You are a code reviewer. Respond with exactly 'Review done.'",
            "Review this: print('hello')",
            "gpt-5.4",
        ],
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_content)

    return str(csv_path)


def test_swarm_initialization_basic(temp_workspace):
    """Test basic swarm initialization with required parameters."""
    agent = Agent(
        agent_name="test_agent_1",
        system_prompt="You are a helpful assistant",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        name="Test Swarm",
        description="Test swarm description",
        agents=[agent],
    )

    assert swarm.name == "Test Swarm"
    assert swarm.description == "Test swarm description"
    assert len(swarm.agents) == 1
    assert swarm.max_loops == 1
    assert swarm.autosave is False
    assert swarm.tasks_completed == 0
    assert swarm.outputs == []


def test_swarm_initialization_multiple_agents(temp_workspace):
    """Test swarm initialization with multiple agents."""
    agents = [
        Agent(
            agent_name="agent_1",
            system_prompt="You are agent 1",
            model_name="gpt-5.4",
            max_loops=1,
        ),
        Agent(
            agent_name="agent_2",
            system_prompt="You are agent 2",
            model_name="gpt-5.4",
            max_loops=1,
        ),
    ]

    swarm = SpreadSheetSwarm(
        name="Multi Agent Swarm",
        agents=agents,
    )

    assert len(swarm.agents) == 2
    assert swarm.agents[0].agent_name == "agent_1"
    assert swarm.agents[1].agent_name == "agent_2"


def test_swarm_initialization_custom_max_loops(temp_workspace):
    """Test initialization with custom max_loops setting."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        name="Custom Loop Swarm",
        agents=[agent],
        max_loops=3,
    )

    assert swarm.max_loops == 3


def test_swarm_initialization_autosave_disabled(temp_workspace):
    """Test initialization with autosave disabled."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        autosave=False,
    )

    assert swarm.autosave is False


def test_swarm_save_file_path_generation(temp_workspace):
    """Test that save file path is correctly generated with workspace_dir."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    assert swarm.save_file_path is not None
    assert "spreadsheet_swarm_run_id_" in swarm.save_file_path
    assert swarm.save_file_path.startswith(temp_workspace)
    assert swarm.save_file_path.endswith(".csv")


def test_swarm_initialization_no_agents_raises_error():
    """Test that initialization without agents raises ValueError."""
    with pytest.raises(ValueError, match="No agents are provided"):
        SpreadSheetSwarm(agents=None)


def test_swarm_initialization_no_max_loops_raises_error():
    """Test that initialization without max_loops raises ValueError."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    with pytest.raises(ValueError, match="No max loops are provided"):
        SpreadSheetSwarm(agents=[agent], max_loops=None)


def test_track_output_single(temp_workspace):
    """Test tracking a single task output."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Test task", "Test result")

    assert swarm.tasks_completed == 1
    assert len(swarm.outputs) == 1
    assert swarm.outputs[0]["agent_name"] == "test_agent"
    assert swarm.outputs[0]["task"] == "Test task"
    assert swarm.outputs[0]["result"] == "Test result"
    assert "timestamp" in swarm.outputs[0]


def test_track_output_multiple(temp_workspace):
    """Test tracking multiple task outputs."""
    agents = [
        Agent(
            agent_name=f"agent_{i}",
            system_prompt="Test prompt",
            model_name="gpt-5.4",
            max_loops=1,
        )
        for i in range(1, 4)
    ]

    swarm = SpreadSheetSwarm(
        agents=agents,
    )

    for i in range(1, 4):
        swarm._track_output(f"agent_{i}", f"Task {i}", f"Result {i}")

    assert swarm.tasks_completed == 3
    assert len(swarm.outputs) == 3

    for i, output in enumerate(swarm.outputs, 1):
        assert output["agent_name"] == f"agent_{i}"
        assert output["task"] == f"Task {i}"
        assert output["result"] == f"Result {i}"


def test_track_output_increments_counter(temp_workspace):
    """Test that tasks_completed counter increments correctly."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    initial_count = swarm.tasks_completed
    swarm._track_output("test_agent", "Task 1", "Result 1")
    assert swarm.tasks_completed == initial_count + 1

    swarm._track_output("test_agent", "Task 2", "Result 2")
    assert swarm.tasks_completed == initial_count + 2


def _conversation_agents():
    return [
        Agent(agent_name=name, model_name="gpt-5.4", max_loops=1)
        for name in ("Analyst-A", "Analyst-B")
    ]


def _turns(swarm):
    return [
        (message["role"], message["content"])
        for message in swarm.conversation.conversation_history
    ]


def test_run_records_the_task_and_each_reply(temp_workspace):
    """A run's conversation holds the task and every agent's reply."""
    swarm = SpreadSheetSwarm(
        agents=_conversation_agents(), autosave=False
    )
    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["reply A", "reply B"],
    ):
        summary = swarm.run("Summarise the market")

    assert _turns(swarm) == [
        ("User", "Summarise the market"),
        ("Analyst-A", "reply A"),
        ("Analyst-B", "reply B"),
    ]
    assert [o["result"] for o in summary["outputs"]] == [
        "reply A",
        "reply B",
    ]


def test_each_run_starts_a_fresh_conversation(temp_workspace):
    """A second run's conversation does not carry the first run's turns."""
    swarm = SpreadSheetSwarm(
        agents=_conversation_agents(), autosave=False
    )
    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        side_effect=[
            ["first A", "first B"],
            ["second A", "second B"],
        ],
    ):
        swarm.run("First task")
        swarm.run("Second task")

    assert _turns(swarm) == [
        ("User", "Second task"),
        ("Analyst-A", "second A"),
        ("Analyst-B", "second B"),
    ]


def test_run_from_config_records_each_agents_task(temp_workspace):
    """In config mode, each agent's own task is recorded with its name."""
    swarm = SpreadSheetSwarm(
        agents=_conversation_agents(), autosave=False
    )
    swarm.agent_tasks = {"Analyst-A": "task a", "Analyst-B": "task b"}
    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["reply A", "reply B"],
    ):
        swarm.run()

    history = swarm.conversation.conversation_history
    assert _turns(swarm) == [
        ("User", "task a"),
        ("User", "task b"),
        ("Analyst-A", "reply A"),
        ("Analyst-B", "reply B"),
    ]
    assert [m.get("metadata") for m in history[:2]] == [
        {"agent_name": "Analyst-A"},
        {"agent_name": "Analyst-B"},
    ]


def test_run_from_config_rejects_rows_that_share_an_agent_name(
    tmp_path, temp_workspace
):
    csv_path = tmp_path / "agents.csv"
    csv_path.write_text(
        "agent_name,system_prompt,task\n"
        "Analyst,p,Analyse AAPL\n"
        "Analyst,p,Analyse MSFT\n"
        "Writer,p,Write a summary\n"
    )
    swarm = SpreadSheetSwarm(load_path=str(csv_path))
    swarm.load_from_csv()

    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks"
    ) as run_pairs:
        with pytest.raises(ValueError, match="Analyst"):
            swarm.run()

    run_pairs.assert_not_called()


def test_load_from_csv_basic(sample_csv_file, temp_workspace):
    """Test loading agents from a CSV file."""
    # Initialize with empty agents list, will be populated from CSV
    agent = Agent(
        agent_name="placeholder",
        system_prompt="placeholder",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        load_path=sample_csv_file,
    )

    swarm._load_from_csv()

    # Should have loaded 2 agents from CSV plus the initial placeholder
    assert len(swarm.agents) == 3
    assert len(swarm.agent_tasks) == 2
    assert "agent_1" in swarm.agent_tasks
    assert "agent_2" in swarm.agent_tasks
    assert swarm.agent_tasks["agent_1"] == "Say hello"
    assert (
        swarm.agent_tasks["agent_2"] == "Review this: print('hello')"
    )


def test_load_from_csv_creates_agents(
    sample_csv_file, temp_workspace
):
    """Test that CSV loading creates proper Agent objects."""
    agent = Agent(
        agent_name="placeholder",
        system_prompt="placeholder",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        load_path=sample_csv_file,
    )

    swarm._load_from_csv()

    # Verify the loaded agents are proper Agent instances
    for agent in swarm.agents[1:]:  # Skip placeholder
        assert isinstance(agent, Agent)
        assert hasattr(agent, "agent_name")
        assert hasattr(agent, "system_prompt")


def test_load_path_alone_loads_every_row_with_numeric_max_loops(
    tmp_path, temp_workspace
):
    """A CSV-only swarm loads each row, reading max_loops as a number or "auto"."""
    csv_path = tmp_path / "agents.csv"
    csv_path.write_text(
        "agent_name,description,system_prompt,task,max_loops\n"
        "a1,d,p,t1,2\n"
        "a2,d,p,t2,auto\n"
    )
    swarm = SpreadSheetSwarm(load_path=str(csv_path))
    swarm.load_from_csv()
    assert [a.max_loops for a in swarm.agents] == [2, "auto"]


def test_csv_rows_take_agent_loader_columns_and_agent_defaults(
    tmp_path, temp_workspace
):
    """A CSV row reads any AgentLoader column and leaves the rest at the Agent defaults."""
    csv_path = tmp_path / "agents.csv"
    csv_path.write_text(
        "agent_name,description,system_prompt,task,temperature\n"
        "a1,d,p,t1,0.2\n"
    )
    swarm = SpreadSheetSwarm(load_path=str(csv_path))
    swarm.load_from_csv()
    loaded = swarm.agents[0]
    assert (loaded.model_name, loaded.temperature) == (
        Agent(agent_name="default").model_name,
        0.2,
    )
    assert swarm.agent_tasks == {"a1": "t1"}


def test_load_from_nonexistent_csv(temp_workspace):
    """Test loading from non-existent CSV file."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        load_path="nonexistent_file.csv",
    )

    # Error is caught and logged, not raised
    swarm._load_from_csv()
    # Should still have the original agent
    assert len(swarm.agents) == 1


def test_save_to_csv_creates_file(temp_workspace):
    """Test that saving to CSV creates the output file."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Test task", "Test result")
    swarm._save_to_csv()

    assert os.path.exists(swarm.save_file_path)


def test_save_to_csv_headers(temp_workspace):
    """Test that CSV file includes proper headers."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Test task", "Test result")
    swarm._save_to_csv()

    with open(swarm.save_file_path, "r") as f:
        reader = csv.reader(f)
        headers = next(reader)
        assert headers == [
            "Run ID",
            "Agent Name",
            "Task",
            "Result",
            "Timestamp",
        ]


def test_save_to_csv_data(temp_workspace):
    """Test that CSV file includes the tracked output data."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Test task", "Test result")
    swarm._save_to_csv()

    with open(swarm.save_file_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

        assert len(rows) == 1
        assert rows[0]["Agent Name"] == "test_agent"
        assert rows[0]["Task"] == "Test task"
        assert rows[0]["Result"] == "Test result"


def test_save_to_csv_appends(temp_workspace):
    """Test that multiple saves append to the same CSV file.

    Note: _save_to_csv() saves ALL outputs in swarm.outputs each time,
    so calling it twice will result in duplicates. This tests the actual behavior.
    """
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Task 1", "Result 1")
    swarm._save_to_csv()

    swarm._track_output("test_agent", "Task 2", "Result 2")
    swarm._save_to_csv()

    # After first save: Task 1 (1 row)
    # After second save: Task 1 + Task 2 (2 more rows)
    # Total: 3 rows (Task 1 appears twice, Task 2 appears once)
    with open(swarm.save_file_path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) == 3

        # Verify the data
        assert rows[0]["Task"] == "Task 1"
        assert rows[1]["Task"] == "Task 1"
        assert rows[2]["Task"] == "Task 2"


def test_save_to_csv_writes_non_ascii_results(temp_workspace):
    """A result with non-ASCII text is saved as UTF-8 and reads back as written."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(agents=[agent])

    swarm._track_output("test_agent", "总结任务", "完成 ✅ 你好世界")
    swarm._save_to_csv()

    with open(
        swarm.save_file_path, newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["Task"] == "总结任务"
    assert rows[0]["Result"] == "完成 ✅ 你好世界"


def test_export_to_json_structure(temp_workspace):
    """Test that JSON export contains expected structure."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        name="JSON Test Swarm",
        description="Testing JSON export",
        agents=[agent],
    )

    swarm._track_output("test_agent", "Test task", "Test result")
    json_output = swarm.export_to_json()
    data = json.loads(json_output)

    assert "run_id" in data
    assert "name" in data
    assert "description" in data
    assert "tasks_completed" in data
    assert "number_of_agents" in data
    assert "outputs" in data

    assert data["name"] == "JSON Test Swarm"
    assert data["description"] == "Testing JSON export"
    assert data["tasks_completed"] == 1
    assert data["number_of_agents"] == 1


def test_export_to_json_outputs(temp_workspace):
    """Test that JSON export includes all tracked outputs."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    swarm._track_output("test_agent", "Task 1", "Result 1")
    swarm._track_output("test_agent", "Task 2", "Result 2")

    json_output = swarm.export_to_json()
    data = json.loads(json_output)

    assert len(data["outputs"]) == 2
    assert data["outputs"][0]["agent_name"] == "test_agent"
    assert data["outputs"][0]["task"] == "Task 1"
    assert data["outputs"][1]["task"] == "Task 2"


def test_export_to_json_valid_format(temp_workspace):
    """Test that JSON export is valid JSON."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    json_output = swarm.export_to_json()
    data = json.loads(json_output)
    assert isinstance(data, dict)


def test_export_empty_swarm_to_json(temp_workspace):
    """Test JSON export with no completed tasks."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
    )

    json_output = swarm.export_to_json()
    data = json.loads(json_output)

    assert data["tasks_completed"] == 0
    assert data["outputs"] == []
    assert data["number_of_agents"] == 1


def test_reliability_check_passes(temp_workspace):
    """Test that reliability check passes with valid configuration."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        max_loops=1,
    )

    assert swarm is not None


def test_reliability_check_verbose(temp_workspace):
    """Test verbose mode during initialization."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )

    swarm = SpreadSheetSwarm(
        agents=[agent],
        verbose=True,
    )

    assert swarm.verbose is True


class RecordingAgent(Agent):
    def __init__(self, name, registry):
        self.agent_name = name
        self.registry = registry
        self.short_memory = []
        self.concurrent_peak = 0
        self._live = 0
        self._lock = threading.Lock()

    def reset(self):
        self.short_memory = []

    def run(self, task=None, *args, **kwargs):
        with self._lock:
            self._live += 1
            self.concurrent_peak = max(
                self.concurrent_peak, self._live
            )
        self.short_memory.append(task)
        time.sleep(0.02)
        self.registry.append(
            (self.agent_name, list(self.short_memory))
        )
        with self._lock:
            self._live -= 1
        return f"{self.agent_name}:{task}"


def _recording_swarm(names, max_loops, temp_workspace):
    registry = []
    agents = [RecordingAgent(name, registry) for name in names]
    swarm = SpreadSheetSwarm(
        agents=agents,
        max_loops=max_loops,
        autosave_on=False,
    )
    return swarm, agents, registry


def test_no_agent_is_run_by_two_threads_at_once(temp_workspace):
    swarm, agents, _ = _recording_swarm(
        ["a", "b", "c"], 3, temp_workspace
    )

    swarm._run_tasks("shared task")

    assert [agent.concurrent_peak for agent in agents] == [1, 1, 1]


def test_each_loop_starts_from_a_fresh_memory(temp_workspace):
    swarm, agents, registry = _recording_swarm(
        ["a"], 3, temp_workspace
    )

    swarm._run_tasks("shared task")

    assert [memory for _, memory in registry] == [
        ["shared task"],
        ["shared task"],
        ["shared task"],
    ]


def test_every_agent_runs_once_per_loop(temp_workspace):
    swarm, agents, registry = _recording_swarm(
        ["a", "b", "c"], 2, temp_workspace
    )

    swarm._run_tasks("shared task")

    names = sorted(name for name, _ in registry)
    assert names == ["a", "a", "b", "b", "c", "c"]
    assert swarm.tasks_completed == 6


def test_each_output_is_tracked_against_its_own_agent(temp_workspace):
    swarm, agents, _ = _recording_swarm(["a", "b"], 2, temp_workspace)

    swarm._run_tasks("shared task")

    pairs = sorted(
        (output["agent_name"], output["result"])
        for output in swarm.outputs
    )
    assert pairs == [
        ("a", "a:shared task"),
        ("a", "a:shared task"),
        ("b", "b:shared task"),
        ("b", "b:shared task"),
    ]


def test_a_single_loop_still_runs_every_agent_concurrently(
    temp_workspace,
):
    swarm, agents, registry = _recording_swarm(
        ["a", "b", "c"], 1, temp_workspace
    )

    swarm._run_tasks("shared task")

    assert sorted(name for name, _ in registry) == ["a", "b", "c"]
    assert swarm.tasks_completed == 3


def _recording_config_swarm(agent_tasks, max_loops, temp_workspace):
    registry = []
    agents = [RecordingAgent(name, registry) for name in agent_tasks]
    swarm = SpreadSheetSwarm(
        agents=agents,
        max_loops=max_loops,
        autosave=False,
    )
    swarm.agent_tasks = dict(agent_tasks)
    return swarm, agents, registry


def test_run_from_config_never_runs_an_agent_in_two_threads(
    temp_workspace,
):
    swarm, agents, _ = _recording_config_swarm(
        {"a": "task a", "b": "task b", "c": "task c"},
        3,
        temp_workspace,
    )

    swarm.run_from_config()

    assert [agent.concurrent_peak for agent in agents] == [1, 1, 1]


def test_run_from_config_starts_each_loop_from_a_fresh_memory(
    temp_workspace,
):
    swarm, _, registry = _recording_config_swarm(
        {"a": "task a"}, 3, temp_workspace
    )

    swarm.run_from_config()

    assert [memory for _, memory in registry] == [
        ["task a"],
        ["task a"],
        ["task a"],
    ]


def test_run_from_config_runs_every_agent_once_per_loop(
    temp_workspace,
):
    swarm, _, registry = _recording_config_swarm(
        {"a": "task a", "b": "task b", "c": "task c"},
        2,
        temp_workspace,
    )

    swarm.run_from_config()

    assert sorted(name for name, _ in registry) == [
        "a",
        "a",
        "b",
        "b",
        "c",
        "c",
    ]
    assert swarm.tasks_completed == 6


def test_run_from_config_tracks_each_result_against_its_own_task(
    temp_workspace,
):
    swarm, _, _ = _recording_config_swarm(
        {"a": "task a", "b": "task b"}, 2, temp_workspace
    )

    swarm.run_from_config()

    triples = sorted(
        (output["agent_name"], output["task"], output["result"])
        for output in swarm.outputs
    )
    assert triples == [
        ("a", "task a", "a:task a"),
        ("a", "task a", "a:task a"),
        ("b", "task b", "b:task b"),
        ("b", "task b", "b:task b"),
    ]


def test_run_from_config_skips_agents_with_no_configured_task(
    temp_workspace,
):
    registry = []
    agents = [RecordingAgent(name, registry) for name in ("a", "b")]
    swarm = SpreadSheetSwarm(
        agents=agents,
        max_loops=2,
        autosave=False,
    )
    swarm.agent_tasks = {"b": "task b"}

    swarm.run_from_config()

    assert [name for name, _ in registry] == ["b", "b"]
    assert swarm.tasks_completed == 2
    assert {output["agent_name"] for output in swarm.outputs} == {"b"}
    assert [
        (output["agent_name"], output["task"])
        for output in swarm.outputs
    ] == [("b", "task b"), ("b", "task b")]


def test_track_output_timestamps_generated_at_call_time(
    temp_workspace,
):
    """Test A: Output timestamps are generated dynamically at call time."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )
    swarm = SpreadSheetSwarm(agents=[agent])

    times = [
        "2026-09-01T12:00:00.000000",
        "2026-09-01T12:00:05.000000",
    ]
    with patch(
        "swarms.structs.spreadsheet_swarm._now", side_effect=times
    ):
        swarm._track_output("test_agent", "Task 1", "Result 1")
        swarm._track_output("test_agent", "Task 2", "Result 2")

    t1 = swarm.outputs[0]["timestamp"]
    t2 = swarm.outputs[1]["timestamp"]

    assert t1 == "2026-09-01T12:00:00.000000"
    assert t2 == "2026-09-01T12:00:05.000000"
    assert t1 != t2
    assert datetime.fromisoformat(t1) < datetime.fromisoformat(t2)


def test_separate_runs_get_separate_start_times(temp_workspace):
    """Test B: Separate swarm runs receive distinct start times."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )
    swarm = SpreadSheetSwarm(agents=[agent], autosave=False)

    times = [
        # Run 1: start, output, end
        "2026-09-01T10:00:00.000000",
        "2026-09-01T10:00:01.000000",
        "2026-09-01T10:00:02.000000",
        # Run 2: start, output, end
        "2026-09-01T11:00:00.000000",
        "2026-09-01T11:00:01.000000",
        "2026-09-01T11:00:02.000000",
    ]

    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["ok"],
    ):
        with patch(
            "swarms.structs.spreadsheet_swarm._now", side_effect=times
        ):
            run1 = swarm.run("task 1")
            run2 = swarm.run("task 2")

    assert run1["start_time"] == "2026-09-01T10:00:00.000000"
    assert run2["start_time"] == "2026-09-01T11:00:00.000000"
    assert run1["start_time"] != run2["start_time"]


def test_end_time_occurs_after_start_time(temp_workspace):
    """Test C: Swarm run end_time is greater than start_time when work completes."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )
    swarm = SpreadSheetSwarm(agents=[agent], autosave=False)

    times = [
        "2026-09-01T12:00:00.000000",  # start_time
        "2026-09-01T12:00:02.000000",  # output timestamp
        "2026-09-01T12:00:05.000000",  # end_time
    ]

    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["done"],
    ):
        with patch(
            "swarms.structs.spreadsheet_swarm._now", side_effect=times
        ):
            summary = swarm.run("test task")

    start_dt = datetime.fromisoformat(summary["start_time"])
    end_dt = datetime.fromisoformat(summary["end_time"])

    assert end_dt > start_dt
    assert (end_dt - start_dt).total_seconds() == 5.0


def test_output_timestamp_persisted_to_csv(temp_workspace):
    """Test D: Output timestamp is correctly saved to CSV and matches tracked output."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )
    swarm = SpreadSheetSwarm(agents=[agent])

    expected_timestamp = "2026-09-01T15:30:45.123456"
    with patch(
        "swarms.structs.spreadsheet_swarm._now",
        return_value=expected_timestamp,
    ):
        swarm._track_output("test_agent", "CSV task", "CSV result")
        swarm._save_to_csv()

    assert swarm.outputs[0]["timestamp"] == expected_timestamp

    with open(swarm.save_file_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["Timestamp"] == expected_timestamp


def test_multiple_outputs_have_independent_timestamps(temp_workspace):
    """Test E: Multiple outputs tracked over time do not share an import-time timestamp."""
    agent = Agent(
        agent_name="test_agent",
        system_prompt="Test prompt",
        model_name="gpt-5.4",
        max_loops=1,
    )
    swarm = SpreadSheetSwarm(agents=[agent])

    stamps = [
        "2026-09-01T10:00:00",
        "2026-09-01T10:05:00",
        "2026-09-01T10:10:00",
    ]
    with patch(
        "swarms.structs.spreadsheet_swarm._now", side_effect=stamps
    ):
        for i in range(3):
            swarm._track_output(
                "test_agent", f"Task {i}", f"Result {i}"
            )

    recorded_stamps = [
        output["timestamp"] for output in swarm.outputs
    ]
    assert recorded_stamps == stamps
    assert len(set(recorded_stamps)) == 3


def test_a_second_run_reports_only_its_own_outputs(temp_workspace):
    """Both summaries listed both tasks: one list, appended to forever."""
    swarm, _, _ = _recording_swarm(["a", "b"], 1, temp_workspace)

    first = swarm.run("summarise Q3")
    second = swarm.run("draft the email")

    assert second["tasks_completed"] == 2
    assert [output["task"] for output in second["outputs"]] == [
        "draft the email",
        "draft the email",
    ]
    assert [output["task"] for output in first["outputs"]] == [
        "summarise Q3",
        "summarise Q3",
    ]


def test_a_second_run_from_config_reports_only_its_own_outputs(
    temp_workspace,
):
    swarm, _, _ = _recording_config_swarm(
        {"a": "task a"}, 1, temp_workspace
    )

    swarm.run_from_config()
    second = swarm.run_from_config()

    assert second["tasks_completed"] == 1
    assert len(second["outputs"]) == 1


def test_each_run_gets_its_own_run_id(temp_workspace):
    swarm = SpreadSheetSwarm(
        agents=_conversation_agents(), autosave=True
    )
    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["reply A", "reply B"],
    ):
        first = swarm.run("first task")["run_id"]
        second = swarm.run("second task")["run_id"]

    assert first != second
    with open(swarm.save_file_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["Run ID"] for row in rows] == [first] * 2 + [
        second
    ] * 2
    for run_id in (first, second):
        path = os.path.join(
            swarm.workspace.dir, f"{run_id}-metadata.json"
        )
        with open(path) as f:
            assert json.load(f)["run_id"] == run_id


def test_a_failed_agent_is_recorded_as_an_error(temp_workspace):
    swarm = SpreadSheetSwarm(
        agents=_conversation_agents(), autosave=True
    )
    with patch(
        "swarms.structs.spreadsheet_swarm.run_agents_with_different_tasks",
        return_value=["reply A", RuntimeError("provider 500")],
    ):
        summary = swarm.run("Summarise the market")

    assert summary["tasks_completed"] == 1
    assert [o["result"] for o in summary["outputs"]] == [
        "reply A",
        "Error: provider 500",
    ]
    assert _turns(swarm)[-1] == ("Analyst-B", "Error: provider 500")
    path = os.path.join(
        swarm.workspace.dir, f"{summary['run_id']}-metadata.json"
    )
    with open(path) as f:
        assert json.load(f)["tasks_completed"] == 1
