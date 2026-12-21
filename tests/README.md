# Swarms Test Suite

This directory contains comprehensive tests for the Swarms framework, covering all major components including agents, workflows, tools, utilities, and more.

## 📁 Directory Structure

### Core Test Files
- **`test___init__.py`** - Package initialization tests
- **`conftest.py`** - Shared pytest setup and telemetry controls

### Test Categories

#### 🏗️ Structure Tests (`/structs/`)
Tests for Swarms structural components and workflows:

- `test_agent.py` - Core Agent class functionality
- `test_agent_rearrange.py` - Agent rearrangement capabilities
- `test_auto_swarms_builder.py` - Automated swarm construction
- `test_concurrent_workflow.py` - Concurrent workflow execution
- `test_conversation.py` - Conversation management
- `test_forest_swarm.py` - Forest swarm architecture
- `test_groupchat.py` - Group chat functionality
- `test_majority_voting.py` - Majority voting mechanisms
- `test_moa.py` - Mixture of Agents (MoA) testing
- `test_round_robin_swarm.py` - Round-robin swarm scheduling
- `test_sequential_workflow.py` - Sequential workflow execution
- `test_spreadsheet.py` - Spreadsheet swarm functionality
- `test_swarm_architectures.py` - Various swarm architectures

#### 🔧 Tools Tests (`/tools/`)
Tests for tool integration and functionality:

- `test_base_tool.py` - Base tool class functionality
- `test_output_str_fix.py` - Output string formatting fixes
- `test_parse_tools.py` - Tool parsing and execution

#### 🛠️ Utilities Tests (`/utils/`)
Tests for utility functions and helpers:

- `test_docstring_parser.py` - Docstring parsing utilities
- `test_formatter.py` - Text formatting utilities
- `test_litellm_wrapper.py` - LiteLLM wrapper functionality

## 🚀 Running Tests

### Test your checkout

Run the commands below **from the repository root**, alongside
[`pyproject.toml`](../pyproject.toml). Start in an activated virtual
environment. Install the checkout in editable mode so changes to
`swarms/` are picked up on the next run. The test suite uses
`pytest-asyncio` for async tests.

```bash
python -m pip install -e . "pytest>=8.1.1,<10" "pytest-asyncio>=0.26.0"
```

Start with the docstring parser. These tests check how Swarms extracts
descriptions and parameters from text. They need no model API key.

```bash
python -m pytest -q tests/utils/test_docstring_parser.py
```

To isolate a failure, list the test IDs, then copy one complete ID into
the next command. For example, check how the parser handles an empty
docstring:

```bash
python -m pytest --collect-only -q tests/utils/test_docstring_parser.py
python -m pytest -v tests/utils/test_docstring_parser.py::TestDocstringParser::test_empty_docstring
```

### Choose a wider scope

Pass a file, a directory, or several paths to the same runner. Check
the selected tests for provider or service requirements before running
them. For the MCP manager, `-m "not remote"` skips cases marked for a
live remote MCP server. This filter does not disable networking.

```bash
python -m pytest tests/structs/test_agent.py
python -m pytest tests/agents/ tests/structs/
python -m pytest tests/utils/
python -m pytest tests/tools/test_mcp_manager.py -m "not remote"
python -m pytest tests/tools/
python -m pytest tests/
```

If you use Poetry, the [test workflow](../.github/workflows/tests.yml)
installs the test group and runs the suite like this:

```bash
poetry install --with test
poetry run pytest tests/ -v
```

### Inspect coverage

The `--cov` options require the optional `pytest-cov` plugin. Install
it in the same environment as pytest. The test path selects what to
run, while `--cov` selects which source files to measure.

```bash
python -m pip install pytest-cov
python -m pytest tests/utils/test_docstring_parser.py --cov=swarms/utils --cov-report=html
```

Open `htmlcov/index.html` and select `docstring_parser.py` to see which
lines the parser tests missed. The total includes other utilities, so
it can be low when you run just one file. To measure the whole package,
use `--cov=swarms` and expand the test path to `tests/`.

## 📋 Test Features

### Comprehensive Testing
- **Agent Functionality**: Complete testing of agent creation, execution, and management
- **Workflow Testing**: Various workflow patterns including sequential, concurrent, and recursive
- **Tool Integration**: Testing of tool parsing, execution, and MCP support
- **Error Handling**: Comprehensive error handling and recovery testing

### Test Data
- Benchmark results with CSV and Excel exports
- Performance visualizations (PNG charts)
- Test images for multimodal testing
- Conversation cache files for persistence testing

## 🔧 Configuration

### Environment Variables
Tests that call a live provider may require credentials such as
`OPENAI_API_KEY`. Set only the variables required by the tests you run.

### Test Configuration
The `[tool.pytest.ini_options]` section in `pyproject.toml` sets the
default test path to `tests/`, enables automatic async test handling,
and registers the `remote` marker.

## 🐛 Debugging

### Verbose Output
```bash
python -m pytest -v
```

### Debug Mode
```bash
python -m pytest --pdb
```

### Logging
Tests use Loguru for comprehensive logging. Check console output for detailed test execution logs.

## 📝 Contributing

When adding new tests:
1. Follow the existing directory structure
2. Use descriptive test names
3. Include proper docstrings
4. Add appropriate fixtures and mocks
5. Update this README if adding new test categories

## 🔍 Test Coverage

The test suite aims for comprehensive coverage of:
- ✅ Agent creation and execution
- ✅ Workflow patterns and orchestration
- ✅ Tool integration and execution
- ✅ Utility functions and helpers
- ✅ Error handling and edge cases
- ✅ Performance and benchmarking
- ✅ Communication and conversation management
