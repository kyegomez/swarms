# Swarms Test Suite

This directory contains comprehensive tests for the Swarms framework, covering all major components including agents, workflows, tools, utilities, and more.

## 📁 Directory Structure

### Core Test Files
- **`test___init__.py`** - Package initialization tests
- **`requirements.txt`** - Test dependencies (swarms, pytest, matplotlib, loguru)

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

### Prerequisites
Install test dependencies:
```bash
pip install -r requirements.txt
```

### Running All Tests
```bash
pytest
```

### Running Specific Test Categories
```bash
# Run agent tests
pytest agents/

# Run structure tests
pytest structs/

# Run utility tests
pytest utils/

# Run tool tests
pytest tools/
```

### Running Individual Test Files
```bash
# Run specific test file
pytest structs/test_agent.py
```

### Running with Coverage
```bash
pytest --cov=swarms --cov-report=html
```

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
Tests require the following environment variables:
- `OPENAI_API_KEY` - OpenAI API key for testing
- Additional API keys for other providers (optional)

### Test Configuration
- Requests per test: 20
- Concurrent requests: 5
- Timeout settings: Configurable per test type

## 🐛 Debugging

### Verbose Output
```bash
pytest -v
```

### Debug Mode
```bash
pytest --pdb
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
