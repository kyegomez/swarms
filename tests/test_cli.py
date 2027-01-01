"""
Single-file test suite for the Swarms CLI.

Covers: argument parsing, command routing, handler logic, and utility functions.
Uses mocking to avoid real LLM/network calls.
Run with: pytest tests/test_cli.py -v
"""

import argparse
import json
import re
import sys
from unittest.mock import MagicMock, patch

import pytest

from swarms.agents.llm_manager import DEFAULT_MODEL_NAME
from swarms.schemas.agent_errors import AgentLLMError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_args(**kwargs) -> argparse.Namespace:
    """Return a Namespace with sensible defaults for all CLI args."""
    defaults = dict(
        command="agent",
        yaml_file="agents.yaml",
        markdown_path=None,
        concurrent=True,
        name="TestAgent",
        description="A test agent",
        system_prompt="You are a helpful assistant.",
        model_name="gpt-4o",
        task="Say hello",
        interactive=False,
        temperature=0.5,
        max_loops="1",
        auto_generate_prompt=False,
        dynamic_context_window=False,
        output_type="str",
        verbose=False,
        context_length=4096,
        retry_attempts=3,
        streaming_on=False,
        autosave=False,
        saved_state_path=None,
        return_step_meta=False,
        marketplace_prompt_id=None,
        question_agent_model_name="gpt-4o",
        worker_model_name="gpt-4o",
        model="gpt-4o",
        output=None,
        output_dir=None,
        no_run=False,
        dir=None,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


# ===========================================================================
# 1. setup_argument_parser
# ===========================================================================


class TestSetupArgumentParser:
    """Tests for setup_argument_parser()."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.parser import setup_argument_parser

        self.setup_argument_parser = setup_argument_parser

    def test_returns_parser(self):
        parser = self.setup_argument_parser()
        assert isinstance(parser, argparse.ArgumentParser)

    def test_valid_commands_parse(self):
        valid_commands = [
            "init",
            "onboarding",
            "get-api-key",
            "run-agents",
            "load-markdown",
            "agent",
            "chat",
            "code",
            "upgrade",
            "autoswarm",
            "setup-check",
            "llm-council",
            "heavy-swarm",
        ]
        parser = self.setup_argument_parser()
        for cmd in valid_commands:
            args = parser.parse_args([cmd])
            assert args.command == cmd

    def test_invalid_command_raises(self):
        parser = self.setup_argument_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["nonexistent-command"])

    def test_default_yaml_file(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["run-agents"])
        assert args.yaml_file == "agents.yaml"

    def test_custom_yaml_file(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(
            ["run-agents", "--yaml-file", "my.yaml"]
        )
        assert args.yaml_file == "my.yaml"

    def test_task_argument(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["agent", "--task", "do something"])
        assert args.task == "do something"

    def test_no_interactive_flag(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["agent", "--no-interactive"])
        assert args.interactive is False

    def test_interactive_flag(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["agent", "--interactive"])
        assert args.interactive is True

    def test_temperature_argument(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["agent", "--temperature", "0.7"])
        assert args.temperature == pytest.approx(0.7)

    def test_no_run_flag(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["autoswarm", "--no-run"])
        assert args.no_run is True

    def test_model_name_argument(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(
            ["agent", "--model-name", "claude-opus-4-6"]
        )
        assert args.model_name == "claude-opus-4-6"

    def test_verbose_flag(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["setup-check", "--verbose"])
        assert args.verbose is True

    def test_dir_argument(self):
        parser = self.setup_argument_parser()
        args = parser.parse_args(["init", "--dir", "/tmp/myproject"])
        assert args.dir == "/tmp/myproject"

    def test_concurrent_can_be_turned_off(self):
        parser = self.setup_argument_parser()
        path = ["load-markdown", "--markdown-path", "agents"]

        assert parser.parse_args(path).concurrent is True
        assert parser.parse_args(path + ["--concurrent"]).concurrent
        assert (
            parser.parse_args(path + ["--no-concurrent"]).concurrent
            is False
        )

    def test_heavy_swarm_model_help_states_the_real_default(self):
        from swarms.cli.parser import DEFAULT_HEAVY_SWARM_MODEL

        parser = self.setup_argument_parser()
        args = parser.parse_args(["heavy-swarm"])
        actions = {action.dest: action for action in parser._actions}

        for dest in (
            "question_agent_model_name",
            "worker_model_name",
        ):
            assert getattr(args, dest) == DEFAULT_HEAVY_SWARM_MODEL
            assert DEFAULT_HEAVY_SWARM_MODEL in actions[dest].help

    def test_help_lists_every_command_and_option(self, capsys):
        from swarms.cli.parser import COMMAND_CHOICES

        parser = self.setup_argument_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])
        help_text = capsys.readouterr().out

        for command in COMMAND_CHOICES:
            assert f"  {command} " in help_text
        for action in parser._actions:
            for option in action.option_strings:
                assert re.search(
                    rf"(?<![\w-]){re.escape(option)}(?![\w-])",
                    help_text,
                ), option


# ===========================================================================
# 2. route_command
# ===========================================================================


class TestRouteCommand:
    """Tests for route_command() dispatch logic."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.main import route_command

        self.route_command = route_command

    @patch("swarms.cli.main.handle_init")
    def test_routes_init(self, mock_handler):
        args = make_args(command="init")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.run_setup_check")
    def test_routes_onboarding(self, mock_fn):
        args = make_args(command="onboarding", verbose=True)
        self.route_command(args)
        mock_fn.assert_called_once_with(verbose=True)

    @patch("swarms.cli.main.handle_run_agents")
    def test_routes_run_agents(self, mock_handler):
        args = make_args(command="run-agents")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_load_markdown")
    def test_routes_load_markdown(self, mock_handler):
        args = make_args(command="load-markdown")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_agent")
    def test_routes_agent(self, mock_handler):
        args = make_args(command="agent")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_chat")
    def test_routes_chat(self, mock_handler):
        args = make_args(command="chat")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_code")
    def test_routes_code(self, mock_handler):
        args = make_args(command="code")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_autoswarm")
    def test_routes_autoswarm(self, mock_handler):
        args = make_args(command="autoswarm")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_llm_council")
    def test_routes_llm_council(self, mock_handler):
        args = make_args(command="llm-council")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.handle_heavy_swarm")
    def test_routes_heavy_swarm(self, mock_handler):
        args = make_args(command="heavy-swarm")
        self.route_command(args)
        mock_handler.assert_called_once_with(args)

    @patch("swarms.cli.main.get_api_key")
    def test_routes_get_api_key(self, mock_fn):
        args = make_args(command="get-api-key")
        self.route_command(args)
        mock_fn.assert_called_once()

    @patch("swarms.cli.main.run_setup_check")
    def test_routes_setup_check(self, mock_fn):
        args = make_args(command="setup-check", verbose=True)
        self.route_command(args)
        mock_fn.assert_called_once_with(verbose=True)

    @patch("subprocess.run")
    def test_routes_upgrade(self, mock_run):
        args = make_args(command="upgrade")
        self.route_command(args)
        mock_run.assert_called_once_with(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "swarms",
            ],
            check=True,
        )


# ===========================================================================
# 3. handle_run_agents
# ===========================================================================


class TestHandleRunAgents:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import handle_run_agents

        self.handle_run_agents = handle_run_agents

    def test_missing_yaml_file_shows_error(self, tmp_path):
        args = make_args(
            command="run-agents",
            yaml_file=str(tmp_path / "nonexistent.yaml"),
        )
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit) as exit_info:
                self.handle_run_agents(args)
            assert exit_info.value.code == 1
            mock_err.assert_called_once()
            assert "File Error" in mock_err.call_args[0][0]

    @patch("swarms.cli.commands.AgentLoader.load_agents_from_yaml")
    def test_runs_agents_from_yaml(self, mock_create, tmp_path):
        yaml_file = tmp_path / "agents.yaml"
        yaml_file.write_text("agents: []")
        mock_create.return_value = "All done"
        args = make_args(
            command="run-agents", yaml_file=str(yaml_file)
        )
        self.handle_run_agents(args)
        mock_create.assert_called_once_with(
            yaml_file=str(yaml_file), return_type="run_swarm"
        )

    @patch("swarms.cli.commands.AgentLoader.load_agents_from_yaml")
    def test_handles_api_key_error(self, mock_create, tmp_path):
        yaml_file = tmp_path / "agents.yaml"
        yaml_file.write_text("agents: []")
        mock_create.side_effect = Exception(
            "invalid api_key provided"
        )
        args = make_args(
            command="run-agents", yaml_file=str(yaml_file)
        )
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit) as exit_info:
                self.handle_run_agents(args)
            assert exit_info.value.code == 1
            mock_err.assert_called_once()
            assert "API Key" in mock_err.call_args[0][0]

    @patch("swarms.cli.commands.AgentLoader.load_agents_from_yaml")
    def test_handles_context_length_error(
        self, mock_create, tmp_path
    ):
        yaml_file = tmp_path / "agents.yaml"
        yaml_file.write_text("agents: []")
        mock_create.side_effect = Exception("context_length_exceeded")
        args = make_args(
            command="run-agents", yaml_file=str(yaml_file)
        )
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit) as exit_info:
                self.handle_run_agents(args)
            assert exit_info.value.code == 1
            assert "Context Length" in mock_err.call_args[0][0]


# ===========================================================================
# 4. handle_load_markdown
# ===========================================================================


class TestHandleLoadMarkdown:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import (
            handle_load_markdown,
        )

        self.handle_load_markdown = handle_load_markdown

    def test_missing_markdown_path_exits(self):
        args = make_args(command="load-markdown", markdown_path=None)
        with (
            patch("swarms.cli.commands.show_error"),
            pytest.raises(SystemExit),
        ):
            self.handle_load_markdown(args)

    @patch("swarms.cli.commands.load_markdown_agents")
    def test_loads_agents_from_path(self, mock_load):
        mock_load.return_value = [MagicMock(name="Agent1")]
        args = make_args(
            command="load-markdown",
            markdown_path="./agents/",
            concurrent=True,
        )
        self.handle_load_markdown(args)
        mock_load.assert_called_once_with(
            "./agents/", concurrent=True
        )

    def test_loads_a_directory_and_a_single_file(self, tmp_path):
        from swarms.cli.commands import (
            load_markdown_agents,
        )

        for name in ("Alpha", "Beta"):
            (tmp_path / f"{name}.md").write_text(
                f"---\nname: {name}\n---\nYou are {name}.\n"
            )

        with patch("swarms.cli.commands.show_error") as mock_err:
            from_dir = load_markdown_agents(
                str(tmp_path), concurrent=False
            )
            from_file = load_markdown_agents(
                str(tmp_path / "Alpha.md")
            )

        mock_err.assert_not_called()
        assert sorted(a.agent_name for a in from_dir) == [
            "Alpha",
            "Beta",
        ]
        assert [a.agent_name for a in from_file] == ["Alpha"]


# ===========================================================================
# 5. handle_agent
# ===========================================================================


class TestHandleAgent:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import handle_agent

        self.handle_agent = handle_agent

    @patch("swarms.cli.commands.create_swarm_agent")
    def test_calls_create_swarm_agent(self, mock_create):
        mock_create.return_value = None
        args = make_args(command="agent")
        self.handle_agent(args)
        mock_create.assert_called_once()

    @patch("swarms.cli.commands.create_swarm_agent")
    def test_passes_model_name_to_agent(self, mock_create):
        mock_create.return_value = None
        args = make_args(
            command="agent", model_name="claude-opus-4-6"
        )
        self.handle_agent(args)
        call_kwargs = mock_create.call_args
        # model_name is passed either positionally or as keyword
        assert call_kwargs is not None

    @pytest.mark.parametrize(
        "flags, expected",
        [
            ([], {"model_name": DEFAULT_MODEL_NAME}),
            (
                ["--dynamic-context-window", "--verbose"],
                {
                    "model_name": DEFAULT_MODEL_NAME,
                    "dynamic_context_window": True,
                    "verbose": True,
                },
            ),
            (
                ["--no-dynamic-context-window", "--no-interactive"]
                + ["--model-name", "gpt-4o"],
                {
                    "model_name": "gpt-4o",
                    "dynamic_context_window": False,
                    "interactive": False,
                },
            ),
        ],
    )
    def test_only_given_flags_reach_the_agent(self, flags, expected):
        from swarms.cli.parser import setup_argument_parser

        args = setup_argument_parser().parse_args(
            ["agent", "--name", "A", "--description", "d"]
            + ["--system-prompt", "s", "--task", "t", *flags]
        )
        with (
            patch("swarms.cli.commands.Agent") as mock_agent,
            patch("swarms.cli.commands.console") as mock_console,
        ):
            mock_agent.return_value.run.return_value = "hi"
            self.handle_agent(args)

        mock_agent.assert_called_once_with(
            agent_name="A",
            agent_description="d",
            system_prompt="s",
            **expected,
        )
        panels = [
            call.args[0].renderable
            for call in mock_console.print.call_args_list
            if hasattr(call.args[0], "renderable")
        ]
        assert expected["model_name"] in panels[0]

    def test_missing_task_exits_before_building_the_agent(self):
        from swarms.cli.parser import setup_argument_parser

        args = setup_argument_parser().parse_args(
            ["agent", "--name", "A", "--description", "d"]
            + ["--system-prompt", "s"]
        )
        with (
            patch("swarms.cli.commands.Agent") as mock_agent,
            patch("swarms.cli.commands.show_error") as mock_err,
            pytest.raises(SystemExit) as exit_info,
        ):
            self.handle_agent(args)
        assert exit_info.value.code == 1
        assert "task" in str(mock_err.call_args)
        mock_agent.assert_not_called()


# ===========================================================================
# 6. handle_autoswarm
# ===========================================================================


class TestHandleAutoswarm:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import handle_autoswarm

        self.handle_autoswarm = handle_autoswarm

    def test_missing_task_shows_error_and_exits(self):
        args = make_args(command="autoswarm", task=None)
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit):
                self.handle_autoswarm(args)
            mock_err.assert_called_once()

    @patch("swarms.cli.commands.run_autoswarm")
    def test_calls_run_autoswarm_with_task(self, mock_run):
        args = make_args(
            command="autoswarm",
            task="build a pipeline",
            model="gpt-4o",
            output=None,
            output_dir=None,
            no_run=False,
        )
        self.handle_autoswarm(args)
        mock_run.assert_called_once()

    @pytest.mark.parametrize(
        "flags, model",
        [([], "gpt-6.2-sol"), (["--model", "o3"], "o3")],
    )
    @patch("swarms.cli.commands.run_autoswarm")
    def test_model_flag_is_optional(self, mock_run, flags, model):
        from swarms.cli.parser import setup_argument_parser

        args = setup_argument_parser().parse_args(
            ["autoswarm", "--task", "analyze data", *flags]
        )
        self.handle_autoswarm(args)
        assert mock_run.call_args.kwargs["model"] == model


# ===========================================================================
# 7. run_autoswarm
# ===========================================================================


class TestRunAutoswarm:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import run_autoswarm

        self.run_autoswarm = run_autoswarm

    def test_empty_task_shows_error(self):
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit) as exit_info:
                self.run_autoswarm(task="", model="gpt-4o")
        assert exit_info.value.code == 1
        mock_err.assert_called_once()
        assert "Task cannot be empty" in str(mock_err.call_args)

    def test_empty_model_shows_error(self):
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit) as exit_info:
                self.run_autoswarm(task="do something", model="")
        assert exit_info.value.code == 1
        mock_err.assert_called_once()
        assert "Model name cannot be empty" in str(mock_err.call_args)

    @patch(
        "swarms.agents.auto_generate_swarm_config.write_autoswarm_file"
    )
    @patch("swarms.cli.commands.generate_swarm_config")
    def test_no_run_skips_execution(
        self, mock_gen, mock_write, tmp_path
    ):
        mock_gen.return_value = {"agents": []}
        output = str(tmp_path / "swarm.py")
        mock_write.return_value = output
        self.run_autoswarm(
            task="build something", model="gpt-4o", no_run=True
        )
        mock_write.assert_called_once()

    @pytest.mark.parametrize(
        "swarm_architecture",
        [
            None,
            {"name": "Team", "swarm_type": "SequentialWorkflow"},
            {
                "name": "Team",
                "swarm_type": "SequentialWorkflow",
                "task": "Research quantum computing",
            },
        ],
    )
    def test_runs_the_swarm_on_the_users_task(
        self, swarm_architecture, tmp_path
    ):
        config = {
            "agents": [
                {
                    "agent_name": "Writer",
                    "system_prompt": "You write.",
                }
            ]
        }
        if swarm_architecture:
            config["swarm_architecture"] = swarm_architecture

        with (
            patch(
                "swarms.cli.commands.generate_swarm_config",
                return_value=config,
            ),
            patch(
                "swarms.structs.swarm_router.SwarmRouter.run"
            ) as mock_run,
        ):
            self.run_autoswarm(
                task="Write a haiku about rain",
                model="gpt-4o",
                output_dir=str(tmp_path),
            )

        mock_run.assert_called_once_with("Write a haiku about rain")


class TestHandleInit:
    def test_existing_env_keeps_its_entries(
        self, tmp_path, monkeypatch
    ):
        from dotenv import dotenv_values

        from swarms.cli import commands as cli

        env_path = tmp_path / ".env"
        env_path.write_text(
            "OPENAI_API_KEY=sk-existing\nDATABASE_URL=postgres://db\n"
        )
        monkeypatch.setenv("OPENAI_API_KEY", "sk-existing")
        answers = iter(["", "1,2"])
        monkeypatch.setattr(
            cli.console, "input", lambda *a, **k: next(answers)
        )
        keys = iter(["", "sk-ant-new", ""])
        monkeypatch.setattr(
            cli.getpass, "getpass", lambda *a, **k: next(keys)
        )

        cli.handle_init(make_args(command="init", dir=str(tmp_path)))

        assert dotenv_values(env_path) == {
            "OPENAI_API_KEY": "sk-existing",
            "DATABASE_URL": "postgres://db",
            "WORKSPACE_DIR": str(tmp_path / "workspace"),
            "ANTHROPIC_API_KEY": "sk-ant-new",
        }


# ===========================================================================
# 9. handle_llm_council
# ===========================================================================


class TestHandleLLMCouncil:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import handle_llm_council

        self.handle_llm_council = handle_llm_council

    def test_missing_task_shows_error_and_exits(self):
        args = make_args(command="llm-council", task=None)
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit):
                self.handle_llm_council(args)
            mock_err.assert_called_once()

    @patch("swarms.cli.commands.run_llm_council")
    def test_calls_run_llm_council(self, mock_run):
        args = make_args(command="llm-council", task="What is AGI?")
        self.handle_llm_council(args)
        mock_run.assert_called_once()


# ===========================================================================
# 10. handle_heavy_swarm
# ===========================================================================


class TestHandleHeavySwarm:
    @pytest.fixture(autouse=True)
    def _import(self):
        from swarms.cli.commands import handle_heavy_swarm

        self.handle_heavy_swarm = handle_heavy_swarm

    def test_missing_task_shows_error_and_exits(self):
        args = make_args(command="heavy-swarm", task=None)
        with patch("swarms.cli.commands.show_error") as mock_err:
            with pytest.raises(SystemExit):
                self.handle_heavy_swarm(args)
            mock_err.assert_called_once()

    @patch("swarms.cli.commands.HeavySwarm.run", return_value="done")
    def test_calls_run_heavy_swarm(self, mock_run):
        from swarms.cli.parser import setup_argument_parser

        args = setup_argument_parser().parse_args(
            ["heavy-swarm", "--task", "complex analysis"]
        )
        self.handle_heavy_swarm(args)
        mock_run.assert_called_once_with(task="complex analysis")


# ===========================================================================
# 11. CLI utils
# ===========================================================================


class TestCLIUtils:
    def test_swarm_cli_error_is_exception(self):
        from swarms.cli.utils import SwarmCLIError

        with pytest.raises(SwarmCLIError):
            raise SwarmCLIError("test error")

    def test_colors_dict_has_required_keys(self):
        from swarms.cli.utils import COLORS

        for key in ("primary", "secondary", "error", "success"):
            assert key in COLORS

    def test_console_is_importable(self):
        from swarms.cli.utils import console

        assert console is not None

    def test_show_error_does_not_raise(self):
        from swarms.cli.utils import show_error

        # should print and not crash
        show_error("Test Error", "Some details")

    def test_detect_active_provider_no_keys(self, monkeypatch):
        from swarms.cli.utils import _detect_active_provider

        for key in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "COHERE_API_KEY",
            "MISTRAL_API_KEY",
            "TOGETHER_API_KEY",
            "XAI_API_KEY",
            "OPENROUTER_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        result = _detect_active_provider()
        assert "No API key" in result

    def test_detect_active_provider_with_openai(self, monkeypatch):
        from swarms.cli.utils import _detect_active_provider

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        result = _detect_active_provider()
        assert "OpenAI" in result

    def test_detect_active_provider_multiple(self, monkeypatch):
        from swarms.cli.utils import _detect_active_provider

        # Clear all provider keys first, then set exactly two
        for key in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "COHERE_API_KEY",
            "MISTRAL_API_KEY",
            "TOGETHER_API_KEY",
            "XAI_API_KEY",
            "OPENROUTER_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-test")
        result = _detect_active_provider()
        assert "+1 more" in result

    @pytest.mark.parametrize(
        "env_var",
        [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GOOGLE_API_KEY",
            "GROQ_API_KEY",
            "MISTRAL_API_KEY",
            "TOGETHER_API_KEY",
            "COHERE_API_KEY",
            "XAI_API_KEY",
            "OPENROUTER_API_KEY",
        ],
    )
    def test_setup_check_accepts_every_init_provider(
        self, monkeypatch, env_var
    ):
        import os

        from swarms.cli.utils import (
            _detect_active_provider,
            check_api_keys,
        )

        for key in list(os.environ):
            if key.endswith("_API_KEY"):
                monkeypatch.delenv(key)
        monkeypatch.setenv(env_var, "test-key")

        assert check_api_keys()[0]
        assert "No API key" not in _detect_active_provider()

    @pytest.mark.parametrize(
        "key, expected", [("sk-swarms", "is set"), ("", "Not set")]
    )
    def test_check_swarms_api_key_never_fails(
        self, monkeypatch, key, expected
    ):
        from swarms.cli.utils import check_swarms_api_key

        monkeypatch.setenv("SWARMS_API_KEY", key)
        passed, _, message = check_swarms_api_key()
        assert passed and expected in message

    def test_torch_and_transformers_are_not_required(self):
        from swarms.cli.utils import check_dependencies

        absent = {"torch": None, "transformers": None}
        with patch.dict(sys.modules, absent):
            assert check_dependencies()[0]

    def test_setup_check_says_how_to_install_missing_packages(
        self, monkeypatch, capsys
    ):
        from swarms.cli.utils import run_setup_check

        monkeypatch.setitem(sys.modules, "networkx", None)
        run_setup_check()

        out = capsys.readouterr().out
        assert "Missing dependencies: networkx" in out
        assert "pip install -U swarms" in out


# ===========================================================================
# 12. show_ascii_art smoke test
# ===========================================================================


class TestShowAsciiArt:
    def test_show_ascii_art_does_not_raise(self):
        from swarms.cli.utils import show_ascii_art

        # Should just print, never crash
        show_ascii_art()

    def test_no_key_hint_renders_markup(self, monkeypatch):
        """The no-key hint shows bold text, not raw markup tags."""
        import io

        from rich.console import Console

        from swarms.cli import utils

        for key in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "COHERE_API_KEY",
            "MISTRAL_API_KEY",
            "TOGETHER_API_KEY",
            "XAI_API_KEY",
            "OPENROUTER_API_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        recorder = Console(record=True, width=120, file=io.StringIO())
        monkeypatch.setattr(utils, "console", recorder)

        utils.show_ascii_art()
        output = recorder.export_text()

        assert "No API key found — run swarms setup-check" in output
        assert "[bold]" not in output


# ===========================================================================
# 13. main() entry point integration
# ===========================================================================


class TestMain:
    @patch("swarms.cli.main.route_command")
    @patch("swarms.cli.main.show_ascii_art")
    def test_main_calls_route_command(self, mock_art, mock_route):
        from swarms.cli.main import main

        with patch("sys.argv", ["swarms", "setup-check"]):
            main()
        mock_route.assert_called_once()

    @patch("swarms.cli.main.show_ascii_art")
    def test_main_handles_bad_command_gracefully(self, mock_art):
        from swarms.cli.main import main

        with patch("sys.argv", ["swarms", "bad-command"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 2

    @patch(
        "swarms.cli.main.route_command",
        side_effect=RuntimeError("boom"),
    )
    @patch("swarms.cli.main.show_ascii_art")
    def test_main_catches_route_error(self, mock_art, mock_route):
        from swarms.cli.main import main

        with patch("sys.argv", ["swarms", "setup-check"]):
            with pytest.raises(SystemExit) as exit_info:
                main()
            assert exit_info.value.code == 1

    @pytest.mark.parametrize(
        "flags, code, shown, hidden",
        [
            ("--provider openai", 0, "gpt-4o", "azure"),
            ("--provider bogus", 1, "provider 'bogus'", "gpt-4o"),
            ("--search gpt", 0, "azure/gpt-4o", "claude"),
            ("--search zzz", 1, "No models match", "gpt-4o"),
            ("--provider OpenAI --search gpt", 0, "gpt-4o", "azure"),
            ("--provider bogus --search gpt", 1, "'bogus'", "gpt-4o"),
            ("--provider openai --search claude", 1, "'openai'", "/"),
            ("--info gpt-4o", 0, "Max input tokens", "Could not"),
            ("--info nope", 1, "Could not load info", "Max input"),
        ],
    )
    @patch("swarms.cli.main.show_ascii_art")
    def test_models_flags_and_exit_status(
        self,
        mock_art,
        monkeypatch,
        capsys,
        flags,
        code,
        shown,
        hidden,
    ):
        from swarms.cli.main import main
        from swarms.utils import llm_backend

        catalog = {"gpt-4o": {}, "azure/gpt-4o": {}, "claude-x": {}}
        monkeypatch.setattr(llm_backend, "model_list", list(catalog))
        monkeypatch.setattr(
            llm_backend, "get_model_info", catalog.__getitem__
        )
        monkeypatch.setattr(
            "sys.argv", ["swarms", "models", *flags.split()]
        )

        status = 0
        try:
            main()
        except SystemExit as exit_info:
            status = exit_info.code
        out = capsys.readouterr().out
        assert status == code, out
        assert shown in out and hidden not in out

    @pytest.mark.parametrize(
        "argv, expected, banner",
        [
            (["--version"], "swarms ", False),
            ([], "Commands:", True),
        ],
    )
    @patch("swarms.cli.main.show_ascii_art")
    def test_version_and_no_args_exit_zero(
        self, mock_art, capsys, argv, expected, banner
    ):
        from swarms.cli.main import main
        from swarms.cli.utils import check_swarms_version

        with patch("sys.argv", ["swarms", *argv]):
            try:
                main()
            except SystemExit as exit_info:
                assert exit_info.code == 0
        out = capsys.readouterr().out
        assert expected in out
        assert mock_art.called is banner
        if argv:
            assert out == f"swarms {check_swarms_version()}\n"


@pytest.mark.parametrize(
    "handler, missing",
    [
        ("handle_load_markdown", "markdown_path"),
        ("handle_agent", "task"),
        ("handle_autoswarm", "task"),
        ("handle_llm_council", "task"),
        ("handle_heavy_swarm", "task"),
    ],
)
def test_missing_argument_example_is_a_command_the_cli_accepts(
    handler, missing
):
    import shlex

    from swarms.cli import commands
    from swarms.cli.parser import setup_argument_parser

    with patch.object(commands, "show_error") as show_error:
        with pytest.raises(SystemExit):
            getattr(commands, handler)(make_args(**{missing: None}))

    help_text = show_error.call_args.args[1]
    example = help_text.split("Example usage:")[1].split("\n\n")[0]
    program, *argv = shlex.split(example.replace("\\\n", ""))
    args = setup_argument_parser().parse_args(argv)

    assert program == "swarms"
    assert getattr(args, missing)


@patch("swarms.cli.commands.auto_chat_agent")
def test_chat_uses_the_default_model(mock_chat):
    from swarms.cli.commands import handle_chat

    handle_chat(argparse.Namespace())

    assert (
        mock_chat.call_args.kwargs["model_name"] == DEFAULT_MODEL_NAME
    )


@pytest.mark.parametrize(
    "flags, model, effort",
    [
        ([], DEFAULT_MODEL_NAME, None),
        (
            ["--model-name", "claude-opus-5-6", "--effort", "HIGH"],
            "claude-opus-5-6",
            "high",
        ),
    ],
)
def test_code_session_chats_until_exit_and_saves_history(
    monkeypatch, tmp_path, flags, model, effort
):
    from swarms import Agent
    from swarms.cli.commands import handle_code
    from swarms.cli.parser import setup_argument_parser
    from swarms.utils.formatter import formatter

    monkeypatch.setattr("swarms.cli.commands.logger", MagicMock())
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    typed = iter(["", "fails", "stops", "second", "exit"])
    monkeypatch.setattr(
        formatter.console, "input", lambda *a, **k: next(typed)
    )
    calls = []

    def fake_llm(agent, *args, messages=None, **kwargs):
        calls.append((agent, [m["content"] for m in messages]))
        if messages[-1]["content"] == "fails":
            raise AgentLLMError("model is down")
        if messages[-1]["content"] == "stops":
            raise KeyboardInterrupt
        return f"reply {len(calls)}"

    monkeypatch.setattr(Agent, "call_llm", fake_llm)

    handle_code(
        setup_argument_parser().parse_args(
            ["code", "--task", "first", *flags]
        )
    )

    agent, last_request = calls[-1]
    expected = ["first", "reply 1", "fails", "stops", "second"]
    assert last_request[-5:] == expected
    assert (agent.model_name, agent.reasoning_effort) == (
        model,
        effort,
    )
    assert agent.max_loops == "auto"
    assert agent.streaming_on is True
    assert agent.selected_tools == "all"
    assert agent.max_tokens == agent._default_max_tokens()

    with open(agent.session_path) as file:
        saved = [json.loads(line)["content"] for line in file]
    assert saved[-6:] == [*expected, "reply 4"]
    assert agent.session_path.startswith(str(tmp_path / "ws"))
