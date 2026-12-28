import pytest

from swarms.structs import transforms
from swarms.structs.transforms import (
    MessageTransforms,
    TransformConfig,
)
from swarms.utils import llm_backend


def test_history_inside_the_model_context_window_is_kept(monkeypatch):
    monkeypatch.setattr(
        transforms,
        "count_tokens",
        lambda text, model=None, default_encoder=None: len(
            text.split()
        ),
    )
    monkeypatch.setattr(
        llm_backend,
        "get_model_info",
        lambda model: {"max_input_tokens": 1_000_000},
        raising=False,
    )
    messages = [{"role": "system", "content": "You are helpful."}] + [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": "word " * 600,
        }
        for i in range(10)
    ]

    result = MessageTransforms(
        TransformConfig(enabled=True)
    ).transform_messages(messages, "claude-sonnet-4-6")

    assert result.was_compressed is False
    assert result.messages == messages


system = {"role": "System", "content": "You are helpful."}
memory = {"role": "System", "content": "Project: Helios."}
summary = {"role": "System", "content": "Earlier: Helios."}
turns = [
    {"role": role, "content": f"{role} {i}"}
    for i in range(3)
    for role in ("User", "Agent")
]


@pytest.mark.parametrize(
    "config, messages, expected",
    [
        (
            TransformConfig(
                enabled=True,
                max_messages=5,
                preserve_recent_messages=2,
            ),
            [system, memory, *turns],
            [system, memory, turns[2], *turns[-2:]],
        ),
        (
            TransformConfig(enabled=True, max_tokens=10),
            [system, memory, summary, *turns[:2]],
            [system, memory, summary, turns[1]],
        ),
    ],
)
def test_compression_keeps_conversation_system_rows(
    monkeypatch, config, messages, expected
):
    monkeypatch.setattr(
        transforms,
        "count_tokens",
        lambda text, model=None, default_encoder=None: len(
            text.split()
        ),
    )
    monkeypatch.setattr(
        llm_backend,
        "get_model_info",
        lambda model: {"max_input_tokens": 1_000_000},
        raising=False,
    )

    result = MessageTransforms(config).transform_messages(messages)

    assert result.messages == expected


@pytest.mark.parametrize(
    "config, messages, expected",
    [
        (
            TransformConfig(
                enabled=True,
                max_messages=5,
                preserve_recent_messages=2,
                preserve_system_messages=False,
            ),
            [system, memory, *turns],
            [system, turns[1], turns[3], *turns[-2:]],
        ),
        (
            TransformConfig(
                enabled=True,
                max_tokens=10,
                preserve_system_messages=False,
            ),
            [system, memory, summary, *turns[:2]],
            [system, memory, *turns[:2]],
        ),
    ],
)
def test_compression_drops_system_rows_when_not_preserved(
    monkeypatch, config, messages, expected
):
    monkeypatch.setattr(
        transforms,
        "count_tokens",
        lambda text, model=None, default_encoder=None: len(
            text.split()
        ),
    )
    monkeypatch.setattr(
        llm_backend,
        "get_model_info",
        lambda model: {"max_input_tokens": 1_000_000},
        raising=False,
    )

    result = MessageTransforms(config).transform_messages(messages)

    assert result.messages == expected


def test_target_model_sets_both_the_limit_and_the_token_count(
    monkeypatch,
):
    """A history that fits target_model by its own tokenizer is kept."""
    limits = {"config-model": 100, "target-model": 10}
    tokens_per_word = {"config-model": 5, "target-model": 1}
    monkeypatch.setattr(
        llm_backend,
        "get_model_info",
        lambda model: {"max_input_tokens": limits[model]},
        raising=False,
    )
    monkeypatch.setattr(
        transforms,
        "count_tokens",
        lambda text, model: len(text.split())
        * tokens_per_word[model],
    )
    messages = [
        {"role": "user", "content": "one two"} for _ in range(4)
    ]
    config = TransformConfig(enabled=True, model_name="config-model")

    result = MessageTransforms(config).transform_messages(
        messages, target_model="target-model"
    )

    assert result.messages == messages
    assert result.original_token_count == 8
    assert config.model_name == "config-model"
