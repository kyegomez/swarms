import json
import concurrent.futures
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import get_args

import pytest
from loguru import logger

from swarms.structs import conversation as conversation_module
from swarms.structs.conversation import Conversation
from swarms.utils.history_output_formatter import (
    history_output_formatter,
)
from swarms.utils.litellm_tokenizer import count_tokens
from swarms.utils.output_types import HistoryOutputType


def setup_temp_conversations_dir():
    """Create a temporary directory for conversation cache files."""
    temp_dir = Path("temp_test_conversations")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    logger.info(f"Created temporary test directory: {temp_dir}")
    return temp_dir


def create_test_conversation(temp_dir):
    """Create a basic conversation for testing."""
    conv = Conversation(
        name="test_conversation", conversations_dir=str(temp_dir)
    )
    conv.add("user", "Hello, world!")
    conv.add("assistant", "Hello, user!")
    logger.info("Created test conversation with basic messages")
    return conv


def test_add_message():
    logger.info("Running test_add_message")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    assert len(conv.conversation_history) == 1
    assert conv.conversation_history[0]["role"] == "user"
    assert conv.conversation_history[0]["content"] == "Hello, world!"


def test_add_message_with_time():
    logger.info("Running test_add_message_with_time")
    conv = Conversation(time_enabled=True)
    conv.add("user", "Hello, world!")
    assert len(conv.conversation_history) == 1
    assert conv.conversation_history[0]["role"] == "user"
    assert conv.conversation_history[0]["content"] == "Hello, world!"
    assert "timestamp" in conv.conversation_history[0]


def test_delete_message():
    logger.info("Running test_delete_message")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.delete(0)
    assert len(conv.conversation_history) == 0


def test_delete_message_out_of_bounds():
    logger.info("Running test_delete_message_out_of_bounds")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    with pytest.raises(IndexError):
        conv.delete(1)


def test_update_message():
    logger.info("Running test_update_message")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.update(0, "assistant", "Hello, user!")
    assert len(conv.conversation_history) == 1
    assert conv.conversation_history[0]["role"] == "assistant"
    assert conv.conversation_history[0]["content"] == "Hello, user!"


def test_update_message_out_of_bounds():
    logger.info("Running test_update_message_out_of_bounds")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.update(1, "assistant", "Hello, user!")
    assert conv.conversation_history == [
        {"role": "user", "content": "Hello, world!"}
    ]


def test_return_history_as_string():
    logger.info("Running test_return_history_as_string")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.add("assistant", "Hello, user!")
    result = conv.return_history_as_string()
    expected = "user: Hello, world!\n\nassistant: Hello, user!"
    assert result == expected


def test_search():
    logger.info("Running test_search")
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.add("assistant", "Hello, user!")
    results = conv.search("Hello")
    assert len(results) == 2
    assert results[0]["content"] == "Hello, world!"
    assert results[1]["content"] == "Hello, user!"


def test_conversation_cache_creation():
    logger.info("Running test_conversation_cache_creation")
    temp_dir = setup_temp_conversations_dir()
    try:
        conv = Conversation(
            name="cache_test",
            conversations_dir=str(temp_dir),
            autosave=True,
        )
        conv.add("user", "Test message")
        cache_file = temp_dir / "conversation_cache_test.json"
        assert cache_file.exists()
    finally:
        shutil.rmtree(temp_dir)


def test_conversation_cache_loading():
    logger.info("Running test_conversation_cache_loading")
    temp_dir = setup_temp_conversations_dir()
    try:
        conv1 = Conversation(
            name="load_test",
            conversations_dir=str(temp_dir),
            autosave=True,
        )
        conv1.add("user", "Test message")

        conv2 = Conversation.load_conversation(
            name="load_test", conversations_dir=str(temp_dir)
        )
        assert len(conv2.conversation_history) == 1
        assert (
            conv2.conversation_history[0]["content"] == "Test message"
        )
    finally:
        shutil.rmtree(temp_dir)


def test_add_multiple_messages():
    logger.info("Running test_add_multiple_messages")
    conv = Conversation()
    roles = ["user", "assistant", "system"]
    contents = ["Hello", "Hi there", "System message"]
    conv.add_multiple_messages(roles, contents)
    assert len(conv.conversation_history) == 3
    assert conv.conversation_history[0]["role"] == "user"
    assert conv.conversation_history[1]["role"] == "assistant"
    assert conv.conversation_history[2]["role"] == "system"


def test_query():
    logger.info("Running test_query")
    conv = Conversation()
    conv.add("user", "Test message")
    result = conv.query(0)
    assert result["role"] == "user"
    assert result["content"] == "Test message"


def test_count_messages_by_role():
    logger.info("Running test_count_messages_by_role")
    conv = Conversation()
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    conv.add("system", "System message")
    counts = conv.count_messages_by_role()
    assert counts["user"] == 1
    assert counts["assistant"] == 1
    assert counts["system"] == 1


def test_get_str():
    logger.info("Running test_get_str")
    conv = Conversation()
    conv.add("user", "Hello")
    result = conv.get_str()
    assert "user: Hello" in result


def test_to_json():
    logger.info("Running test_to_json")
    conv = Conversation()
    conv.add("user", "Hello")
    result = conv.to_json()
    assert isinstance(result, str)
    assert "Hello" in result


def test_to_dict():
    logger.info("Running test_to_dict")
    conv = Conversation()
    conv.add("user", "Hello")
    result = conv.to_dict()
    assert isinstance(result, list)
    assert result[0]["content"] == "Hello"


def test_to_yaml():
    logger.info("Running test_to_yaml")
    conv = Conversation()
    conv.add("user", "Hello")
    result = conv.to_yaml()
    assert isinstance(result, str)
    assert "Hello" in result


def test_get_last_message_as_string():
    logger.info("Running test_get_last_message_as_string")
    conv = Conversation()
    conv.add("user", "First")
    conv.add("assistant", "Last")
    result = conv.get_last_message_as_string()
    assert result == "assistant: Last"


def test_return_messages_as_list():
    logger.info("Running test_return_messages_as_list")
    conv = Conversation()
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    result = conv.return_messages_as_list()
    assert result == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


def test_return_messages_as_dictionary():
    logger.info("Running test_return_messages_as_dictionary")
    conv = Conversation()
    conv.add("user", "Hello")
    result = conv.return_messages_as_dictionary()
    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert result[0]["content"] == "Hello"


def test_get_final_message():
    logger.info("Running test_get_final_message")
    conv = Conversation()
    conv.add("user", "First")
    conv.add("assistant", "Last")
    result = conv.get_final_message()
    assert result == "assistant: Last"


def test_get_final_message_content():
    logger.info("Running test_get_final_message_content")
    conv = Conversation()
    conv.add("user", "First")
    conv.add("assistant", "Last")
    result = conv.get_final_message_content()
    assert result == "Last"


def test_return_all_except_first():
    logger.info("Running test_return_all_except_first")
    conv = Conversation()
    conv.add("system", "System")
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    result = conv.return_all_except_first()
    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"


def test_return_all_except_first_string():
    logger.info("Running test_return_all_except_first_string")
    conv = Conversation()
    conv.add("system", "System")
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    result = conv.return_all_except_first_string()
    assert "Hello" in result
    assert "Hi" in result
    assert "System" not in result


def test_batch_add():
    logger.info("Running test_batch_add")
    conv = Conversation()
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    conv.batch_add(messages)
    assert len(conv.conversation_history) == 2
    assert conv.conversation_history[0]["role"] == "user"
    assert conv.conversation_history[1]["role"] == "assistant"


def test_get_cache_stats():
    logger.info("Running test_get_cache_stats")
    conv = Conversation(cache_enabled=True)
    conv.add("user", "Hello")
    stats = conv.get_cache_stats()
    assert "hits" in stats
    assert "misses" in stats
    assert "cached_tokens" in stats
    assert "hit_rate" in stats


def test_list_cached_conversations():
    logger.info("Running test_list_cached_conversations")
    temp_dir = setup_temp_conversations_dir()
    try:
        conv = Conversation(
            name="test_list", conversations_dir=str(temp_dir)
        )
        conv.add("user", "Test message")

        conversations = Conversation.list_cached_conversations(
            str(temp_dir)
        )
        assert "test_list" in conversations
    finally:
        shutil.rmtree(temp_dir)


def test_clear():
    logger.info("Running test_clear")
    conv = Conversation()
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    conv.clear()
    assert len(conv.conversation_history) == 0


def test_save_and_load_json():
    logger.info("Running test_save_and_load_json")
    temp_dir = setup_temp_conversations_dir()
    file_path = temp_dir / "test_save.json"

    try:
        conv = Conversation(save_filepath=str(file_path))
        conv.add("user", "Hello")
        conv.save_as_json(force=True)

        conv2 = Conversation()
        conv2.load_from_json(str(file_path))

        assert len(conv2.conversation_history) == 1
        assert conv2.conversation_history[0]["content"] == "Hello"
    finally:
        shutil.rmtree(temp_dir)


def test_unreadable_save_file_raises_instead_of_being_overwritten(
    tmp_path,
):
    saved = tmp_path / "conversation_research.json"
    cut_off = '[{"role": "user", "content": "Compare the two'
    saved.write_text(cut_off)

    with pytest.raises(json.JSONDecodeError):
        Conversation(
            name="research",
            conversations_dir=str(tmp_path),
            autosave=True,
            system_prompt="You are a researcher.",
        )

    assert saved.read_text() == cut_off


def test_load_filepath_restores_the_saved_history(tmp_path):
    saved = tmp_path / "saved.json"
    conv = Conversation(save_filepath=str(saved))
    conv.add("user", "remember Helios")
    conv.save_as_json(force=True)

    restored = Conversation(
        load_filepath=str(saved),
        conversations_dir=str(tmp_path / "convs"),
    )

    assert [
        message["content"]
        for message in restored.conversation_history
    ] == ["remember Helios"]


@pytest.mark.parametrize(
    "method", ["load_from_json", "load_from_yaml"]
)
def test_loading_a_missing_file_raises(tmp_path, method):
    with pytest.raises(FileNotFoundError):
        getattr(Conversation(), method)(str(tmp_path / "missing"))


# ── memory_md_path initialization ──


def test_memory_md_creates_parent_dir(tmp_path):
    """Parent dir is created when it doesn't exist."""
    md_path = tmp_path / "nested" / "deep" / "MEMORY.md"
    Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    assert md_path.parent.is_dir()
    assert md_path.is_file()


def test_memory_md_seeds_file_with_header(tmp_path):
    """New file is seeded with Agent Memory header and Interaction Log."""
    md_path = tmp_path / "MEMORY.md"
    Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    content = md_path.read_text()
    assert "# Agent Memory" in content
    assert "## Interaction Log" in content


def test_memory_md_no_overwrite_existing(tmp_path):
    """Existing file is NOT overwritten on construction."""
    md_path = tmp_path / "MEMORY.md"
    original = "# Existing\n\nKeep this.\n"
    md_path.write_text(original)
    Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    assert md_path.read_text() == original


def test_memory_md_none_no_file_io(tmp_path):
    """No file I/O when memory_md_path is None (default)."""
    conv = Conversation(
        conversations_dir=str(tmp_path / "convs"),
    )
    assert conv.memory_md_path is None
    conv.add("user", "Hello")
    assert not list(tmp_path.glob("**/MEMORY.md"))


# ── Preload ──


def test_preload_no_preamble_for_header_only(tmp_path):
    """Header-only file produces no preamble in history."""
    conv = Conversation(
        memory_md_path=str(tmp_path / "MEMORY.md"),
        conversations_dir=str(tmp_path / "convs"),
    )
    preambles = [
        m
        for m in conv.conversation_history
        if "Persistent Memory" in str(m.get("content", ""))
    ]
    assert len(preambles) == 0


def test_preload_sends_preamble_to_model(tmp_path):
    """Requests carry the full MEMORY.md once, and the output leaves it out."""
    md_path = tmp_path / "MEMORY.md"
    file_text = (
        "# Agent Memory\n\n## Interaction Log\n\n"
        "### user — 2025-01-01T00:00:00\n\n"
        "Hello from past\n\n---\n\n"
    )
    md_path.write_text(file_text)
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
        rules="Be brief.",
    )
    conv.add("user", "task")
    conv.add("agent", "ok")

    sent = [m["content"] for m in conv.to_messages()]
    assert sum(file_text in content for content in sent) == 1
    assert conv.return_all_except_first_string() == "ok"


def test_preload_does_not_write_to_disk(tmp_path):
    """Preload appends to history, never writes back to MEMORY.md."""
    md_path = tmp_path / "MEMORY.md"
    content = (
        "# Agent Memory\n\n## Interaction Log\n\n"
        "### user — 2025-01-01T00:00:00\n\n"
        "Hello\n\n---\n\n"
    )
    md_path.write_text(content)
    Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    assert md_path.read_text() == content


# ── Write-through ──


def test_add_appends_to_memory_md(tmp_path):
    """Each add() writes a ### {role} — <iso-timestamp> block."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Test message")
    content = md_path.read_text()
    assert "### user — " in content
    assert "Test message" in content
    assert "---" in content


def test_add_multiple_returns_one_result_per_message():
    """add_multiple_messages reports what it added, rather than None."""
    conv = Conversation()
    added = conv.add_multiple_messages(
        ["user", "assistant"], ["Hello", "Hi there"]
    )
    assert added is not None
    assert len(added) == 2


def test_add_multiple_does_not_depend_on_the_cpu_count(monkeypatch):
    """A machine reporting fewer than four CPUs can still add messages.

    int(os.cpu_count() * 0.25) is 0 for 1, 2 and 3 CPUs, which is a
    ValueError from ThreadPoolExecutor rather than a slow path.
    """
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    conv = Conversation()
    conv.add_multiple_messages(
        ["user", "assistant", "system"],
        ["Hello", "Hi there", "System message"],
    )
    assert [msg["role"] for msg in conv.conversation_history] == [
        "user",
        "assistant",
        "system",
    ]


def test_concurrent_add_thread_safety(tmp_path):
    """Concurrent add() calls serialize writes via the lock."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )

    def add_msg(i):
        conv.add("user", f"Message {i}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(add_msg, range(50)))

    content = md_path.read_text()
    for i in range(50):
        assert f"Message {i}" in content


def test_suppress_memory_md_during_setup(tmp_path):
    """system_prompt / rules / custom_rules NOT written to MEMORY.md."""
    md_path = tmp_path / "MEMORY.md"
    Conversation(
        system_prompt="You are helpful.",
        rules="Be nice.",
        custom_rules_prompt="Custom rule.",
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    content = md_path.read_text()
    assert "### " not in content
    assert "You are helpful." not in content
    assert "Be nice." not in content
    assert "Custom rule." not in content


def test_empty_content_skipped(tmp_path):
    """Empty or whitespace-only content is not written to MEMORY.md."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    header = md_path.read_text()
    conv.add("user", "")
    conv.add("user", "   ")
    conv.add("user", None)
    assert md_path.read_text() == header


# ── compact ──


def test_compact_preserves_static_context(tmp_path):
    """After compact: system_prompt, rules, custom_rules, summary."""
    conv = Conversation(
        system_prompt="System prompt",
        rules="Rules text",
        custom_rules_prompt="Custom rules",
        memory_md_path=str(tmp_path / "MEMORY.md"),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Hello")
    conv.add("assistant", "Hi")
    conv.compact("Summary of conversation")

    h = conv.conversation_history
    assert len(h) == 4
    assert h[0]["role"] == "System"
    assert h[0]["content"] == "System prompt"
    assert h[1]["role"] == "User"
    assert h[1]["content"] == "Rules text"
    assert h[2]["role"] == "User"
    assert h[2]["content"] == "Custom rules"
    assert h[3]["role"] == "System"
    assert h[3]["content"] == "Summary of conversation"


def test_compact_removes_raw_turns(tmp_path):
    """Raw turn-by-turn messages are gone after compaction."""
    conv = Conversation(
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Turn 1")
    conv.add("assistant", "Response 1")
    conv.compact("Summary")
    contents = [m["content"] for m in conv.conversation_history]
    assert "Turn 1" not in contents
    assert "Response 1" not in contents
    assert "Summary" in contents


def test_compact_archives_memory_md(tmp_path):
    """Prior MEMORY.md is copied to archive/ before wipe."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Archived interaction")
    conv.compact("Summary")

    archives = list((tmp_path / "archive").glob("history_*.md"))
    assert len(archives) == 1
    assert "Archived interaction" in archives[0].read_text()


def test_compact_resets_memory_md(tmp_path):
    """After compaction MEMORY.md has fresh header + summary only."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Old message")
    conv.compact("Fresh summary")

    content = md_path.read_text()
    assert "# Agent Memory" in content
    assert "## Interaction Log" in content
    assert "Old message" not in content
    assert "Fresh summary" in content


def test_compact_skips_archive_when_no_interactions(tmp_path):
    """No archive when MEMORY.md has no ### blocks."""
    conv = Conversation(
        memory_md_path=str(tmp_path / "MEMORY.md"),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.compact("Summary")
    archive_dir = tmp_path / "archive"
    if archive_dir.exists():
        assert len(list(archive_dir.glob("history_*.md"))) == 0


def test_archive_filename_format(tmp_path):
    """Archive filename uses %Y-%m-%d_%H-%M-%S format."""
    md_path = tmp_path / "MEMORY.md"
    conv = Conversation(
        memory_md_path=str(md_path),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Interaction")
    conv.compact("Summary")

    archives = list((tmp_path / "archive").glob("history_*.md"))
    assert len(archives) == 1
    stamp = archives[0].stem.replace("history_", "")
    datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S")


# ── Timestamp in prompt string ──


def test_timestamp_format_in_history_string(tmp_path):
    """Messages with timestamp render as [<ts>] Role: content."""
    conv = Conversation(
        time_enabled=True,
        dynamic_context_window=False,
        save_filepath=str(tmp_path / "timestamp_1.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Hello")
    result = conv.return_history_as_string()
    assert result.startswith("[")
    assert "] user: Hello" in result


def test_no_timestamp_fallback(tmp_path):
    """Messages without timestamp render as Role: content."""
    conv = Conversation(
        time_enabled=False,
        dynamic_context_window=False,
        save_filepath=str(tmp_path / "timestamp_2.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "Hello")
    result = conv.return_history_as_string()
    assert result == "user: Hello"


def test_time_enabled_end_to_end(tmp_path):
    """Two messages with time_enabled contain ISO-8601 timestamps."""
    conv = Conversation(
        time_enabled=True,
        dynamic_context_window=False,
        save_filepath=str(tmp_path / "timestamp_3.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    conv.add("user", "First")
    conv.add("assistant", "Second")
    result = conv.return_history_as_string()
    lines = result.split("\n\n")
    assert len(lines) == 2
    for line in lines:
        assert line.startswith("[")
        ts = line.split("]")[0][1:]
        # Must parse as valid ISO-8601
        datetime.fromisoformat(ts)


# ── Message Metadata Tests (Issue #1926) ──


def test_add_message_with_metadata(tmp_path):
    """Test that Conversation.add preserves message metadata."""
    conv = Conversation(
        name="test_add_metadata",
        save_filepath=str(tmp_path / "metadata_1.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    metadata = {"trace_id": "abc123", "cost": 0.01}
    msg = conv.add("user", "Hello with metadata", metadata=metadata)
    assert len(conv.conversation_history) == 1
    assert conv.conversation_history[0]["metadata"] == metadata
    assert msg["metadata"] == metadata


def test_add_message_with_metadata_and_category(tmp_path):
    """Test that metadata and category coexist on stored message."""
    conv = Conversation(
        name="test_add_metadata_cat",
        save_filepath=str(tmp_path / "metadata_2.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    metadata = {"trace_id": "xyz789"}
    msg = conv.add(
        "user",
        "Hello",
        category="input",
        metadata=metadata,
    )
    assert conv.conversation_history[0]["category"] == "input"
    assert conv.conversation_history[0]["metadata"] == metadata
    assert msg["category"] == "input"
    assert msg["metadata"] == metadata


def test_add_message_metadata_serialization(tmp_path):
    """Test that metadata is preserved across to_dict, to_json, and to_yaml."""
    conv = Conversation(
        name="test_add_metadata_ser",
        save_filepath=str(tmp_path / "metadata_3.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    metadata = {"source": "unit_test", "run_id": 42}
    conv.add("user", "Test metadata serialization", metadata=metadata)

    # to_dict
    dict_res = conv.to_dict()
    assert dict_res[0]["metadata"] == metadata

    # to_json
    json_res = conv.to_json()
    assert '"metadata":' in json_res
    assert '"source": "unit_test"' in json_res

    # to_yaml
    yaml_res = conv.to_yaml()
    assert "metadata:" in yaml_res
    assert "source: unit_test" in yaml_res


def test_add_message_empty_and_none_metadata(tmp_path):
    """Test that empty or None metadata does not pollute message dict."""
    conv = Conversation(
        name="test_add_metadata_empty",
        save_filepath=str(tmp_path / "metadata_4.json"),
        conversations_dir=str(tmp_path / "convs"),
    )
    msg_none = conv.add("user", "None metadata", metadata=None)
    assert "metadata" not in conv.conversation_history[0]
    assert "metadata" not in msg_none

    msg_empty = conv.add("user", "Empty metadata", metadata={})
    assert "metadata" not in conv.conversation_history[1]
    assert "metadata" not in msg_empty


class TestDefaultConversationDoesNotResumeFromDisk:
    """
    Regression for cross-contamination between unrelated conversations.

    ``name`` used to default to "conversation-test", so every anonymous
    ``Conversation()`` resolved to the same file under the conversations
    directory and silently loaded whatever a previous, unrelated run had left
    there. Every swarm in the process started with someone else's messages and
    re-sent them on every agent call.
    """

    def test_anonymous_conversation_starts_empty(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            conversation_module,
            "generate_conversation_name",
            lambda: "conversation-deadbeef",
        )
        stale = tmp_path / "conversation_conversation-deadbeef.json"
        stale.write_text(
            json.dumps(
                [
                    {
                        "role": "user",
                        "content": "left over from another run",
                    }
                ]
            )
        )

        conversation = Conversation(conversations_dir=str(tmp_path))

        assert (
            conversation.conversation_history == []
        ), "an unnamed conversation resumed from an unrelated file"

    def test_two_anonymous_conversations_do_not_share_state(
        self, tmp_path
    ):
        first = Conversation(
            conversations_dir=str(tmp_path), autosave=True
        )
        first.add("user", "private to the first conversation")
        first.save_as_json(force=True)

        second = Conversation(conversations_dir=str(tmp_path))

        contents = [m["content"] for m in second.conversation_history]
        assert "private to the first conversation" not in contents

    def test_anonymous_conversations_get_distinct_names_and_ids(self):
        first, second = Conversation(), Conversation()

        assert re.fullmatch(r"conversation-[0-9a-f]{8}", first.name)
        assert first.name != second.name
        assert first.id != second.id

    def test_a_named_conversation_still_resumes(self, tmp_path):
        """Resume-by-name is deliberate and must keep working."""
        first = Conversation(
            name="my-project", conversations_dir=str(tmp_path)
        )
        first.add("user", "remember this")
        first.save_as_json(
            str(tmp_path / "conversation_my-project.json")
        )

        second = Conversation(
            name="my-project", conversations_dir=str(tmp_path)
        )

        contents = [m["content"] for m in second.conversation_history]
        assert "remember this" in contents

    def test_an_explicit_filepath_still_resumes(self, tmp_path):
        path = tmp_path / "explicit.json"
        first = Conversation(save_filepath=str(path))
        first.add("user", "explicit save")
        first.save_as_json(str(path))

        second = Conversation(save_filepath=str(path))

        contents = [m["content"] for m in second.conversation_history]
        assert "explicit save" in contents


# ============================================================================
# MESSAGE ACCESSORS: STRINGS VS REAL MESSAGE DICTS
# ============================================================================


def _two_turn_conversation():
    conv = Conversation()
    conv.add("user", "Hello, world!")
    conv.add("assistant", "Hello, user!")
    return conv


def test_return_messages_as_strings_formats_role_colon_content():
    """The flattener returns renderings, not messages."""
    conv = _two_turn_conversation()

    strings = conv.return_messages_as_strings()

    assert isinstance(strings, list)
    assert all(isinstance(s, str) for s in strings)
    assert strings == [
        "user: Hello, world!",
        "assistant: Hello, user!",
    ]


def test_return_messages_as_list_returns_message_dicts():
    """The name promises a message list, so it returns dicts, not strings."""
    conversation = Conversation()
    conversation.add("user", "Hello, world!")
    conversation.add("assistant", "Hello, user!")

    messages = conversation.return_messages_as_list()

    assert all(isinstance(message, dict) for message in messages)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert [m["content"] for m in messages] == [
        "Hello, world!",
        "Hello, user!",
    ]
    # The string rendering lives under its own name.
    assert conversation.return_messages_as_strings() == [
        "user: Hello, world!",
        "assistant: Hello, user!",
    ]


def test_return_messages_as_dictionary_preserves_roles():
    """The real message-list accessor: dicts with exactly role and content.

    Asserting the type and the role keeps a future rename from silently
    swapping this with the "role: content" flattener.
    """
    conv = _two_turn_conversation()

    messages = conv.return_messages_as_dictionary()

    assert isinstance(messages, list)
    for message in messages:
        assert isinstance(message, dict)
        assert set(message.keys()) == {"role", "content"}

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello, world!"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Hello, user!"


def test_return_all_except_first_without_a_system_prompt():
    conv = Conversation()
    conv.add("User", "Task")
    conv.add("Agent-1", "First answer")
    conv.add("Agent-2", "Second answer")

    assert [m["role"] for m in conv.return_all_except_first()] == [
        "Agent-1",
        "Agent-2",
    ]

    text = conv.return_all_except_first_string()
    assert "First answer" in text
    assert "Second answer" in text
    assert "Task" not in text


def test_return_all_except_first_with_a_system_prompt():
    conv = Conversation(system_prompt="You are helpful.")
    conv.add("User", "Task")
    conv.add("Agent-1", "First answer")
    conv.add("Agent-2", "Second answer")

    assert [m["role"] for m in conv.return_all_except_first()] == [
        "Agent-1",
        "Agent-2",
    ]

    text = conv.return_all_except_first_string()
    assert "You are helpful." not in text
    assert "Task" not in text
    assert "First answer" in text


def test_construction_does_not_create_a_conversations_dir(tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        conv = Conversation()
        assert not (tmp_path / "conversations").exists()

        conv.add("User", "Task")
        conv.save_as_json(force=True)
        assert (tmp_path / "conversations").is_dir()
    finally:
        os.chdir(cwd)


def test_construction_does_not_touch_the_home_dir(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    Conversation(name="demo")
    assert list(tmp_path.iterdir()) == []


def test_resuming_a_named_conversation_keeps_one_system_prompt(
    tmp_path,
):
    kwargs = dict(
        name="demo",
        system_prompt="You are helpful.",
        autosave=True,
        conversations_dir=str(tmp_path),
    )
    conv = Conversation(**kwargs)
    conv.add("User", "hello")
    conv.add("Assistant", "hi")

    for _ in range(2):
        conv = Conversation(**kwargs)
        assert [m["role"] for m in conv.conversation_history] == [
            "System",
            "User",
            "Assistant",
        ]


def _record_token_counts(monkeypatch):
    counted = []

    def counting(text, *args, **kwargs):
        counted.append(text)
        return count_tokens(text, *args, **kwargs)

    monkeypatch.setattr(conversation_module, "count_tokens", counting)
    return counted


def test_history_reads_reuse_message_token_counts(monkeypatch):
    conv = Conversation(context_length=10_000)
    conv.add("User", "first message")
    conv.add("Assistant", "second message")
    counted = _record_token_counts(monkeypatch)

    for _ in range(3):
        conv.return_history_as_string()
    assert sorted(counted) == [
        "Assistant: second message",
        "User: first message",
    ]

    conv.add("User", "third message")
    conv.return_history_as_string()
    assert counted[2:] == ["User: third message"]


def test_trimmed_history_counts_messages_not_the_transcript(
    monkeypatch,
):
    conv = Conversation(context_length=40)
    contents = [
        f"message {i} " + " ".join(["word"] * 10) for i in range(20)
    ]
    for content in contents:
        conv.add("User", content)
    counted = _record_token_counts(monkeypatch)

    history = conv.return_history_as_string()

    assert all("\n\n" not in text for text in counted)
    full = "\n\n".join(f"User: {content}" for content in contents)
    assert full.endswith(history)
    assert history.endswith(contents[-1])
    assert count_tokens(history) <= 40


def test_trimmed_history_skips_messages_that_cannot_fit(monkeypatch):
    conv = Conversation(context_length=40)
    contents = [
        f"message {i} " + " ".join(["word"] * 10) for i in range(20)
    ]
    for content in contents:
        conv.add("User", content)
    counted = _record_token_counts(monkeypatch)

    conv.return_history_as_string()

    assert not any(contents[0] in text for text in counted)
    assert not any(contents[10] in text for text in counted)


def test_token_count_on_add_is_reused_by_history_reads(monkeypatch):
    counted = _record_token_counts(monkeypatch)
    conv = Conversation(token_count=True, context_length=10_000)
    message = conv.add("User", "first message")
    conv.add("Assistant", "second message")

    conv.return_history_as_string()
    conv.count_history_tokens()

    assert sorted(counted) == [
        "Assistant: second message",
        "User: first message",
    ]
    assert message["token_count"] == count_tokens(
        "User: first message"
    )


def test_token_count_cache_stays_bounded_after_updates():
    conv = Conversation(context_length=10_000)
    for i in range(5):
        conv.add("User", f"message {i}")
    conv.return_history_as_string()

    for i in range(50):
        conv.update(0, "User", f"edit {i}")
        conv.return_history_as_string()

    assert len(conv._token_count_cache) <= 2 * len(
        conv.conversation_history
    )
    lines = conv._format_messages()
    assert (
        conv.count_history_tokens()
        == sum(count_tokens(line) for line in lines) + len(lines) - 1
    )


def test_token_count_cache_prune_does_not_iterate_the_shared_cache():
    class AddsWhileIterated(dict):
        def items(self):
            for item in super().items():
                self[
                    ("model", f"added by another thread {len(self)}")
                ] = 1
                yield item

    conv = Conversation(context_length=10_000)
    conv.add("User", "kept message")
    conv._token_count_cache = AddsWhileIterated(
        {("model", f"stale line {i}"): 1 for i in range(4)}
    )

    conv.return_history_as_string()

    assert set(conv._token_count_cache) == {
        (conv.tokenizer_model_name, "User: kept message")
    }


def test_return_dict_final_returns_last_message_dict():
    conv = Conversation()
    conv.add("user", "First")
    conv.add("assistant", "Last")

    result = conv.return_dict_final()

    assert isinstance(result, dict)
    assert result["role"] == "assistant"
    assert result["content"] == "Last"


def test_every_output_type_handles_empty_conversation():
    conv = Conversation()

    results = {
        output_type: history_output_formatter(conv, output_type)
        for output_type in get_args(HistoryOutputType)
    }

    assert results["dict-final"] == {}
    assert results["list-final"] == []


def _tool_call(name, call_id="call_1", **arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _assert_calls_answered(messages):
    for index, message in enumerate(messages):
        expected = [c["id"] for c in message.get("tool_calls") or []]
        following = [
            m.get("tool_call_id")
            for m in messages[index + 1 : index + 1 + len(expected)]
        ]
        assert following == expected


def test_record_assistant_tool_call_and_result():
    conv = Conversation()
    conv.add("user", "read it")
    calls = conv.record_assistant(
        [_tool_call("read_file", file_path="a")]
    )
    conv.flush_tool_results(calls, {calls[0]["id"]: "contents"})

    assert [c["name"] for c in calls] == ["read_file"]
    assert [m["role"] for m in conv.to_messages()] == [
        "user",
        "assistant",
        "tool",
    ]
    assert conv.to_messages()[-1]["content"] == "contents"
    _assert_calls_answered(conv.to_messages())


def test_record_assistant_text_is_an_assistant_turn():
    conv = Conversation()

    assert conv.record_assistant("just talking") == []
    assert conv.to_messages() == [
        {"role": "assistant", "content": "just talking"}
    ]


def test_flush_tool_results_fills_missing_results():
    conv = Conversation()
    calls = conv.record_assistant(
        [
            _tool_call("grep", call_id="a"),
            _tool_call("f", call_id="b"),
        ]
    )
    conv.flush_tool_results(calls, {"a": "one"})

    assert [m["role"] for m in conv.to_messages()] == [
        "assistant",
        "tool",
        "tool",
    ]
    assert (
        "no result recorded for f"
        in conv.to_messages()[-1]["content"]
    )
    _assert_calls_answered(conv.to_messages())


def test_record_assistant_synthesises_a_missing_call_id():
    conv = Conversation()
    calls = conv.record_assistant(
        [{"function": {"name": "f", "arguments": "{}"}}]
    )
    conv.flush_tool_results(calls, {})

    assert calls[0]["id"]
    _assert_calls_answered(conv.to_messages())


def test_map_batch_results_per_call_and_combined():
    calls = [{"id": "a"}, {"id": "b"}]
    per_call, combined = {}, {}
    Conversation.map_batch_results(calls, ["one", "two"], per_call)
    Conversation.map_batch_results(calls, "both", combined)

    assert per_call == {"a": "one", "b": "two"}
    assert combined == {"a": "both", "b": "both"}


def test_to_messages_maps_roles_and_pairs_results():
    conv = Conversation(system_prompt="be brief", time_enabled=True)
    conv.add("Human", "earlier")
    conv.add("Human", "weather?")
    calls = conv.record_assistant(
        [_tool_call("get_weather", call_id="w1")], role="Bot"
    )
    conv.add("Tool Executor", "prose copy of the result")
    conv.add("Bot", "summary written before the result")
    conv.flush_tool_results(calls, {"w1": "sunny"})

    assert conv.to_messages("Bot", start=2) == [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": conv.conversation_history[3]["tool_calls"],
        },
        {"role": "tool", "tool_call_id": "w1", "content": "sunny"},
        {
            "role": "assistant",
            "content": "summary written before the result",
        },
    ]


@pytest.mark.parametrize(
    "arguments, sent",
    [
        ('{"path": "x.py", "content": "abc', "{}"),
        ('["x.py"]', "{}"),
        ("", "{}"),
        (None, "{}"),
        ('{"path": "x.py"}', '{"path": "x.py"}'),
    ],
)
def test_to_messages_sends_a_cut_off_call_with_empty_arguments(
    arguments, sent
):
    call = {
        "id": "w1",
        "type": "function",
        "function": {"name": "write", "arguments": arguments},
    }
    live, resumed = Conversation(), Conversation()
    live.flush_tool_results(
        live.record_assistant([call]), {"w1": "ERROR: cut off"}
    )
    resumed.conversation_history.extend(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
            },
            {
                "role": "tool",
                "tool_call_id": "w1",
                "content": "ERROR: cut off",
            },
        ]
    )

    for conv in (live, resumed):
        assistant, tool = conv.to_messages()
        assert assistant["tool_calls"] == [
            {**call, "function": {"name": "write", "arguments": sent}}
        ]
        assert tool["content"] == "ERROR: cut off"
        saved = conv.conversation_history[0]["tool_calls"][0]
        assert saved["function"]["arguments"] == arguments


def test_record_assistant_sends_a_non_text_reply_as_text():
    conv = Conversation()
    conv.record_assistant({"answer": 1})
    conv.record_assistant({"answer": 2}, role="Bot")

    assert conv.to_messages("Bot") == [
        {"role": "assistant", "content": "{'answer': 1}"},
        {"role": "assistant", "content": "{'answer': 2}"},
    ]
    assert conv.conversation_history[-1]["content"] == {"answer": 2}


def test_export_conversation_writes_the_named_json_file(tmp_path):
    conv = Conversation(conversations_dir=str(tmp_path))
    conv.add("User", "keep this")
    target = tmp_path / "backup.json"

    conv.export_conversation(str(target))

    fresh = Conversation(conversations_dir=str(tmp_path))
    fresh.import_conversation(target)
    assert fresh.conversation_history == conv.conversation_history

    text_export = tmp_path / "backup.txt"
    conv.export_conversation(str(text_export))
    with pytest.raises(ValueError, match="text export"):
        fresh.import_conversation(str(text_export))


class TestCommsChannelMirror:
    def test_adds_are_posted_and_system_rows_are_not(self, tmp_path):
        from swarms.structs.file_channel import FileChannel

        channel = FileChannel(tmp_path / "run.md")
        conv = Conversation(
            system_prompt="Be brief.", channel=channel
        )
        conv.add("User", "Report on EVs.")
        conv.add("System", "team roster")
        conv.add("Researcher", "Growth was 31%.")

        assert channel.messages() == [
            {"agent_name": "User", "content": "Report on EVs."},
            {
                "agent_name": "Researcher",
                "content": "Growth was 31%.",
            },
        ]

    def test_a_non_empty_channel_seeds_the_history_without_reposting(
        self, tmp_path
    ):
        from swarms.structs.file_channel import FileChannel

        channel = FileChannel(tmp_path / "run.md")
        channel.post("User", "Earlier task.")
        channel.post("Writer", "Earlier answer.")

        conv = Conversation(channel=channel)

        rows = [
            (m["role"], m["content"])
            for m in conv.conversation_history
        ]
        assert rows[-2:] == [
            ("User", "Earlier task."),
            ("Writer", "Earlier answer."),
        ]
        assert len(channel.messages()) == 2

    def test_reset_seeds_the_history_as_construction_does(
        self, tmp_path
    ):
        from swarms.structs.file_channel import FileChannel

        channel = FileChannel(tmp_path / "run.md")
        channel.post("User", "Earlier task.")
        settings = dict(
            system_prompt="Be brief.",
            rules="No jargon.",
            channel=channel,
        )
        conv = Conversation(**settings)
        conv.add("Writer", "An answer.")
        conv.add("System", "team roster")

        conv.reset()

        assert (
            conv.conversation_history
            == Conversation(**settings).conversation_history
        )
        assert conv.channel is channel
        assert len(channel.messages()) == 2


def test_truncate_memory_with_tokenizer_keeps_newest(monkeypatch):
    monkeypatch.setattr(
        conversation_module,
        "count_tokens",
        lambda text, model=None: len(text.split()),
    )
    conv = Conversation(context_length=7, autosave=False)
    for i in range(1, 6):
        conv.add("user", f"message number {i}")

    conv.truncate_memory_with_tokenizer()

    assert [m["content"] for m in conv.conversation_history] == [
        " 3",
        "message number 4",
        "message number 5",
    ]


def test_yaml_saves_use_the_c_emitter_and_load_back(
    monkeypatch, tmp_path
):
    yaml = pytest.importorskip("yaml")
    if not hasattr(yaml, "CDumper"):
        pytest.skip("PyYAML was built without libyaml")

    def pure_python_emitter(*args, **kwargs):
        raise AssertionError("used the pure-Python emitter")

    monkeypatch.setattr(yaml.Dumper, "__init__", pure_python_emitter)
    path = str(tmp_path / "history.yaml")
    conv = Conversation(
        autosave=True, export_method="yaml", save_filepath=path
    )
    conv.add("user", "h\u00e9llo: 'quoted'\n\n  - list \U0001f600")
    conv.add("assistant", {"answer": [1, 2.5, None, True]})

    loaded = Conversation(autosave=False)
    loaded.load_from_yaml(path)

    assert loaded.conversation_history == conv.conversation_history
    assert yaml.safe_load(conv.to_yaml()) == conv.conversation_history


def test_yaml_save_keeps_a_lone_surrogate(tmp_path):
    path = tmp_path / "history.yaml"
    conv = Conversation(
        autosave=True, export_method="yaml", save_filepath=str(path)
    )

    conv.add("user", "broken \ud83d emoji")

    assert "broken \\uD83D emoji" in path.read_text()
