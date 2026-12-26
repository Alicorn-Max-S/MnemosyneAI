"""Reading exports: only what was typed or answered, in the version the user ended on."""

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from mnemosyne.importer.chatgpt_export import ChatGPTAdapter
from mnemosyne.importer.claude_export import ClaudeAdapter
from mnemosyne.importer.jsonl import JsonlAdapter
from mnemosyne.importer.runner import find_adapter
from mnemosyne.importer.source import UnreadableExport, read_time

_FIXTURES = Path(__file__).parent / "fixtures"


def _said(conversation) -> list[tuple[str, str]]:
    """Return who said what."""
    return [(m.role, m.content) for m in conversation.messages]


def test_claude_gives_the_final_version_and_only_text():
    adapter = ClaudeAdapter()
    lighthouse, files, old, empty, tea = adapter.parse(_FIXTURES / "claude_export.json")
    # l3-old and its answer are from before an edit. Thinking, tools, files, voice notes
    # and what the app itself put into the message are left out.
    assert _said(lighthouse) == [
        ("user", "I collect model lighthouses"),
        ("assistant", "How many do you have?\n\nI found a shop."),
        ("user", "I have twelve of them"),
        ("assistant", "Twelve is a lot."),
    ]
    assert (lighthouse.source_id, lighthouse.title) == ("conv-lighthouse", "Lighthouse holiday")
    assert lighthouse.started_at == lighthouse.messages[0].created_at == "2025-06-20T09:00:00.123Z"
    # The text field counts only where there are no blocks at all.
    assert _said(files) == [("user", ""), ("assistant", "A nice picture.")]
    assert _said(old) == [("user", "I play the bassoon"), ("assistant", "")]
    assert empty.messages == []
    # A conversation without a time, a message without one, and one from nobody.
    assert _said(tea) == [("user", "I only drink green tea")]
    assert adapter.skipped == 3


def test_nothing_else_of_the_export_comes_along():
    text = str([list(kind().parse(_FIXTURES / name)) for kind, name in (
        (ClaudeAdapter, "claude_export.json"), (ChatGPTAdapter, "chatgpt_export.json"),
        (JsonlAdapter, "chat.jsonl"),
    )])
    for word in ("SUMMARY", "INJECTED", "HIDDEN", "TOOL", "VOICE", "ATTACHED", "FILE", "DOCUMENT",
                 "TEXT-FIELD", "SYSTEM", "NO-TIME", "ABANDONED", "THOUGHT", "not supported"):
        assert word not in text


def test_chatgpt_follows_the_current_node():
    adapter = ChatGPTAdapter()
    (kites,) = adapter.parse(_FIXTURES / "chatgpt_export.json")
    assert _said(kites) == [
        ("user", "I fly kites"), ("assistant", "In which wind?"), ("assistant", ""),
        ("user", "Only in a light breeze"),
    ]
    assert kites.started_at == "2025-06-20T09:00:00.500Z" and adapter.skipped == 1


def test_jsonl_groups_lines_and_names_messages_by_place():
    adapter = JsonlAdapter()
    bread, juggling = adapter.parse(_FIXTURES / "chat.jsonl")
    assert [(m.source_id, m.content, m.created_at) for m in bread.messages] == [
        ("a:1", "I bake rye bread", "2025-07-01T10:00:00.000Z"),
        ("a:3", "With seeds?", "2025-07-01T10:00:09.000Z"),  # the bad line keeps its place
    ]
    assert (bread.title, juggling.messages[0].source_id) == ("Bread", "own-id")
    assert adapter.skipped == 3


@pytest.mark.parametrize("value", [None, "", 0, True, "yesterday", [], float("inf"), 1e20])
def test_a_missing_or_bad_time_is_never_replaced_by_now(value):
    with pytest.raises(ValueError):
        read_time(value)


def test_a_zip_a_folder_and_numbered_files_are_read(tmp_path):
    fixture = _FIXTURES / "claude_export.json"
    with zipfile.ZipFile(tmp_path / "export.zip", "w") as archive:
        archive.write(fixture, "data/conversations.json")
        archive.writestr("data/users.json", "[1]")
    folder = tmp_path / "folder"
    folder.mkdir()
    shutil.copy(fixture, folder / "conversations-000.json")
    shutil.copy(tmp_path / "export.zip", folder / "conversations-001.zip")
    assert len(list(ClaudeAdapter().parse(tmp_path / "export.zip"))) == 5
    assert len(list(ClaudeAdapter().parse(folder))) == 10
    assert find_adapter(tmp_path / "export.zip")[0] == find_adapter(folder)[0] == "claude"


def test_the_kind_is_found_out_and_a_wrong_one_is_refused(tmp_path):
    for name, kind in (("claude_export.json", "claude"), ("chatgpt_export.json", "chatgpt"),
                       ("chat.jsonl", "jsonl")):
        assert find_adapter(_FIXTURES / name)[0] == kind
    with pytest.raises(UnreadableExport, match="does not look like an export from chatgpt"):
        find_adapter(_FIXTURES / "claude_export.json", "chatgpt")
    with pytest.raises(UnreadableExport, match="no file"):
        find_adapter(tmp_path / "gone.zip")
    for text in ("{\"chat_messages\": 1}", "[{\"chat_messages\": "):
        (tmp_path / "conversations.json").write_text(text)
        with pytest.raises(UnreadableExport):
            list(ClaudeAdapter().parse(tmp_path / "conversations.json"))


def test_a_circle_of_parents_ends(tmp_path):
    raw = json.loads((_FIXTURES / "claude_export.json").read_text())[:1]
    raw[0]["chat_messages"][0]["parent_message_uuid"] = "l4"
    (tmp_path / "conversations.json").write_text(json.dumps(raw))
    (found,) = ClaudeAdapter().parse(tmp_path / "conversations.json")
    assert len(found.messages) == 4
