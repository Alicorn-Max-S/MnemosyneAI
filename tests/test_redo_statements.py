"""The script that lets the Dreamer write its statements again."""

import subprocess
import sys
from pathlib import Path

from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import NewNote
from mnemosyne.vectors.notes import when_vector_id
from mnemosyne.vectors.zvec_store import ZvecStore

SCRIPT = Path(__file__).parent.parent / "scripts" / "redo_statements.py"


async def test_only_what_the_user_did_not_correct_is_written_again(tmp_path):
    path = tmp_path / "mnemosyne.db"
    store = SQLiteStore(str(path))
    await store.initialize()
    peer = await store.create_peer("me")
    read = {"dreamed_at": "2026-03-03T00:00:00Z"}

    async def _note(content: str, **fields: object):
        created_at = fields.pop("created_at", "2026-03-02T12:00:00Z")
        note, = await store.create_notes(peer.id, [NewNote(content=content, **fields)], created_at=created_at)
        return note

    said, unread = await _note("nuts are out"), await _note("crab is out")
    gone = await _note("bus is late", durability="ephemeral", emotional_weight=0.1, created_at="2020-03-02T12:00:00Z")
    for note in (said, gone):
        await store.update_note(note.id, **read)
    inferred = {"note_type": "inference", "statement_kind": "fact"}
    wrong, plain = await _note("The user hates nuts.", **inferred), await _note("The user avoids nuts.", **inferred)
    for s in (wrong, plain):
        await store.create_link(s.id, said.id, "derived_from", metadata={"quote": said.content})
    fixed = await _note("I love nuts", trust="user", correction_of=wrong.id)
    await store.supersede_note(wrong.id, fixed.id, wrong.content)
    corrected = [s.id for s, _ in await store.get_corrected_statements(peer.id)]
    assert corrected == [wrong.id]
    await store.close()
    vectors = ZvecStore(str(tmp_path))
    ids = [said.id, wrong.id, plain.id, when_vector_id(plain.id)]
    vectors.insert_batch([(i, [1.0] + [0.0] * 383) for i in ids])
    vectors.close()

    def _run(*args: str) -> str:
        return subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), *args],
                              capture_output=True, text=True, check=True, cwd=SCRIPT.parent.parent).stdout

    assert "Would remove 1 statements. 1 notes" in _run()
    assert not list(tmp_path.glob("*.bak"))
    assert "Removed 1 statements. 1 notes" in _run("--yes")
    assert len(list(tmp_path.glob("*.bak"))) == 1

    store = SQLiteStore(str(path))
    await store.initialize()
    kept = await store.get_notes_by_ids([n.id for n in (said, unread, gone, wrong, plain, fixed)])
    assert set(kept) == {n.id for n in (said, unread, gone, wrong, fixed)}
    assert kept[said.id].dreamed_at is None and kept[gone.id].dreamed_at is not None
    assert kept[said.id].content == "nuts are out"
    assert [s.id for s, _ in await store.get_corrected_statements(peer.id)] == [wrong.id]
    await store.close()

    vectors = ZvecStore(str(tmp_path))
    found = set(vectors.fetch(ids))
    vectors.close()
    assert found == {said.id, wrong.id}
