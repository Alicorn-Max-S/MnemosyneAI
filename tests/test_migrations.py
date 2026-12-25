"""Upgrading databases that earlier versions of Mnemosyne wrote."""

import os
import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from mnemosyne.config import MIGRATION_BACKUP_DAYS, SCHEMA_VERSION
from mnemosyne.db import migrations
from mnemosyne.db.migrations import SchemaVersionError, backup_path
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.dedup import DedupProcessor

_VERSION_1 = Path(__file__).parent / "fixtures" / "version_1.sql"


@pytest.fixture
def old(tmp_path: Path) -> Iterator[Path]:
    """A version 1 database as commit 829fb48 wrote it."""
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(_VERSION_1.read_text())
    yield path


async def _open(path: Path) -> SQLiteStore:
    """Open a database with the current code."""
    store = SQLiteStore(str(path))
    await store.initialize()
    return store


def _query(path: Path, sql: str) -> list[tuple]:
    """Run a query on a database file."""
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


def _execute(path: Path, sql: str) -> None:
    """Change a database file."""
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
        db.commit()


_VERSION = "SELECT value FROM config WHERE key = 'schema_version'"
_STATE = """SELECT content, evidence_count, canonical_note_id IS NULL, is_invalidated
            FROM notes JOIN peers ON peers.id = notes.peer_id
            WHERE peers.name = 'me' AND content LIKE ? ORDER BY notes.rowid"""


async def _state(store: SQLiteStore, content: str) -> list[tuple]:
    """Return (content, evidence, stands alone, invalidated) of matching notes."""
    cursor = await store._db.execute(_STATE, (content,))
    return [tuple(row) for row in await cursor.fetchall()]


async def test_keeps_every_note_and_backs_up(old):
    contents = _query(old, "SELECT id, content, created_at FROM notes ORDER BY id")
    store = await _open(old)
    await store.close()

    assert _query(old, _VERSION) == [(str(SCHEMA_VERSION),)]
    assert _query(old, "SELECT id, content, created_at FROM notes ORDER BY id") == contents
    backup = Path(backup_path(str(old), 1))
    assert _query(backup, _VERSION) == [("1",)]
    assert _query(backup, "SELECT id, content, created_at FROM notes ORDER BY id") == contents
    assert _query(backup, "PRAGMA integrity_check") == [("ok",)]
    assert [p.name for p in old.parent.glob("*.partial*")] == []


async def test_upgraded_schema_equals_a_new_one(old, tmp_path):
    for path in (old, tmp_path / "new.db"):
        await (await _open(path)).close()
    schema = "SELECT name, type FROM sqlite_master ORDER BY name"
    assert _query(old, schema) == _query(tmp_path / "new.db", schema)
    for (name, kind) in _query(old, schema):
        if kind == "table":
            columns = f"SELECT name FROM pragma_table_info('{name}') ORDER BY name"
            assert _query(old, columns) == _query(tmp_path / "new.db", columns)


async def test_search_finds_other_forms_of_a_word(old):
    store = await _open(old)
    peer = (await store.list_peers())[0]
    found = [note.content for note, _ in await store.fts_search('"hikes"', peer.id)]
    assert found == ["I love hiking in the mountains"]
    # The triggers work on the rebuilt index as well.
    note = await store.create_note(peer.id, "I collect lighthouses")
    assert await store.fts_search_ranked('"lighthouse"', peer.id) == [note.id]
    await store.delete_note(note.id)
    assert await store.fts_search_ranked('"lighthouse"', peer.id) == []
    await store.close()


async def test_undoes_similarity_merges(old):
    store = await _open(old)
    # A chain: $900 was merged into $1400, and that into $1600.
    assert await _state(store, "My rent%") == [
        ("My rent is $900 a month", 1, 1, 0),
        ("My rent is $1400 a month", 1, 1, 0),
        ("My rent is $1600 a month", 1, 1, 0),
    ]
    assert [row[1:] for row in await _state(store, "my % is a vet%")] == [(1, 1, 0)] * 3

    peer = (await store.list_peers())[0]
    waiting = {n.content for n in await store.get_buffered_notes(peer.id)}
    assert {"My rent is $900 a month", "My brother is a vet"} <= waiting
    await DedupProcessor(store).run(peer.id)
    # Only the exact repeat is merged again.
    assert [row[1:3] for row in await _state(store, "my % is a vet%")] == [(2, 1), (1, 1), (1, 0)]
    undreamed = {n.content for n in await store.get_canonical_notes(peer.id, undreamed_only=True)}
    assert "My brother is a vet" in undreamed
    assert "My sister is a vet" not in undreamed  # the Dreamer has seen this one
    await store.close()


async def test_a_correction_covers_its_exact_copies_only(old):
    # The other person says the words that the first one corrected.
    store = await _open(old)
    assert [row[3] for row in await _state(store, "Peanuts make me ill")] == [1, 1]
    cursor = await store._db.execute(
        "SELECT DISTINCT invalidated_by FROM notes WHERE content = 'Peanuts make me ill'"
    )
    (replacement,), = await cursor.fetchall()
    assert (await store.get_note(replacement)).content == "Walnuts make me ill"
    other = (await store.list_peers())[1]
    live = [n for n in await store.list_notes(other.id) if not n.is_invalidated]
    assert sorted(n.content for n in live) == [
        "I live in Berlin", "I play the cello", "I play the cello",
    ]
    await store.close()


async def test_said_again_after_the_correction_stays_live(old):
    _execute(old, """INSERT INTO notes (id, peer_id, content)
                     SELECT 'later', id, 'Peanuts make me ill' FROM peers WHERE name = 'me'""")
    store = await _open(old)
    assert not (await store.get_note("later")).is_invalidated
    await store.close()


async def test_exact_merges_stay(old):
    store = await _open(old)
    other = (await store.list_peers())[1]
    cello = [n for n in await store.list_notes(other.id) if "cello" in n.content]
    assert sorted(n.evidence_count for n in cello) == [1, 2]
    assert sum(n.canonical_note_id is not None for n in cello) == 1
    await store.close()


async def test_a_chain_that_was_never_flattened(old):
    _execute(old, """UPDATE notes SET canonical_note_id =
                         (SELECT id FROM notes WHERE content = 'My rent is $1400 a month')
                     WHERE content = 'My rent is $900 a month'""")
    store = await _open(old)
    assert [row[1:] for row in await _state(store, "My rent%")] == [(1, 1, 0)] * 3
    await store.close()


async def test_a_failing_step_changes_nothing(old, monkeypatch):
    before = _query(old, "SELECT * FROM notes ORDER BY id")

    async def _breaks(db) -> None:
        """Do the real work, then fail."""
        await migrations._to_version_2(db)
        raise RuntimeError("no luck")

    with monkeypatch.context() as patch:
        patch.setitem(migrations.MIGRATIONS, 2, _breaks)
        with pytest.raises(RuntimeError, match="no luck"):
            await _open(old)
    assert _query(old, _VERSION) == [("1",)]
    assert _query(old, "SELECT * FROM notes ORDER BY id") == before
    assert "porter" not in _query(
        old, "SELECT sql FROM sqlite_master WHERE name = 'notes_fts'"
    )[0][0]

    await (await _open(old)).close()  # the next start succeeds
    assert _query(old, _VERSION) == [(str(SCHEMA_VERSION),)]


async def test_a_newer_database_is_refused(old):
    _execute(old, "UPDATE config SET value = '99' WHERE key = 'schema_version'")
    with pytest.raises(SchemaVersionError):
        await _open(old)
    assert _query(old, _VERSION) == [("99",)]
    assert not list(old.parent.glob("*.bak"))


async def test_a_database_without_later_columns_and_tables(old):
    """Version 1 gained columns and tables over time without a new number."""
    with closing(sqlite3.connect(old)) as db:
        db.executescript("""
            DROP INDEX idx_notes_is_invalidated;
            ALTER TABLE notes DROP COLUMN is_invalidated;
            ALTER TABLE notes DROP COLUMN dreamed_at;
            ALTER TABLE task_queue DROP COLUMN next_attempt_at;
            DROP TABLE feedback_events;
            DELETE FROM config;
        """)
    store = await _open(old)
    peer = (await store.list_peers())[0]
    assert await store.count_notes(peer.id) > 0
    await store.create_feedback_event(peer.id, [], "thumbs_up", query="why")
    await store.close()


async def test_a_new_database_needs_no_backup(tmp_path):
    for _ in range(2):
        await (await _open(tmp_path / "new.db")).close()
    assert _query(tmp_path / "new.db", _VERSION) == [(str(SCHEMA_VERSION),)]
    assert not list(tmp_path.glob("*.bak"))


async def test_old_backups_are_deleted(old):
    await (await _open(old)).close()
    backup = Path(backup_path(str(old), 1))
    unrelated = old.parent / "other.db.v1.bak"
    shutil.copy(backup, unrelated)
    await (await _open(old)).close()
    assert backup.exists()

    too_old = time.time() - (MIGRATION_BACKUP_DAYS + 1) * 86400
    for path in (backup, unrelated):
        os.utime(path, (too_old, too_old))
    await (await _open(old)).close()
    assert not backup.exists()
    assert unrelated.exists()
