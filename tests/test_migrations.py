"""Upgrading databases that earlier versions of Mnemosyne wrote."""

import json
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
from tests.reactions import react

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
    # What the old Peer Card used stays in old databases. Nothing reads it any more.
    left_over = {("peer_profiles", "table"), ("sqlite_autoindex_peer_profiles_1", "index")}
    schema = "SELECT name, type FROM sqlite_master"
    new = set(_query(tmp_path / "new.db", schema))
    assert set(_query(old, schema)) - new == left_over and not new - set(_query(old, schema))
    for name, kind in new:
        if kind == "table":
            columns = f"SELECT name FROM pragma_table_info('{name}')"
            extra = {("static_profile",), ("profile_updated_at",)} if name == "peers" else set()
            assert set(_query(old, columns)) == set(_query(tmp_path / "new.db", columns)) | extra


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


# ── Version 3 ───────────────────────────────────────────────────────


def _add_message(path: Path, message_id: str, text: str, *notes: str, role: str = "user") -> None:
    """Add a message from May with notes that version 1 wrote a day later."""
    with closing(sqlite3.connect(path)) as db:
        (peer,), = db.execute("SELECT id FROM peers WHERE name = 'me'")
        (session,), = db.execute("SELECT id FROM sessions ORDER BY id LIMIT 1")
        db.execute(
            """INSERT INTO messages (id, session_id, peer_id, role, content, created_at)
               VALUES (?, ?, ?, ?, ?, '2026-05-01T08:00:00.000Z')""",
            (message_id, session, peer, role, text),
        )
        for i, note in enumerate(notes):
            db.execute(
                """INSERT INTO notes (id, peer_id, session_id, source_message_id, content,
                                      created_at, zvec_id)
                   VALUES (?, ?, ?, ?, ?, '2026-05-02T09:00:00.000Z', 'x')""",
                (f"{message_id}-{i}", peer, session, message_id, note),
            )
        db.commit()


def _tasks(path: Path, task_type: str) -> list[dict]:
    """Return the payloads of the pending tasks of one type."""
    return [json.loads(raw) for (raw,) in _query(
        path, f"SELECT payload FROM task_queue WHERE task_type = '{task_type}' ORDER BY rowid"
    )]


async def _upgrade(path: Path) -> None:
    await (await _open(path)).close()


async def test_notes_get_their_place_and_time_in_the_message(old):
    text = "Hi! I moved to Oslo."
    _add_message(old, "exact", text, text, "I moved to Oslo")
    await _upgrade(old)
    assert _query(old, """SELECT source_start, source_end, passage_start, passage_end, created_at, trust,
                                 is_invalidated
                          FROM notes WHERE source_message_id = 'exact' ORDER BY id""") == [
        (0, len(text), None, None, "2026-05-01T08:00:00.000Z", "user", 0),
        (4, 19, 0, len(text), "2026-05-01T08:00:00.000Z", "user", 0),
    ]
    assert not [t for t in _tasks(old, "derive") if t["message_id"] == "exact"]
    # Notes without a message are left as they are.
    assert _query(old, """SELECT DISTINCT trust, source_start FROM notes
                          WHERE source_message_id IS NULL ORDER BY trust""") == [
        ("agent", None), ("user", None),
    ]


async def test_a_rewritten_note_stays_until_its_message_is_extracted_again(old):
    _add_message(old, "m1", "Where do you live?", role="assistant")
    _add_message(old, "m2", "hold on")
    _add_message(old, "m3", "In which city, I mean", role="assistant")
    _add_message(old, "m4", "Oslo, with a cat", "User lives in Oslo", "a cat")
    _add_message(old, "m5", "a later turn")
    await _upgrade(old)
    (task,) = [t for t in _tasks(old, "derive") if t["message_id"] == "m4"]
    assert task["earlier_note_ids"] == ["m4-0", "m4-1"]
    assert [t["content"] for t in task["preceding_turns"]] == ["hold on", "In which city, I mean"]
    assert task["content"] == "Oslo, with a cat"
    assert task.keys() >= {"session_id", "peer_id"}
    assert _query(old, "SELECT is_invalidated, source_start FROM notes WHERE id LIKE 'm4-%'") == [
        (0, None), (0, 11),
    ]


async def test_a_message_with_a_corrected_note_is_never_queued(old):
    _add_message(old, "m", "Berlin, at Acme", "User lives in Berlin", "User works at Acme")
    _execute(old, "UPDATE notes SET is_invalidated = 1, invalidated_by = 'z' WHERE id = 'm-0'")
    await _upgrade(old)
    assert not [t for t in _tasks(old, "derive") if t["message_id"] == "m"]
    assert _query(old, "SELECT is_invalidated FROM notes WHERE id = 'm-1'") == [(0,)]


async def test_an_unfinished_task_is_not_doubled(old):
    _add_message(old, "m", "Oslo, with a cat", "User lives in Oslo")
    _execute(old, """INSERT INTO task_queue (id, task_type, payload, status)
                     VALUES ('t', 'derive', '{"message_id": "m"}', 'processing')""")
    await _upgrade(old)
    assert [t for t in _tasks(old, "derive") if t["message_id"] == "m"] == [
        {"message_id": "m", "earlier_note_ids": ["m-0"]}
    ]


async def test_old_messages_are_searchable_at_once_and_queued_for_vectors(old):
    _add_message(old, "said", "The walrus sleeps")
    _add_message(old, "reply", "Every walrus does", role="assistant")
    store = await _open(old)
    peer = (await store.list_peers())[0]
    assert [m.id for m, _ in await store.search_messages('"walrus"', peer.id, 5)] == ["said"]
    assert (await store.get_message("reply")).trust == "agent"
    await store.close()
    queued = {t["message_id"] for t in _tasks(old, "index_message")}
    assert "said" in queued and "reply" not in queued
    # Also for the old inference, which version 4 invalidated since. The task skips it.
    live = {i for (i,) in _query(old, """SELECT id FROM notes WHERE source_message_id IS NULL
                                         AND (is_invalidated = 0 OR note_type = 'inference')""")}
    assert {i for t in _tasks(old, "index_notes") for i in t["note_ids"]} == live
    assert _query(old, "SELECT DISTINCT priority FROM task_queue WHERE task_type LIKE 'index%'") == [
        (-1,)
    ]


async def test_a_backup_cut_off_by_a_crash_is_deleted_too(old):
    leftover = Path(f"{backup_path(str(old), 1)}.partial")
    leftover.write_text("every memory")
    too_old = time.time() - (MIGRATION_BACKUP_DAYS + 1) * 86400
    _execute(old, "UPDATE config SET value = value")
    await _upgrade(old)
    assert not leftover.exists()  # overwritten by the next backup of that version
    leftover.write_text("every memory")
    await _upgrade(old)
    assert leftover.exists()
    os.utime(leftover, (too_old, too_old))
    await _upgrade(old)
    assert not leftover.exists()


async def test_old_and_new_notes_are_found_by_both_their_texts(old):
    _add_message(old, "m", "I live in Bergen", "I live in Bergen")
    store = await _open(old)
    peer_id = (await store.get_note("m-0")).peer_id
    assert await store.fts_search_ranked('"bergen"', peer_id) == ["m-0"]
    await store.update_note("m-0", clear_text="I live in Bergen, Norway")
    assert await store.fts_search_ranked('"norway"', peer_id) == ["m-0"]
    await store.close()


# ── Version 4 ───────────────────────────────────────────────────────


_ADD_NOTE = """INSERT INTO notes (id, peer_id, content, note_type, provenance, correction_of,
                                  is_invalidated, invalidated_by, dreamed_at)
               SELECT '{}', id, '{}', '{}', '{}', {}, {}, {}, '2026-05-01' FROM peers
               WHERE name = 'me'"""


async def test_the_dreamer_starts_over_and_its_old_conclusions_go(old):
    _execute(old, _ADD_NOTE.format("said", "I row", "observation", "organic", "NULL", 0, "NULL"))
    _execute(old, _ADD_NOTE.format("guess", "The user rows", "inference", "inferred", "NULL", 0, "NULL"))
    _execute(old, "UPDATE peers SET static_profile = '{\"identity\": [\"Kim\"]}'")
    await _upgrade(old)
    assert _query(old, "SELECT dreamed_at, is_invalidated FROM notes WHERE id = 'said'") == [(None, 0)]
    assert _query(old, "SELECT COUNT(*) FROM notes WHERE note_type = 'inference' AND is_invalidated = 0") == [(0,)]
    assert _query(old, "SELECT DISTINCT static_profile FROM peers") == [(None,)]
    assert _query(old, "SELECT DISTINCT statement_kind, card_section FROM notes") == [(None, None)]


async def test_what_the_user_typed_over_an_old_conclusion_is_kept(old):
    """Version 1 stored a correction of an inference as an inference."""
    _execute(old, _ADD_NOTE.format("guess", "The user rows", "inference", "inferred", "NULL", 1, "'fixed'"))
    _execute(old, _ADD_NOTE.format("fixed", "I only rowed once", "inference", "user_confirmed", "'guess'", 0, "NULL"))
    await _upgrade(old)
    assert _query(old, """SELECT note_type, trust, is_invalidated, dreamed_at FROM notes
                          WHERE id = 'fixed'""") == [("observation", "user", 0, None)]
    assert _query(old, "SELECT is_invalidated, invalidated_by FROM notes WHERE id = 'guess'") == [
        (1, "fixed")
    ]


async def test_conflicts_without_quotes_are_dropped(old):
    ids = [i for (i,) in _query(old, "SELECT id FROM notes WHERE is_invalidated = 0 LIMIT 3")]
    for n, quotes in enumerate(("{}", '{"old_quote": "a"}'), start=1):
        _execute(old, f"""INSERT INTO links (id, source_note_id, target_note_id, link_type, metadata)
                          VALUES ('l{n}', '{ids[0]}', '{ids[n]}', 'contradicts', '{quotes}')""")
    others = _query(old, "SELECT id FROM links WHERE link_type != 'contradicts' ORDER BY id")
    await _upgrade(old)
    assert _query(old, "SELECT id FROM links WHERE link_type = 'contradicts'") == [("l2",)]
    assert _query(old, "SELECT id FROM links WHERE link_type != 'contradicts' ORDER BY id") == others


# ── From version 4 ──────────────────────────────────────────────────

_VERSION_4 = Path(__file__).parent / "fixtures" / "version_4.sql"


@pytest.fixture
def four(tmp_path: Path) -> Iterator[Path]:
    """A version 4 database as commit d9f0147 wrote it."""
    path = tmp_path / "four.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(_VERSION_4.read_text())
    yield path


async def test_version_4_keeps_everything_and_gains_the_unclear_words(four, tmp_path):
    tables = [name for name, in _query(four, """SELECT name FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE '%_fts%' AND name NOT IN ('config')""")]
    columns = {t: ", ".join(f'"{c}"' for c, in _query(four, f"SELECT name FROM pragma_table_info('{t}')"))
               for t in tables}
    before = {t: _query(four, f"SELECT {columns[t]} FROM {t} ORDER BY rowid") for t in tables}
    assert len(before["notes"]) == 11 and len(before["links"]) >= 2

    store = await _open(four)
    assert _query(four, _VERSION) == [(str(SCHEMA_VERSION),)]
    after = {t: _query(four, f"SELECT {columns[t]} FROM {t} ORDER BY rowid") for t in tables}
    assert after == before  # not one row changed or was queued for a model
    peer, = await store.list_peers()
    notes = await store.list_notes(peer.id)
    assert all(n.unclear == [] for n in notes)
    assert {"I'm saving for a new roof"} == {n.clear_text for n in notes} - {None}
    assert len(await store.fts_search_ranked('"roof"', peer.id)) == 2
    assert [s.content for s in await store.get_statements(peer.id)] == ["The user is allergic to walnuts."]
    await store.close()

    await (await _open(tmp_path / "new.db")).close()
    schema = "SELECT name, type FROM sqlite_master"
    assert set(_query(four, schema)) == set(_query(tmp_path / "new.db", schema))
    backup = Path(backup_path(str(four), 4))
    assert _query(backup, _VERSION) == [("4",)]


async def test_version_1_also_gains_them(old):
    count = _query(old, "SELECT COUNT(*) FROM notes")
    await (await _open(old)).close()
    assert _query(old, "SELECT COUNT(*) FROM notes") == count
    assert _query(old, "SELECT DISTINCT unclear FROM notes") == [("[]",)]


# ── Version 6 ───────────────────────────────────────────────────────


def _leave_deleted_text(path: Path) -> None:
    """Delete text the way older versions did, so that it stays in free pages."""
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA secure_delete = OFF")
        db.execute("CREATE TABLE scratch (text TEXT)")
        db.executemany("INSERT INTO scratch VALUES (?)", [("zyxoquark " * 50,)] * 200)
        db.commit()
        db.execute("DROP TABLE scratch")
        db.commit()
    assert b"zyxoquark" in path.read_bytes()


async def test_version_6_rewrites_the_file_without_its_deleted_text(four):
    _leave_deleted_text(four)
    order = "SELECT id FROM messages ORDER BY rowid"
    before = _query(four, order)
    store = await _open(four)
    peer, = await store.list_peers()
    assert len(await store.fts_search_ranked('"roof"', peer.id)) == 2
    assert await store.search_messages('"roof"', peer.id, 5)
    await store.close()
    assert not any(b"zyxoquark" in p.read_bytes() for p in four.parent.glob(f"{four.name}*")
                   if ".bak" not in p.name)
    assert _query(four, order) == before
    assert _query(four, "SELECT * FROM config WHERE key = 'needs_compacting'") == []


async def test_a_file_in_use_is_clean_after_the_next_start(four):
    _leave_deleted_text(four)
    with closing(sqlite3.connect(four)) as reader:
        reader.execute("PRAGMA journal_mode = WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM notes").fetchone()
        store = await _open(four)
        await store.close()
        reader.rollback()
    assert _query(four, _VERSION) == [(str(SCHEMA_VERSION),)]
    await (await _open(four)).close()
    assert b"zyxoquark" not in four.read_bytes()


async def test_a_failed_rewrite_keeps_the_store_usable_and_is_repeated(four, monkeypatch):
    _leave_deleted_text(four)
    store = SQLiteStore(str(four))
    real = migrations.aiosqlite.Connection.execute

    async def _full(self, sql, *args):
        if sql == "VACUUM":
            raise sqlite3.OperationalError("database or disk is full")
        return await real(self, sql, *args)

    monkeypatch.setattr(migrations.aiosqlite.Connection, "execute", _full)
    await store.initialize()
    assert len(await store.list_peers()) == 1
    await store.close()
    monkeypatch.undo()
    await (await _open(four)).close()
    assert b"zyxoquark" not in four.read_bytes()


async def test_an_old_backup_goes_with_the_files_next_to_it(tmp_path):
    path = tmp_path / "m.db"
    await (await _open(path)).close()
    names = ["m.db.v1.bak", "m.db.v1.bak-wal", "m.db.v1.bak-shm"]
    for name in names:
        (tmp_path / name).write_text("x")
    long_ago = time.time() - (MIGRATION_BACKUP_DAYS + 1) * 86400
    os.utime(tmp_path / names[0], (long_ago, long_ago))  # the others were touched today
    (tmp_path / "m.db.v5.bak").write_text("x")
    (tmp_path / "m.db.v5.bak-shm").write_text("x")
    await (await _open(path)).close()
    assert sorted(p.name for p in tmp_path.glob("*.bak*")) == ["m.db.v5.bak", "m.db.v5.bak-shm"]


async def test_a_source_id_is_stored_once_per_person_and_source(tmp_path):
    store = await _open(tmp_path / "m.db")
    one, two = await store.create_peer("one"), await store.create_peer("two")
    sql = "INSERT INTO sessions (id, peer_id, source, source_id) VALUES (?, ?, ?, ?)"
    async with store.transaction():
        for i, row in enumerate([(one.id, "claude", "a"), (two.id, "claude", "a"),
                                 (one.id, "jsonl", "a"), (one.id, None, None), (one.id, None, None)]):
            await store.connection.execute(sql, (str(i), *row))
    with pytest.raises(sqlite3.IntegrityError):
        async with store.transaction():
            await store.connection.execute(sql, ("x", one.id, "claude", "a"))
    await store.close()


async def test_version_7_keeps_its_reactions_and_gains_the_mark_for_the_distiller(tmp_path):
    path = tmp_path / "seven.db"
    store = await _open(path)
    peer = await store.create_peer("me")
    note = await react(store, peer.id, "Use python3")
    await store.close()
    for column in ("distilled_at", "confirmed_at"):
        _execute(path, f"ALTER TABLE behavioral_notes DROP COLUMN {column}")
    for column in ("outcome_message_id", "outcome_quote"):
        _execute(path, f"ALTER TABLE notes DROP COLUMN {column}")
    _execute(path, "UPDATE config SET value = '7' WHERE key = 'schema_version'")

    await (await _open(path)).close()
    assert _query(path, _VERSION) == [(str(SCHEMA_VERSION),)]
    assert _query(path, "SELECT id, lesson, distilled_at FROM behavioral_notes") == [
        (note, "Use python3", None)]


async def test_version_8_keeps_its_notes_and_gains_the_outcome(tmp_path):
    path = tmp_path / "eight.db"
    store = await _open(path)
    peer = await store.create_peer("me")
    note = await store.create_note(peer.id, "I like tea")
    await store.close()
    for column in ("outcome_message_id", "outcome_quote"):
        _execute(path, f"ALTER TABLE notes DROP COLUMN {column}")
    _execute(path, "ALTER TABLE behavioral_notes DROP COLUMN confirmed_at")
    _execute(path, "UPDATE config SET value = '8' WHERE key = 'schema_version'")

    await (await _open(path)).close()
    assert _query(path, _VERSION) == [(str(SCHEMA_VERSION),)]
    assert _query(path, "SELECT id, content, outcome_message_id, outcome_quote FROM notes") == [
        (note.id, "I like tea", None, None)]


async def test_version_9_keeps_its_conclusions_and_gains_the_confirmation(tmp_path):
    path = tmp_path / "nine.db"
    store = await _open(path)
    peer = await store.create_peer("me")
    note = await react(store, peer.id, "Use python3")
    await store.close()
    _execute(path, "ALTER TABLE behavioral_notes DROP COLUMN confirmed_at")
    _execute(path, "UPDATE config SET value = '9' WHERE key = 'schema_version'")

    await (await _open(path)).close()
    assert _query(path, _VERSION) == [(str(SCHEMA_VERSION),)]
    assert _query(path, "SELECT id, lesson, confirmed_at FROM behavioral_notes") == [
        (note, "Use python3", None)]
