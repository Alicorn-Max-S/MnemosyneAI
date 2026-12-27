"""Ordered schema migrations for the SQLite database.

`MIGRATIONS[n]` upgrades a database from version n-1 to version n. Steps run on
the raw connection inside a transaction that migrate() opens, so they must not
commit, and must not use `executescript`, which commits first.
"""

import asyncio
import glob
import json
import logging
import os
import re
import shutil
import sqlite3
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable

import aiosqlite

from mnemosyne.config import (
    BACKFILL_PRIORITY,
    DERIVE_MAX_ATTEMPTS,
    INDEX_NOTES_BATCH,
    MIGRATION_BACKUP_DAYS,
    SCHEMA_VERSION,
)
from mnemosyne.utils.ids import generate_id
from mnemosyne.utils.quotes import find_quotes, passage_around
from mnemosyne.utils.text import wording

logger = logging.getLogger(__name__)


class SchemaVersionError(RuntimeError):
    """The database was written by a newer version of Mnemosyne."""


async def execute_script(db: aiosqlite.Connection, script: str) -> None:
    """Run several statements without leaving the current transaction."""
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            await db.execute(statement)
            statement = ""
    if statement.strip():
        raise ValueError(f"Incomplete SQL statement: {statement.strip()[:80]}")


async def read_version(db: aiosqlite.Connection) -> int | None:
    """Return the schema version, or None for a database without notes yet."""
    cursor = await db.execute(
        """SELECT name FROM sqlite_master
           WHERE type = 'table' AND name IN ('notes', 'config')"""
    )
    tables = {row[0] for row in await cursor.fetchall()}
    if "notes" not in tables:
        return None
    if "config" in tables:
        cursor = await db.execute("SELECT value FROM config WHERE key = 'schema_version'")
        row = await cursor.fetchone()
        if row is not None:
            return int(row[0])
    # Version 1 wrote its number last, so a crash could leave the tables without it.
    return 1


async def write_version(db: aiosqlite.Connection, version: int) -> None:
    """Store the schema version."""
    await db.execute(
        """INSERT INTO config (key, value, updated_at)
           VALUES ('schema_version', ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
           ON CONFLICT(key) DO UPDATE
           SET value = excluded.value, updated_at = excluded.updated_at""",
        (str(version),),
    )


def backup_path(db_path: str, version: int) -> str:
    """Return where the backup of a database at `version` is kept."""
    return f"{db_path}.v{version}.bak"


async def _back_up(db: aiosqlite.Connection, db_path: str, version: int) -> None:
    """Copy the database next to itself, replacing an older copy of this version.

    The copy gets its final name only once it is complete.
    """
    final = backup_path(db_path, version)
    partial = f"{final}.partial"
    if os.path.exists(partial):
        os.remove(partial)
    target = await aiosqlite.connect(partial)
    try:
        await db.backup(target)
    finally:
        await target.close()
    shutil.copymode(db_path, partial)
    os.replace(partial, final)
    logger.info("Backed up the version %d database to %s", version, final)


def find_backups(db_path: str) -> dict[str, float]:
    """Return every backup file and when it is due to be deleted.

    A crash during a backup leaves a ".partial" copy. Opening a backup leaves "-wal" and
    "-shm" files next to it, which go when it does.
    """
    found: dict[str, float] = {}
    for path in glob.glob(f"{glob.escape(db_path)}.v*.bak*"):
        owner = re.sub(r"-(?:wal|shm|journal)$", "", path)
        try:
            written = os.path.getmtime(owner if os.path.exists(owner) else path)
        except OSError:
            continue  # deleted meanwhile
        found[path] = written + MIGRATION_BACKUP_DAYS * 86400
    return found


def delete_old_backups(db_path: str) -> None:
    """Delete backups older than MIGRATION_BACKUP_DAYS: they hold every memory."""
    for path, expires in find_backups(db_path).items():
        try:
            if expires < time.time():
                os.remove(path)
                logger.info("Deleted old backup %s", path)
        except OSError:
            logger.warning("Could not delete old backup %s", path)


async def migrate(db: aiosqlite.Connection, db_path: str) -> None:
    """Bring an existing database to SCHEMA_VERSION, backing it up first.

    Each step commits together with its version number, so a failed one leaves
    the database at the version before it. Does nothing to a new database.

    Raises:
        SchemaVersionError: If the database is newer than this code.
        Exception: Whatever a failing step raised.
    """
    version = await read_version(db)
    if version is None or version == SCHEMA_VERSION:
        return
    if version > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"{db_path} has schema version {version}, but this code knows only "
            f"{SCHEMA_VERSION}. Run the newer version of Mnemosyne."
        )

    await _back_up(db, db_path, version)
    for target in range(version + 1, SCHEMA_VERSION + 1):
        try:
            await db.execute("BEGIN IMMEDIATE")
            # Another process may have opened the file and upgraded it meanwhile.
            if await read_version(db) == target - 1:
                await MIGRATIONS[target](db)
                await write_version(db, target)
            await db.execute("COMMIT")
        except BaseException:
            await asyncio.shield(db.rollback())
            logger.error("Upgrade to schema version %d failed and was undone", target)
            raise
        logger.info("Upgraded %s to schema version %d", db_path, target)


# ── Version 2 ───────────────────────────────────────────────────────

# Columns that version 1 gained without a new number. Literal DDL, no caller input.
_VERSION_1_COLUMNS: dict[str, dict[str, str]] = {
    "notes": {
        "is_invalidated": "is_invalidated INTEGER NOT NULL DEFAULT 0",
        "invalidated_by": "invalidated_by TEXT",
        "correction_of": "correction_of TEXT",
        "dreamed_at": "dreamed_at TEXT",
    },
    "feedback_events": {
        "query": "query TEXT",
    },
    "task_queue": {
        "next_attempt_at": "next_attempt_at TEXT",
    },
}


async def _to_version_2(db: aiosqlite.Connection) -> None:
    """Index words by their stem, and undo merges made by similarity alone."""
    for table, columns in _VERSION_1_COLUMNS.items():
        cursor = await db.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in await cursor.fetchall()}
        if not existing:
            continue  # this database is older than the table, which is created later
        for column, ddl in columns.items():
            if column not in existing:
                await db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

    # The sync triggers belong to `notes` and name the index, so they stay valid.
    await execute_script(db, """
        DROP TABLE IF EXISTS notes_fts;
        CREATE VIRTUAL TABLE notes_fts USING fts5(
            content, context_description, keywords, tags,
            content='notes', content_rowid='rowid',
            tokenize='porter unicode61'
        );
        INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');
    """)
    await _undo_similarity_merges(db)


async def _undo_similarity_merges(db: aiosqlite.Connection) -> None:
    """Dissolve every cluster whose notes do not all have the same wording.

    Its merged notes go back to dedup and the Dreamer, which never saw them. The
    note that stood for them goes back to dedup only, to be counted again. Exact
    copies of a note the user corrected are invalidated with it.
    """
    cursor = await db.execute(
        """SELECT id, content, canonical_note_id, is_invalidated, invalidated_by,
                  correction_of
           FROM notes
           WHERE canonical_note_id IS NOT NULL
              OR id IN (SELECT canonical_note_id FROM notes)"""
    )
    notes = {row[0]: row for row in await cursor.fetchall()}

    clusters: dict[str, list[str]] = defaultdict(list)
    for note_id in notes:
        root, seen = note_id, {note_id}
        while (parent := notes[root][2]) in notes and parent not in seen:
            root = parent
            seen.add(root)
        clusters[root].append(note_id)

    dissolved = 0
    for root, members in clusters.items():
        texts = {note_id: wording(notes[note_id][1]) for note_id in members}

        for corrected in [n for n in members if notes[n][3] and texts[n]]:
            replacement = notes[corrected][4]
            for note_id in members:
                if (
                    texts[note_id] == texts[corrected]
                    and note_id != replacement
                    and notes[note_id][5] is None
                ):
                    await db.execute(
                        """UPDATE notes SET is_invalidated = 1, invalidated_by = ?
                           WHERE id = ? AND is_invalidated = 0""",
                        (replacement, note_id),
                    )

        parent = notes[root][2]
        intact = parent is None and len(set(texts.values())) == 1 and texts[root]
        for note_id in members:
            if intact:
                if note_id != root:
                    await db.execute(
                        "UPDATE notes SET canonical_note_id = ? WHERE id = ?",
                        (root, note_id),
                    )
            else:
                await db.execute(
                    """UPDATE notes
                       SET dreamed_at = CASE WHEN canonical_note_id IS NULL
                                             THEN dreamed_at END,
                           canonical_note_id = NULL, evidence_count = 1, is_buffered = 1
                       WHERE id = ?""",
                    (note_id,),
                )
        dissolved += not intact
    logger.info("Dissolved %d of %d clusters of merged notes", dissolved, len(clusters))


# ── Version 3 ───────────────────────────────────────────────────────

async def _to_version_3(db: aiosqlite.Connection) -> None:
    """Make messages searchable, and tie each note to its exact words.

    Only rows are written here. Vectors are made later by the queued tasks, so
    the first start after the upgrade is as fast as any other.
    """
    await execute_script(db, """
        ALTER TABLE notes ADD COLUMN source_start INTEGER;
        ALTER TABLE notes ADD COLUMN source_end INTEGER;
        ALTER TABLE notes ADD COLUMN passage_start INTEGER;
        ALTER TABLE notes ADD COLUMN passage_end INTEGER;
        ALTER TABLE notes ADD COLUMN context_message_id TEXT REFERENCES messages(id);
        ALTER TABLE notes ADD COLUMN context_quote TEXT;
        ALTER TABLE notes ADD COLUMN trust TEXT NOT NULL DEFAULT 'user';
        ALTER TABLE notes ADD COLUMN event_start TEXT;
        ALTER TABLE notes ADD COLUMN event_end TEXT;
        ALTER TABLE notes ADD COLUMN event_quote TEXT;
        ALTER TABLE notes ADD COLUMN clear_text TEXT;
        ALTER TABLE messages ADD COLUMN trust TEXT NOT NULL DEFAULT 'user';
        UPDATE messages SET trust = 'agent' WHERE role != 'user';
        UPDATE notes SET trust = 'agent' WHERE note_type = 'inference';

        -- One more column to search. The triggers are made anew with the schema.
        DROP TRIGGER IF EXISTS notes_ai;
        DROP TRIGGER IF EXISTS notes_ad;
        DROP TRIGGER IF EXISTS notes_au;
        DROP TABLE notes_fts;
        CREATE VIRTUAL TABLE notes_fts USING fts5(
            content, clear_text, context_description, keywords, tags,
            content='notes', content_rowid='rowid',
            tokenize='porter unicode61'
        );
        INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');

        CREATE VIEW user_messages AS
            SELECT rowid, content FROM messages WHERE role = 'user';
        CREATE VIRTUAL TABLE messages_fts USING fts5(
            content, content='user_messages', content_rowid='rowid',
            tokenize='porter unicode61'
        );
        INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');
        CREATE TABLE message_chunks (
            id TEXT PRIMARY KEY,
            message_id TEXT NOT NULL REFERENCES messages(id),
            peer_id TEXT NOT NULL REFERENCES peers(id),
            "start" INTEGER NOT NULL,
            "end" INTEGER NOT NULL
        );
    """)
    await _tie_notes_to_messages(db)

    cursor = await db.execute("SELECT id FROM messages WHERE role = 'user' ORDER BY rowid")
    for (message_id,) in await cursor.fetchall():
        await _enqueue_backfill(db, "index_message", {"message_id": message_id})

    # Notes that lack the second vector, or that never got links and entities.
    cursor = await db.execute(
        """SELECT id FROM notes
           WHERE is_invalidated = 0
             AND (source_message_id IS NULL OR COALESCE(context_description, '') != '')
           ORDER BY rowid"""
    )
    note_ids = [row[0] for row in await cursor.fetchall()]
    for i in range(0, len(note_ids), INDEX_NOTES_BATCH):
        await _enqueue_backfill(
            db, "index_notes", {"note_ids": note_ids[i:i + INDEX_NOTES_BATCH]}
        )


async def _enqueue_backfill(db: aiosqlite.Connection, task_type: str, payload: dict) -> None:
    """Queue work on old data, behind that on new messages."""
    await db.execute(
        """INSERT INTO task_queue (id, task_type, payload, priority, max_attempts)
           VALUES (?, ?, ?, ?, ?)""",
        (
            generate_id(), task_type, json.dumps(payload),
            BACKFILL_PRIORITY, DERIVE_MAX_ATTEMPTS,
        ),
    )


async def _tie_notes_to_messages(db: aiosqlite.Connection) -> None:
    """Date each note by its message, and find its words and their passage there.

    A note whose words are not in its message was rewritten by the old Extractor.
    Its message is queued again, and the note stays until the task saves the exact
    words: there may be no LLM to run it for a long time. A message with a note
    that is already invalidated is left alone, because extracting it again could
    bring back what the user corrected.
    """
    cursor = await db.execute(
        """SELECT notes.id, notes.content, notes.is_invalidated,
                  messages.id, messages.content, messages.created_at
           FROM notes JOIN messages ON messages.id = notes.source_message_id
           ORDER BY notes.rowid"""
    )
    notes_of: dict[str, list[str]] = defaultdict(list)
    rewritten: set[str] = set()
    invalidated: set[str] = set()
    for note_id, content, is_invalidated, message_id, text, said_at in await cursor.fetchall():
        # Here the note has to be the same to the letter: its text is kept.
        span = next((s for s in find_quotes(text, content) if text[slice(*s)] == content), None)
        # A note that is the whole message is its own passage.
        passage = passage_around(text, *span) if span and span != (0, len(text)) else None
        await db.execute(
            """UPDATE notes SET source_start = ?, source_end = ?,
                                passage_start = ?, passage_end = ?, created_at = ?
               WHERE id = ?""",
            (*(span or (None, None)), *(passage or (None, None)), said_at, note_id),
        )
        notes_of[message_id].append(note_id)
        if is_invalidated:
            invalidated.add(message_id)
        elif span is None:
            rewritten.add(message_id)

    # A task cut off while saving left some of the notes: it must not take them
    # for the whole set.
    cursor = await db.execute(
        """SELECT id, payload FROM task_queue
           WHERE task_type = 'derive' AND status != 'completed'"""
    )
    unfinished: set[str] = set()
    for task_id, raw in await cursor.fetchall():
        payload = json.loads(raw)
        message_id = payload.get("message_id")
        unfinished.add(message_id)
        if message_id in notes_of:
            payload["earlier_note_ids"] = notes_of[message_id]
            await db.execute(
                "UPDATE task_queue SET payload = ? WHERE id = ?",
                (json.dumps(payload), task_id),
            )

    again = [m for m in notes_of if m in rewritten - invalidated - unfinished]
    for message_id in again:
        cursor = await db.execute(
            "SELECT rowid, session_id, peer_id, content FROM messages WHERE id = ?",
            (message_id,),
        )
        rowid, session_id, peer_id, text = await cursor.fetchone()
        # The same turns that intake gave the first time.
        cursor = await db.execute(
            """SELECT id, role, content FROM messages
               WHERE session_id = ? AND rowid < ? ORDER BY rowid DESC LIMIT 2""",
            (session_id, rowid),
        )
        turns = [
            {"id": row[0], "role": row[1], "content": row[2]}
            for row in reversed(list(await cursor.fetchall()))
        ]
        await _enqueue_backfill(db, "derive", {
            "message_id": message_id,
            "session_id": session_id,
            "peer_id": peer_id,
            "content": text,
            "preceding_turns": turns,
            "earlier_note_ids": notes_of[message_id],
        })
    logger.info("Queued %d messages whose notes were rewritten", len(again))


# ── Version 4 ───────────────────────────────────────────────────────

async def _to_version_4(db: aiosqlite.Connection) -> None:
    """Make room for checked statements, and let the Dreamer start over on every note."""
    await execute_script(db, """
        ALTER TABLE notes ADD COLUMN statement_kind TEXT;
        ALTER TABLE notes ADD COLUMN card_section TEXT;

        -- A correction of an inference used to become an inference itself, although
        -- the user typed it. It goes first: what follows is for the Dreamer's own.
        UPDATE notes SET note_type = 'observation', trust = 'user'
        WHERE note_type = 'inference'
          AND (correction_of IS NOT NULL OR provenance = 'user_confirmed');

        -- These were saved without evidence, some with IDs of notes that never were.
        UPDATE notes SET is_invalidated = 1
        WHERE note_type = 'inference' AND provenance = 'inferred';

        -- Made on a model's word alone. The Dreamer compares the notes again.
        DELETE FROM links
        WHERE link_type = 'contradicts'
          AND json_extract(metadata, '$.old_quote') IS NULL;

        UPDATE notes SET dreamed_at = NULL
        WHERE is_invalidated = 0 AND note_type != 'inference';
        UPDATE peers SET static_profile = NULL, profile_updated_at = NULL;
    """)


# ── Version 5 ───────────────────────────────────────────────────────

async def _to_version_5(db: aiosqlite.Connection) -> None:
    """Make room for words that could mean several things. Old notes have none."""
    await db.execute("ALTER TABLE notes ADD COLUMN unclear TEXT NOT NULL DEFAULT '[]'")


# ── Version 6 ───────────────────────────────────────────────────────

COMPACT_FLAG = "needs_compacting"  # a config row: see SQLiteStore._compact()


async def _to_version_6(db: aiosqlite.Connection) -> None:
    """Make room for imported conversations, and ask for the file to be rewritten once.

    Until now deleted text stayed in free pages, where forgetting could not reach it.
    VACUUM cannot run inside a transaction, so it follows when the store opens.
    """
    await execute_script(db, """
        ALTER TABLE sessions ADD COLUMN source TEXT;
        ALTER TABLE sessions ADD COLUMN source_id TEXT;
        ALTER TABLE messages ADD COLUMN source TEXT;
        ALTER TABLE messages ADD COLUMN source_id TEXT;
    """)
    await db.execute(
        "INSERT OR REPLACE INTO config (key, value) VALUES (?, '1')", (COMPACT_FLAG,)
    )


# ── Version 7 ───────────────────────────────────────────────────────

async def _to_version_7(db: aiosqlite.Connection) -> None:
    """Behavioral memory: four new tables, which SQLiteStore creates in any database.

    No old table changes. The step is here for the version and the backup, so that an
    older program does not open a database whose behavioral notes it could not forget.
    """


# ── Version 8 ───────────────────────────────────────────────────────

async def _to_version_8(db: aiosqlite.Connection) -> None:
    """Remember which reactions the distiller has seen, so that a night without news costs nothing."""
    cursor = await db.execute("PRAGMA table_info(behavioral_notes)")
    columns = {row[1] for row in await cursor.fetchall()}
    # Before version 7 there is no such table yet. It is created with the column.
    if columns and "distilled_at" not in columns:
        await db.execute("ALTER TABLE behavioral_notes ADD COLUMN distilled_at TEXT")


# ── Version 9 ───────────────────────────────────────────────────────

async def _to_version_9(db: aiosqlite.Connection) -> None:
    """Make room for what came of a request, in the words of the assistant's reply."""
    await execute_script(db, """
        ALTER TABLE notes ADD COLUMN outcome_message_id TEXT REFERENCES messages(id);
        ALTER TABLE notes ADD COLUMN outcome_quote TEXT;
    """)


# ── Version 10 ──────────────────────────────────────────────────────

async def _to_version_10(db: aiosqlite.Connection) -> None:
    """Remember which conclusions about how the user works they said always hold."""
    cursor = await db.execute("PRAGMA table_info(behavioral_notes)")
    columns = {row[1] for row in await cursor.fetchall()}
    if columns and "confirmed_at" not in columns:
        await db.execute("ALTER TABLE behavioral_notes ADD COLUMN confirmed_at TEXT")


MIGRATIONS: dict[int, Callable[[aiosqlite.Connection], Awaitable[None]]] = {
    2: _to_version_2,
    3: _to_version_3,
    4: _to_version_4,
    5: _to_version_5,
    6: _to_version_6,
    7: _to_version_7,
    8: _to_version_8,
    9: _to_version_9,
    10: _to_version_10,
}
