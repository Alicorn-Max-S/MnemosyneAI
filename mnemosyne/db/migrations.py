"""Ordered schema migrations for the SQLite database.

`MIGRATIONS[n]` upgrades a database from version n-1 to version n. Steps run on
the raw connection inside a transaction that migrate() opens, so they must not
commit, and must not use `executescript`, which commits first.
"""

import asyncio
import glob
import logging
import os
import shutil
import sqlite3
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable

import aiosqlite

from mnemosyne.config import MIGRATION_BACKUP_DAYS, SCHEMA_VERSION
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


def delete_old_backups(db_path: str) -> None:
    """Delete backups older than MIGRATION_BACKUP_DAYS: they hold every memory."""
    oldest = time.time() - MIGRATION_BACKUP_DAYS * 86400
    for path in glob.glob(f"{glob.escape(db_path)}.v*.bak"):
        try:
            if os.path.getmtime(path) < oldest:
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


MIGRATIONS: dict[int, Callable[[aiosqlite.Connection], Awaitable[None]]] = {
    2: _to_version_2,
}
