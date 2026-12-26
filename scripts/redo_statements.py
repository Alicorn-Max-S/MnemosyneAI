#!/usr/bin/env python3
"""Let the Dreamer write its statements again, after the rules for them have changed.

    python3 scripts/redo_statements.py DATA_DIR            says what it would do
    python3 scripts/redo_statements.py DATA_DIR --yes      does it, after a backup

Stop the web app first. Removes every statement that the user did not correct, with its
links and vectors, and sets the notes the Dreamer has read back to unread. Nothing the user said is
touched. The next Dreamer run reads the notes again, relations and links included. Until
then the Peer Card is empty.
"""

import argparse
import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mnemosyne.config import (
    DREAM_SKIP_EPHEMERAL_DAYS,
    DREAM_SKIP_EPHEMERAL_MAX_WEIGHT,
    DURABILITY_EPHEMERAL,
    SQLITE_DB_NAME,
    ZVEC_COLLECTION_DIR,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.vectors.notes import when_vector_id
from mnemosyne.vectors.zvec_store import ZvecStore


async def redo(path: Path, is_real: bool) -> tuple[list[str], int]:
    """Return the IDs of the statements that go and how many notes are read again."""
    store = SQLiteStore(str(path))
    await store.initialize()
    try:
        old = (datetime.now(UTC) - timedelta(days=DREAM_SKIP_EPHEMERAL_DAYS)).isoformat()
        statements, notes = [], []
        for peer in await store.list_peers():
            corrected = {s.id for s, _ in await store.get_corrected_statements(peer.id)}
            for note in await store.list_notes(peer.id):
                if note.statement_kind is not None:
                    statements += [note.id] if note.id not in corrected else []
                elif note.dreamed_at is not None and not note.is_invalidated and not (
                    # The Dreamer never read these: they were over long before it could.
                    note.durability == DURABILITY_EPHEMERAL
                    and note.emotional_weight < DREAM_SKIP_EPHEMERAL_MAX_WEIGHT
                    and note.created_at < old
                ):
                    notes.append(note.id)
        if is_real:
            async with store.transaction():
                for statement_id in statements:
                    await store.delete_note(statement_id)
                for note_id in notes:
                    await store.update_note(note_id, dreamed_at=None)
        return statements, len(notes)
    finally:
        await store.close()


def drop_vectors(data_dir: Path, statement_ids: list[str]) -> None:
    """Take the statements out of the search index, too. Deleting a row does not do that."""
    if not (data_dir / ZVEC_COLLECTION_DIR).exists():
        return
    store = ZvecStore(str(data_dir))
    try:
        for statement_id in statement_ids:
            store.delete(statement_id)
            store.delete(when_vector_id(statement_id))
    finally:
        store.close()


def main() -> None:
    """Read the arguments, back up, and report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--yes", action="store_true", help="do it, instead of only counting")
    args = parser.parse_args()
    path = args.data_dir / SQLITE_DB_NAME
    if not path.exists():
        parser.error(f"there is no {path}")
    if args.yes:
        backup = path.with_name(f"{path.name}.before-redo.bak")
        with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(backup)) as copy:
            db.backup(copy)
        backup.chmod(0o600)
        print(f"Backup: {backup}. It holds every memory, so delete it when all is well.")
    statements, notes = asyncio.run(redo(path, args.yes))
    if args.yes:
        drop_vectors(args.data_dir, statements)
    did = "Removed" if args.yes else "Would remove"
    print(f"{did} {len(statements)} statements. {notes} notes are read again.")


if __name__ == "__main__":
    main()
