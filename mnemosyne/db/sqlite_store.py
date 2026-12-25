"""SQLite store with FTS5 for Mnemosyne."""

import json
import logging
from datetime import datetime, timedelta, timezone

import aiosqlite

from mnemosyne.models import (
    FeedbackEvent,
    Link,
    Message,
    Note,
    Peer,
    PeerProfile,
    Session,
    TaskItem,
)
from mnemosyne.utils.ids import generate_id

logger = logging.getLogger(__name__)

# Columns added after the initial schema, applied to pre-existing databases by
# _migrate_columns().  Values are literal DDL fragments — no caller input.
_ADDED_COLUMNS: dict[str, dict[str, str]] = {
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


# Columns update_agent_topic() is allowed to set.  Keys are validated against
# this set before any SQL is built.
_AGENT_TOPIC_COLUMNS = frozenset({
    "topic_cluster",
    "consecutive_agent_sessions",
    "last_organic_session_id",
    "last_seen_session_id",
    "flagged_for_decay",
})


def _utcnow(offset_seconds: float = 0.0) -> str:
    """Return the current UTC time, optionally offset, as an ISO-8601 string.

    SQLite DEFAULT columns use strftime('%f') which only has millisecond
    precision.  This helper provides microsecond precision so that UPDATE
    timestamps are always distinguishable from the INSERT defaults.
    """
    moment = datetime.now(timezone.utc) + timedelta(seconds=offset_seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class SQLiteStore:
    """Async SQLite store with FTS5 full-text search."""

    def __init__(self, db_path: str) -> None:
        """Initialize with database file path."""
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Connect to database, apply PRAGMAs, create schema."""
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row

        # PRAGMAs
        await self._db.execute("PRAGMA journal_mode = WAL")
        await self._db.execute("PRAGMA synchronous = NORMAL")
        await self._db.execute("PRAGMA cache_size = -8000")
        await self._db.execute("PRAGMA busy_timeout = 5000")
        await self._db.execute("PRAGMA mmap_size = 268435456")
        await self._db.execute("PRAGMA temp_store = MEMORY")
        await self._db.execute("PRAGMA foreign_keys = ON")

        await self._create_tables()
        await self._migrate_columns()
        await self._create_fts()
        await self._create_indexes()

        # Insert schema version
        await self._db.execute(
            """INSERT OR IGNORE INTO config (key, value, updated_at)
               VALUES ('schema_version', '1', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))"""
        )
        await self._db.commit()
        logger.info("SQLiteStore initialized at %s", self.db_path)

    async def close(self) -> None:
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None

    # ── Schema ──────────────────────────────────────────────────────

    async def _create_tables(self) -> None:
        """Create all tables."""
        await self._db.executescript("""
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS peers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                peer_type TEXT NOT NULL DEFAULT 'user',
                static_profile TEXT,
                profile_updated_at TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                ended_at TEXT,
                summary TEXT,
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                source_message_id TEXT REFERENCES messages(id),
                content TEXT NOT NULL,
                context_description TEXT,
                keywords TEXT NOT NULL DEFAULT '[]',
                tags TEXT NOT NULL DEFAULT '[]',
                note_type TEXT NOT NULL DEFAULT 'observation',
                provenance TEXT NOT NULL DEFAULT 'organic',
                durability TEXT NOT NULL DEFAULT 'contextual',
                emotional_weight REAL NOT NULL DEFAULT 0.5,
                importance REAL NOT NULL DEFAULT 0.0,
                confidence REAL NOT NULL DEFAULT 0.8,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                unique_sessions_mentioned INTEGER NOT NULL DEFAULT 1,
                q_value REAL NOT NULL DEFAULT 0.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                times_surfaced INTEGER NOT NULL DEFAULT 0,
                decay_score REAL NOT NULL DEFAULT 1.0,
                is_buffered INTEGER NOT NULL DEFAULT 1,
                canonical_note_id TEXT,
                is_invalidated INTEGER NOT NULL DEFAULT 0,
                invalidated_by TEXT,
                correction_of TEXT,
                dreamed_at TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                zvec_id TEXT
            );

            CREATE TABLE IF NOT EXISTS links (
                id TEXT PRIMARY KEY,
                source_note_id TEXT NOT NULL REFERENCES notes(id),
                target_note_id TEXT NOT NULL REFERENCES notes(id),
                link_type TEXT NOT NULL,
                strength REAL NOT NULL DEFAULT 0.5,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}',
                UNIQUE(source_note_id, target_note_id, link_type)
            );

            CREATE TABLE IF NOT EXISTS task_queue (
                id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                priority INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                started_at TEXT,
                completed_at TEXT,
                next_attempt_at TEXT
            );

            CREATE TABLE IF NOT EXISTS peer_profiles (
                peer_id TEXT PRIMARY KEY REFERENCES peers(id),
                sections TEXT NOT NULL DEFAULT '{}',
                fact_count INTEGER NOT NULL DEFAULT 0,
                generated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                source_note_ids TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS entity_mentions (
                id TEXT PRIMARY KEY,
                note_id TEXT NOT NULL REFERENCES notes(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL DEFAULT 'other',
                mention_context TEXT,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS colbert_tokens (
                note_id TEXT PRIMARY KEY REFERENCES notes(id),
                token_embeddings BLOB NOT NULL,
                num_tokens INTEGER NOT NULL,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS feedback_events (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                note_ids TEXT NOT NULL DEFAULT '[]',
                feedback_type TEXT NOT NULL,
                correction_text TEXT,
                query TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS agent_topic_tracker (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                topic_cluster TEXT NOT NULL,
                consecutive_agent_sessions INTEGER NOT NULL DEFAULT 0,
                last_organic_session_id TEXT,
                last_seen_session_id TEXT,
                flagged_for_decay INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
        """)

    async def _migrate_columns(self) -> None:
        """Add columns introduced after the initial schema to pre-existing tables.

        ``CREATE TABLE IF NOT EXISTS`` is a no-op on databases created by an
        earlier version, so newer columns are added here with ALTER TABLE.
        Column names and DDL fragments come from the module-level
        ``_ADDED_COLUMNS`` constant — never from caller input.
        """
        for table, columns in _ADDED_COLUMNS.items():
            cursor = await self._db.execute(f"PRAGMA table_info({table})")
            rows = await cursor.fetchall()
            existing = {row["name"] for row in rows}
            for column, ddl in columns.items():
                if column in existing:
                    continue
                await self._db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
                logger.info("Migrated %s: added column %s", table, column)
        await self._db.commit()

    async def _create_fts(self) -> None:
        """Create FTS5 virtual table and sync triggers."""
        await self._db.executescript("""
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                content, context_description, keywords, tags,
                content='notes', content_rowid='rowid'
            );

            CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
                INSERT INTO notes_fts(rowid, content, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.context_description, new.keywords, new.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.context_description, old.keywords, old.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.context_description, old.keywords, old.tags);
                INSERT INTO notes_fts(rowid, content, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.context_description, new.keywords, new.tags);
            END;
        """)

    async def _create_indexes(self) -> None:
        """Create all indexes."""
        await self._db.executescript("""
            CREATE INDEX IF NOT EXISTS idx_sessions_peer_id ON sessions(peer_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at);
            CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);
            CREATE INDEX IF NOT EXISTS idx_notes_peer_id ON notes(peer_id);
            CREATE INDEX IF NOT EXISTS idx_notes_session_id ON notes(session_id);
            CREATE INDEX IF NOT EXISTS idx_notes_note_type ON notes(note_type);
            CREATE INDEX IF NOT EXISTS idx_notes_durability ON notes(durability);
            CREATE INDEX IF NOT EXISTS idx_notes_is_buffered ON notes(is_buffered);
            CREATE INDEX IF NOT EXISTS idx_notes_decay_score ON notes(decay_score);
            CREATE INDEX IF NOT EXISTS idx_notes_importance ON notes(importance);
            CREATE INDEX IF NOT EXISTS idx_notes_created_at ON notes(created_at);
            CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_note_id);
            CREATE INDEX IF NOT EXISTS idx_links_target ON links(target_note_id);
            CREATE INDEX IF NOT EXISTS idx_links_type ON links(link_type);
            CREATE INDEX IF NOT EXISTS idx_task_queue_status_priority ON task_queue(status, priority DESC);
            CREATE INDEX IF NOT EXISTS idx_entity_mentions_peer_id ON entity_mentions(peer_id);
            CREATE INDEX IF NOT EXISTS idx_entity_mentions_entity_name ON entity_mentions(entity_name);
            CREATE INDEX IF NOT EXISTS idx_entity_mentions_note_id ON entity_mentions(note_id);
            CREATE INDEX IF NOT EXISTS idx_notes_is_invalidated ON notes(is_invalidated);
            CREATE INDEX IF NOT EXISTS idx_notes_q_value ON notes(q_value);
            CREATE INDEX IF NOT EXISTS idx_feedback_events_peer_id ON feedback_events(peer_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_events_session_id ON feedback_events(session_id);
            CREATE INDEX IF NOT EXISTS idx_agent_topic_tracker_peer_id ON agent_topic_tracker(peer_id);
        """)

    # ── Peers ───────────────────────────────────────────────────────

    async def create_peer(
        self,
        name: str,
        peer_type: str = "user",
        static_profile: dict | None = None,
        metadata: dict | None = None,
    ) -> Peer:
        """Create a new peer."""
        peer_id = generate_id()
        profile_json = json.dumps(static_profile) if static_profile else None
        meta_json = json.dumps(metadata or {})
        await self._db.execute(
            """INSERT INTO peers (id, name, peer_type, static_profile, metadata)
               VALUES (?, ?, ?, ?, ?)""",
            (peer_id, name, peer_type, profile_json, meta_json),
        )
        await self._db.commit()
        return await self.get_peer(peer_id)

    async def get_peer(self, peer_id: str) -> Peer | None:
        """Get a peer by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM peers WHERE id = ?", (peer_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return Peer.from_row(dict(row))

    async def update_peer(self, peer_id: str, **kwargs: object) -> Peer | None:
        """Update peer fields dynamically."""
        if not kwargs:
            return await self.get_peer(peer_id)

        sets = []
        values = []
        for key, value in kwargs.items():
            if key in ("static_profile", "metadata") and isinstance(value, dict):
                value = json.dumps(value)
            sets.append(f"{key} = ?")
            values.append(value)

        if "static_profile" in kwargs:
            sets.append("profile_updated_at = ?")
            values.append(_utcnow())

        values.append(peer_id)
        sql = f"UPDATE peers SET {', '.join(sets)} WHERE id = ?"
        await self._db.execute(sql, values)
        await self._db.commit()
        return await self.get_peer(peer_id)

    async def list_peers(self) -> list[Peer]:
        """List all peers."""
        cursor = await self._db.execute("SELECT * FROM peers ORDER BY created_at")
        rows = await cursor.fetchall()
        return [Peer.from_row(dict(r)) for r in rows]

    # ── Sessions ────────────────────────────────────────────────────

    async def create_session(
        self, peer_id: str, metadata: dict | None = None
    ) -> Session:
        """Create a new session."""
        session_id = generate_id()
        meta_json = json.dumps(metadata or {})
        await self._db.execute(
            """INSERT INTO sessions (id, peer_id, metadata)
               VALUES (?, ?, ?)""",
            (session_id, peer_id, meta_json),
        )
        await self._db.commit()
        return await self.get_session(session_id)

    async def get_session(self, session_id: str) -> Session | None:
        """Get a session by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return Session.from_row(dict(row))

    async def end_session(
        self, session_id: str, summary: str | None = None
    ) -> Session | None:
        """End a session by setting ended_at."""
        await self._db.execute(
            """UPDATE sessions
               SET ended_at = ?, summary = ?
               WHERE id = ?""",
            (_utcnow(), summary, session_id),
        )
        await self._db.commit()
        return await self.get_session(session_id)

    async def list_sessions(self, peer_id: str) -> list[Session]:
        """List sessions for a peer."""
        cursor = await self._db.execute(
            "SELECT * FROM sessions WHERE peer_id = ? ORDER BY started_at",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [Session.from_row(dict(r)) for r in rows]

    # ── Messages ────────────────────────────────────────────────────

    async def add_message(
        self,
        session_id: str,
        peer_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> Message:
        """Add a message to a session."""
        msg_id = generate_id()
        meta_json = json.dumps(metadata or {})
        await self._db.execute(
            """INSERT INTO messages (id, session_id, peer_id, role, content, metadata)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (msg_id, session_id, peer_id, role, content, meta_json),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM messages WHERE id = ?", (msg_id,)
        )
        row = await cursor.fetchone()
        return Message.from_row(dict(row))

    async def get_messages(
        self, session_id: str, limit: int | None = None
    ) -> list[Message]:
        """Get messages for a session, ordered by created_at."""
        sql = "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at"
        params: list[object] = [session_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        cursor = await self._db.execute(sql, params)
        rows = await cursor.fetchall()
        return [Message.from_row(dict(r)) for r in rows]

    async def get_recent_context(
        self, session_id: str, n_turns: int
    ) -> list[Message]:
        """Get the most recent n messages from a session."""
        cursor = await self._db.execute(
            """SELECT * FROM messages
               WHERE session_id = ? AND rowid IN (
                   SELECT rowid FROM messages WHERE session_id = ?
                   ORDER BY rowid DESC LIMIT ?
               )
               ORDER BY rowid""",
            (session_id, session_id, n_turns),
        )
        rows = await cursor.fetchall()
        return [Message.from_row(dict(r)) for r in rows]

    # ── Notes ───────────────────────────────────────────────────────

    async def create_note(
        self,
        peer_id: str,
        content: str,
        session_id: str | None = None,
        source_message_id: str | None = None,
        context_description: str | None = None,
        keywords: list[str] | None = None,
        tags: list[str] | None = None,
        note_type: str = "observation",
        provenance: str = "organic",
        durability: str = "contextual",
        emotional_weight: float = 0.5,
        importance: float = 0.0,
        confidence: float = 0.8,
        is_buffered: bool = True,
        zvec_id: str | None = None,
        correction_of: str | None = None,
    ) -> Note:
        """Create a new note."""
        note_id = generate_id()
        await self._db.execute(
            """INSERT INTO notes (
                   id, peer_id, session_id, source_message_id, content,
                   context_description, keywords, tags, note_type, provenance,
                   durability, emotional_weight, importance, confidence,
                   is_buffered, zvec_id, correction_of
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                note_id, peer_id, session_id, source_message_id, content,
                context_description,
                json.dumps(keywords or []),
                json.dumps(tags or []),
                note_type, provenance, durability,
                emotional_weight, importance, confidence,
                int(is_buffered), zvec_id, correction_of,
            ),
        )
        await self._db.commit()
        return await self.get_note(note_id)

    async def get_note(self, note_id: str) -> Note | None:
        """Get a note by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM notes WHERE id = ?", (note_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return Note.from_row(dict(row))

    async def update_note(self, note_id: str, **kwargs: object) -> Note | None:
        """Update note fields dynamically."""
        if not kwargs:
            return await self.get_note(note_id)

        sets = []
        values = []
        for key, value in kwargs.items():
            if key in ("keywords", "tags") and isinstance(value, list):
                value = json.dumps(value)
            elif key in ("is_buffered", "is_invalidated") and isinstance(value, bool):
                value = int(value)
            sets.append(f"{key} = ?")
            values.append(value)

        sets.append("updated_at = ?")
        values.append(_utcnow())
        values.append(note_id)
        sql = f"UPDATE notes SET {', '.join(sets)} WHERE id = ?"
        await self._db.execute(sql, values)
        await self._db.commit()
        return await self.get_note(note_id)

    async def delete_note(self, note_id: str) -> bool:
        """Delete a note by ID."""
        cursor = await self._db.execute(
            "DELETE FROM notes WHERE id = ?", (note_id,)
        )
        await self._db.commit()
        return cursor.rowcount > 0

    async def list_notes(
        self,
        peer_id: str,
        note_type: str | None = None,
        durability: str | None = None,
        limit: int | None = None,
    ) -> list[Note]:
        """List notes for a peer with optional filters."""
        sql = "SELECT * FROM notes WHERE peer_id = ?"
        params: list[object] = [peer_id]
        if note_type is not None:
            sql += " AND note_type = ?"
            params.append(note_type)
        if durability is not None:
            sql += " AND durability = ?"
            params.append(durability)
        sql += " ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        cursor = await self._db.execute(sql, params)
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def get_buffered_notes(self, peer_id: str) -> list[Note]:
        """Get all live buffered notes for a peer, excluding invalidated ones."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND is_buffered = 1 AND is_invalidated = 0
               ORDER BY created_at""",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def get_canonical_notes(
        self, peer_id: str, undreamed_only: bool = False
    ) -> list[Note]:
        """Get the live, deduplicated observations of a peer, oldest first.

        Leaves out buffered notes, merged duplicates, invalidated notes, and the
        inferences the Dreamer wrote itself. With `undreamed_only`, returns just
        those the Dreamer has yet to process: a note stays among them until
        mark_notes_dreamed() is called for it, so a failed batch is retried.
        """
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ?
                 AND is_buffered = 0
                 AND is_invalidated = 0
                 AND canonical_note_id IS NULL
                 AND note_type != 'inference'
                 AND (? = 0 OR dreamed_at IS NULL)
               ORDER BY created_at""",
            (peer_id, int(undreamed_only)),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def mark_notes_dreamed(self, note_ids: list[str]) -> None:
        """Record that the Dreamer has processed the given notes."""
        now = _utcnow()
        await self._db.executemany(
            "UPDATE notes SET dreamed_at = ? WHERE id = ?",
            [(now, note_id) for note_id in note_ids],
        )
        await self._db.commit()

    async def fts_search_ranked(
        self, query: str, peer_id: str, limit: int = 30
    ) -> list[str]:
        """Full-text search returning note IDs in BM25 rank order."""
        cursor = await self._db.execute(
            """SELECT notes.id
               FROM notes_fts
               JOIN notes ON notes.rowid = notes_fts.rowid
               WHERE notes_fts MATCH ? AND notes.peer_id = ?
               ORDER BY -rank DESC
               LIMIT ?""",
            (query, peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [row["id"] for row in rows]

    async def get_notes_by_ids(self, note_ids: list[str]) -> dict[str, Note]:
        """Batch fetch notes by IDs. Missing IDs are silently omitted."""
        if not note_ids:
            return {}
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"SELECT * FROM notes WHERE id IN ({placeholders})",
            note_ids,
        )
        rows = await cursor.fetchall()
        return {row["id"]: Note.from_row(dict(row)) for row in rows}

    async def record_access(self, note_ids: list[str]) -> None:
        """Batch update access_count, times_surfaced, last_accessed_at for given IDs."""
        if not note_ids:
            return
        placeholders = ", ".join("?" for _ in note_ids)
        now = _utcnow()
        await self._db.execute(
            f"""UPDATE notes
                SET access_count = access_count + 1,
                    times_surfaced = times_surfaced + 1,
                    last_accessed_at = ?,
                    updated_at = ?
                WHERE id IN ({placeholders})""",
            [now, now, *note_ids],
        )
        await self._db.commit()

    async def count_notes(self, peer_id: str) -> int:
        """Count total notes for a peer."""
        cursor = await self._db.execute(
            "SELECT COUNT(*) FROM notes WHERE peer_id = ?",
            (peer_id,),
        )
        row = await cursor.fetchone()
        return row[0]

    # ── Links ───────────────────────────────────────────────────────

    async def create_link(
        self,
        source_note_id: str,
        target_note_id: str,
        link_type: str,
        strength: float = 0.5,
        metadata: dict | None = None,
    ) -> Link:
        """Create a link between two notes."""
        link_id = generate_id()
        meta_json = json.dumps(metadata or {})
        await self._db.execute(
            """INSERT INTO links (id, source_note_id, target_note_id, link_type, strength, metadata)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (link_id, source_note_id, target_note_id, link_type, strength, meta_json),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM links WHERE id = ?", (link_id,)
        )
        row = await cursor.fetchone()
        return Link.from_row(dict(row))

    async def get_links(self, note_id: str) -> list[Link]:
        """Get all links involving a note (as source or target)."""
        cursor = await self._db.execute(
            """SELECT * FROM links
               WHERE source_note_id = ? OR target_note_id = ?
               ORDER BY created_at""",
            (note_id, note_id),
        )
        rows = await cursor.fetchall()
        return [Link.from_row(dict(r)) for r in rows]

    async def delete_link(self, link_id: str) -> bool:
        """Delete a link by ID."""
        cursor = await self._db.execute(
            "DELETE FROM links WHERE id = ?", (link_id,)
        )
        await self._db.commit()
        return cursor.rowcount > 0

    async def get_linked_notes(
        self, note_ids: list[str], depth: int = 1, max_per_seed: int = 5
    ) -> list[Note]:
        """Get notes linked to the given seed IDs, excluding the seeds themselves.

        Traverses the link graph up to `depth` hops, returning at most
        `max_per_seed` neighbors per seed note. Results are deduplicated.
        """
        if not note_ids:
            return []

        seen_ids = set(note_ids)
        frontier = list(note_ids)
        all_neighbor_ids: set[str] = set()

        for _ in range(depth):
            if not frontier:
                break

            placeholders = ", ".join("?" for _ in frontier)
            cursor = await self._db.execute(
                f"""SELECT source_note_id, target_note_id
                    FROM links
                    WHERE source_note_id IN ({placeholders})
                       OR target_note_id IN ({placeholders})""",
                frontier + frontier,
            )
            rows = await cursor.fetchall()

            # Group neighbors by seed, cap per seed
            seed_set = set(frontier)
            seed_neighbors: dict[str, list[str]] = {sid: [] for sid in frontier}
            for row in rows:
                src, tgt = row["source_note_id"], row["target_note_id"]
                if src in seed_set and tgt not in seen_ids:
                    if len(seed_neighbors[src]) < max_per_seed:
                        seed_neighbors[src].append(tgt)
                if tgt in seed_set and src not in seen_ids:
                    if len(seed_neighbors[tgt]) < max_per_seed:
                        seed_neighbors[tgt].append(src)

            next_frontier: list[str] = []
            for neighbors in seed_neighbors.values():
                for nid in neighbors:
                    if nid not in seen_ids:
                        seen_ids.add(nid)
                        all_neighbor_ids.add(nid)
                        next_frontier.append(nid)
            frontier = next_frontier

        if not all_neighbor_ids:
            return []

        notes_map = await self.get_notes_by_ids(list(all_neighbor_ids))
        return list(notes_map.values())

    # ── Task Queue ──────────────────────────────────────────────────

    async def enqueue_task(
        self,
        task_type: str,
        payload: dict | None = None,
        priority: int = 0,
        max_attempts: int = 3,
    ) -> TaskItem:
        """Add a task to the queue."""
        task_id = generate_id()
        payload_json = json.dumps(payload or {})
        await self._db.execute(
            """INSERT INTO task_queue (id, task_type, payload, priority, max_attempts)
               VALUES (?, ?, ?, ?, ?)""",
            (task_id, task_type, payload_json, priority, max_attempts),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM task_queue WHERE id = ?", (task_id,)
        )
        row = await cursor.fetchone()
        return TaskItem.from_row(dict(row))

    async def dequeue_task(self, task_type: str) -> TaskItem | None:
        """Atomically claim the highest-priority pending task of the given type.

        Tasks waiting out a retry delay are skipped until the delay has passed.
        """
        now = _utcnow()
        cursor = await self._db.execute(
            """UPDATE task_queue
               SET status = 'processing',
                   started_at = ?,
                   attempts = attempts + 1
               WHERE id = (
                   SELECT id FROM task_queue
                   WHERE task_type = ? AND status = 'pending'
                     AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
                   ORDER BY priority DESC, created_at ASC
                   LIMIT 1
               )
               RETURNING *""",
            (now, task_type, now),
        )
        row = await cursor.fetchone()
        await self._db.commit()
        if row is None:
            return None
        return TaskItem.from_row(dict(row))

    async def complete_task(self, task_id: str) -> TaskItem | None:
        """Mark a task as completed."""
        await self._db.execute(
            """UPDATE task_queue
               SET status = 'completed',
                   completed_at = ?
               WHERE id = ?""",
            (_utcnow(), task_id),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM task_queue WHERE id = ?", (task_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return TaskItem.from_row(dict(row))

    async def fail_task(
        self, task_id: str, error: str, retry_delay: float = 0.0
    ) -> TaskItem | None:
        """Fail a task: retry if attempts < max_attempts, otherwise dead_letter.

        A retryable task becomes available again after `retry_delay` seconds.
        """
        now = _utcnow()
        await self._db.execute(
            """UPDATE task_queue
               SET error = ?,
                   status = CASE
                       WHEN attempts >= max_attempts THEN 'dead_letter'
                       ELSE 'pending'
                   END,
                   started_at = CASE
                       WHEN attempts >= max_attempts THEN started_at
                       ELSE NULL
                   END,
                   completed_at = CASE
                       WHEN attempts >= max_attempts THEN ?
                       ELSE NULL
                   END,
                   next_attempt_at = CASE
                       WHEN attempts >= max_attempts THEN NULL
                       ELSE ?
                   END
               WHERE id = ?""",
            (error, now, _utcnow(retry_delay), task_id),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM task_queue WHERE id = ?", (task_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return TaskItem.from_row(dict(row))

    async def get_message_outcome(
        self, message_id: str
    ) -> tuple[TaskItem | None, list[Note]]:
        """Return a message's derive task and the notes it produced.

        The task is None if none was ever queued for the message.
        """
        cursor = await self._db.execute(
            """SELECT * FROM task_queue
               WHERE json_extract(payload, '$.message_id') = ?
               ORDER BY created_at DESC LIMIT 1""",
            (message_id,),
        )
        row = await cursor.fetchone()
        cursor = await self._db.execute(
            "SELECT * FROM notes WHERE source_message_id = ? ORDER BY created_at",
            (message_id,),
        )
        notes = [Note.from_row(dict(r)) for r in await cursor.fetchall()]
        return (TaskItem.from_row(dict(row)) if row else None), notes

    async def list_dead_letter_tasks(self, task_type: str | None = None) -> list[TaskItem]:
        """List tasks that used up their attempts, oldest first."""
        cursor = await self._db.execute(
            """SELECT * FROM task_queue
               WHERE status = 'dead_letter' AND (? IS NULL OR task_type = ?)
               ORDER BY created_at""",
            (task_type, task_type),
        )
        rows = await cursor.fetchall()
        return [TaskItem.from_row(dict(r)) for r in rows]

    async def requeue_dead_letter_tasks(self, task_type: str | None = None) -> int:
        """Give dead-lettered tasks a fresh set of attempts. Returns how many."""
        cursor = await self._db.execute(
            """UPDATE task_queue
               SET status = 'pending', attempts = 0, started_at = NULL,
                   completed_at = NULL, next_attempt_at = NULL
               WHERE status = 'dead_letter' AND (? IS NULL OR task_type = ?)""",
            (task_type, task_type),
        )
        await self._db.commit()
        logger.info("Requeued %d dead-lettered tasks", cursor.rowcount)
        return cursor.rowcount

    # ── FTS5 Search ─────────────────────────────────────────────────

    async def fts_search(
        self, query: str, peer_id: str, limit: int = 20
    ) -> list[tuple[Note, float]]:
        """Full-text search notes by peer, returning (Note, score) tuples."""
        cursor = await self._db.execute(
            """SELECT notes.*, -rank AS score
               FROM notes_fts
               JOIN notes ON notes.rowid = notes_fts.rowid
               WHERE notes_fts MATCH ? AND notes.peer_id = ?
               ORDER BY score DESC
               LIMIT ?""",
            (query, peer_id, limit),
        )
        rows = await cursor.fetchall()
        results = []
        for row in rows:
            row_dict = dict(row)
            score = row_dict.pop("score")
            results.append((Note.from_row(row_dict), score))
        return results

    # ── Profiles ─────────────────────────────────────────────────

    async def upsert_profile(
        self,
        peer_id: str,
        sections: dict,
        fact_count: int,
        source_note_ids: list[str],
    ) -> PeerProfile:
        """Insert or replace a peer profile."""
        now = _utcnow()
        await self._db.execute(
            """INSERT OR REPLACE INTO peer_profiles
               (peer_id, sections, fact_count, generated_at, source_note_ids)
               VALUES (?, ?, ?, ?, ?)""",
            (
                peer_id,
                json.dumps(sections),
                fact_count,
                now,
                json.dumps(source_note_ids),
            ),
        )
        await self._db.commit()
        return await self.get_profile(peer_id)

    async def get_profile(self, peer_id: str) -> PeerProfile | None:
        """Fetch the profile for a peer."""
        cursor = await self._db.execute(
            "SELECT * FROM peer_profiles WHERE peer_id = ?", (peer_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return PeerProfile.from_row(dict(row))

    # ── Entity Mentions ────────────────────────────────────────────

    async def add_entity_mention(
        self,
        note_id: str,
        peer_id: str,
        entity_name: str,
        entity_type: str = "other",
        mention_context: str | None = None,
    ) -> dict:
        """Insert an entity mention and return the row as a dict."""
        mention_id = generate_id()
        await self._db.execute(
            """INSERT INTO entity_mentions (id, note_id, peer_id, entity_name, entity_type, mention_context)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (mention_id, note_id, peer_id, entity_name, entity_type, mention_context),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM entity_mentions WHERE id = ?", (mention_id,)
        )
        row = await cursor.fetchone()
        return dict(row)

    async def get_entity_mentions(
        self, peer_id: str, entity_name: str
    ) -> list[dict]:
        """Get entity mentions filtered by peer and entity name."""
        cursor = await self._db.execute(
            """SELECT * FROM entity_mentions
               WHERE peer_id = ? AND entity_name = ?
               ORDER BY created_at""",
            (peer_id, entity_name),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_entities_for_peer(self, peer_id: str) -> list[dict]:
        """Get distinct entity names and types for a peer."""
        cursor = await self._db.execute(
            """SELECT DISTINCT entity_name, entity_type
               FROM entity_mentions
               WHERE peer_id = ?
               ORDER BY entity_name""",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    # ── ColBERT Tokens ───────────────────────────────────────────

    async def store_colbert_tokens(
        self, note_id: str, token_embeddings_blob: bytes, num_tokens: int
    ) -> None:
        """Store or replace ColBERT token embeddings for a note."""
        await self._db.execute(
            """INSERT OR REPLACE INTO colbert_tokens (note_id, token_embeddings, num_tokens)
               VALUES (?, ?, ?)""",
            (note_id, token_embeddings_blob, num_tokens),
        )
        await self._db.commit()

    async def get_colbert_tokens(self, note_ids: list[str]) -> dict[str, bytes]:
        """Batch fetch ColBERT token blobs by note IDs. Missing IDs are omitted."""
        if not note_ids:
            return {}
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"SELECT note_id, token_embeddings FROM colbert_tokens WHERE note_id IN ({placeholders})",
            note_ids,
        )
        rows = await cursor.fetchall()
        return {row["note_id"]: row["token_embeddings"] for row in rows}

    async def get_note_ids_with_colbert_tokens(self, note_ids: list[str]) -> set[str]:
        """Return which of the given notes have stored ColBERT tokens."""
        if not note_ids:
            return set()
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"SELECT note_id FROM colbert_tokens WHERE note_id IN ({placeholders})",
            note_ids,
        )
        return {row["note_id"] for row in await cursor.fetchall()}

    # ── Batch Dedup Support ──────────────────────────────────────

    async def merge_notes(
        self, canonical_id: str, merged_ids: list[str]
    ) -> None:
        """Merge notes into a canonical note in a single transaction.

        Sets canonical_note_id on merged notes and on the duplicates they had
        absorbed earlier, sums evidence_count onto the canonical, and clears
        is_buffered on all involved notes.
        """
        if not merged_ids:
            return
        placeholders = ", ".join("?" for _ in merged_ids)

        # Sum evidence_count from merged notes
        cursor = await self._db.execute(
            f"SELECT COALESCE(SUM(evidence_count), 0) FROM notes WHERE id IN ({placeholders})",
            merged_ids,
        )
        row = await cursor.fetchone()
        merged_evidence = row[0]

        # Set canonical_note_id on merged notes
        await self._db.execute(
            f"UPDATE notes SET canonical_note_id = ?, is_buffered = 0, updated_at = ? WHERE id IN ({placeholders})",
            [canonical_id, _utcnow(), *merged_ids],
        )

        # Duplicates of the merged notes now belong to the canonical too
        await self._db.execute(
            f"UPDATE notes SET canonical_note_id = ? WHERE canonical_note_id IN ({placeholders})",
            [canonical_id, *merged_ids],
        )

        # Add merged evidence to canonical and unbuffer it
        await self._db.execute(
            """UPDATE notes
               SET evidence_count = evidence_count + ?,
                   is_buffered = 0,
                   updated_at = ?
               WHERE id = ?""",
            (merged_evidence, _utcnow(), canonical_id),
        )

        await self._db.commit()

    async def get_unique_sessions_for_notes(self, note_ids: list[str]) -> int:
        """Count distinct non-NULL session_ids across the given notes."""
        if not note_ids:
            return 0
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"""SELECT COUNT(DISTINCT session_id) FROM notes
                WHERE id IN ({placeholders}) AND session_id IS NOT NULL""",
            note_ids,
        )
        row = await cursor.fetchone()
        return row[0]

    async def count_cluster_sessions(self, canonical_id: str) -> int:
        """Count distinct sessions across a canonical note and its duplicates."""
        cursor = await self._db.execute(
            """SELECT COUNT(DISTINCT session_id) FROM notes
               WHERE (id = ? OR canonical_note_id = ?) AND session_id IS NOT NULL""",
            (canonical_id, canonical_id),
        )
        row = await cursor.fetchone()
        return row[0]

    # ── Q-Values and Feedback ────────────────────────────────────

    async def update_qvalue(self, note_id: str, q_value: float) -> None:
        """Set the Q-value for a single note."""
        await self._db.execute(
            "UPDATE notes SET q_value = ?, updated_at = ? WHERE id = ?",
            (q_value, _utcnow(), note_id),
        )
        await self._db.commit()

    async def batch_update_qvalues(self, updates: dict[str, float]) -> None:
        """Set Q-values for multiple notes in a single transaction."""
        if not updates:
            return
        now = _utcnow()
        await self._db.executemany(
            "UPDATE notes SET q_value = ?, updated_at = ? WHERE id = ?",
            [(q_value, now, note_id) for note_id, q_value in updates.items()],
        )
        await self._db.commit()

    async def get_qvalues(
        self, peer_id: str, limit: int = 100
    ) -> dict[str, float]:
        """Return {note_id: q_value} for a peer's most recent notes.

        Ordered by created_at descending; dict insertion order preserves it.
        """
        cursor = await self._db.execute(
            """SELECT id, q_value FROM notes
               WHERE peer_id = ?
               ORDER BY created_at DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return {row["id"]: row["q_value"] for row in rows}

    async def get_notes_by_qvalue(
        self, peer_id: str, limit: int = 10
    ) -> list[Note]:
        """Return a peer's notes sorted by q_value descending."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ?
               ORDER BY q_value DESC, created_at DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def invalidate_note(
        self, note_id: str, invalidated_by: str | None = None
    ) -> Note | None:
        """Mark a note invalidated, recording the note that replaced it.

        The note is never deleted — it is excluded from retrieval instead.
        """
        await self._db.execute(
            """UPDATE notes
               SET is_invalidated = 1, invalidated_by = ?, updated_at = ?
               WHERE id = ?""",
            (invalidated_by, _utcnow(), note_id),
        )
        await self._db.commit()
        return await self.get_note(note_id)

    async def create_feedback_event(
        self,
        peer_id: str,
        note_ids: list[str],
        feedback_type: str,
        session_id: str | None = None,
        correction_text: str | None = None,
        query: str | None = None,
    ) -> FeedbackEvent:
        """Record a user feedback event over a set of surfaced notes.

        `query` is the question the notes were surfaced for, if there was one.
        """
        event_id = generate_id()
        await self._db.execute(
            """INSERT INTO feedback_events
               (id, peer_id, session_id, note_ids, feedback_type, correction_text, query)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                peer_id,
                session_id,
                json.dumps(note_ids or []),
                feedback_type,
                correction_text,
                query,
            ),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM feedback_events WHERE id = ?", (event_id,)
        )
        row = await cursor.fetchone()
        return FeedbackEvent.from_row(dict(row))

    async def get_feedback_events(
        self, peer_id: str, limit: int = 50
    ) -> list[FeedbackEvent]:
        """Return a peer's most recent feedback events, newest first."""
        cursor = await self._db.execute(
            """SELECT * FROM feedback_events
               WHERE peer_id = ?
               ORDER BY created_at DESC, rowid DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [FeedbackEvent.from_row(dict(r)) for r in rows]

    async def get_rated_queries(
        self, peer_id: str, limit: int
    ) -> list[FeedbackEvent]:
        """Return a peer's newest feedback events that carry a question."""
        cursor = await self._db.execute(
            """SELECT * FROM feedback_events
               WHERE peer_id = ? AND query IS NOT NULL
               ORDER BY created_at DESC, rowid DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [FeedbackEvent.from_row(dict(r)) for r in rows]

    # ── Anti-Sycophancy ──────────────────────────────────────────

    async def get_random_note(
        self, peer_id: str, exclude_ids: list[str] | None = None
    ) -> Note | None:
        """Return one random live note for a peer, or None if there is none.

        Invalidated notes are never eligible. `exclude_ids` drops notes the
        caller already has — used by epsilon-greedy exploration to pick a memory
        the query did not surface.
        """
        sql = "SELECT * FROM notes WHERE peer_id = ? AND is_invalidated = 0"
        params: list[object] = [peer_id]
        if exclude_ids:
            placeholders = ", ".join("?" for _ in exclude_ids)
            sql += f" AND id NOT IN ({placeholders})"
            params.extend(exclude_ids)
        sql += " ORDER BY RANDOM() LIMIT 1"

        cursor = await self._db.execute(sql, params)
        row = await cursor.fetchone()
        if row is None:
            return None
        return Note.from_row(dict(row))

    async def create_agent_topic(
        self,
        peer_id: str,
        topic_cluster: str,
        consecutive_agent_sessions: int = 0,
        last_organic_session_id: str | None = None,
        last_seen_session_id: str | None = None,
        flagged_for_decay: bool = False,
    ) -> dict:
        """Start tracking an agent-introduced topic, returning the new row."""
        topic_id = generate_id()
        await self._db.execute(
            """INSERT INTO agent_topic_tracker (
                   id, peer_id, topic_cluster, consecutive_agent_sessions,
                   last_organic_session_id, last_seen_session_id, flagged_for_decay
               ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                topic_id, peer_id, topic_cluster, consecutive_agent_sessions,
                last_organic_session_id, last_seen_session_id, int(flagged_for_decay),
            ),
        )
        await self._db.commit()
        cursor = await self._db.execute(
            "SELECT * FROM agent_topic_tracker WHERE id = ?", (topic_id,)
        )
        row = await cursor.fetchone()
        return dict(row)

    async def get_agent_topics(self, peer_id: str) -> list[dict]:
        """Return every tracked topic for a peer, oldest first."""
        cursor = await self._db.execute(
            """SELECT * FROM agent_topic_tracker
               WHERE peer_id = ?
               ORDER BY created_at, rowid""",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_flagged_agent_topics(self, peer_id: str) -> list[dict]:
        """Return the peer's topics flagged for decay."""
        cursor = await self._db.execute(
            """SELECT * FROM agent_topic_tracker
               WHERE peer_id = ? AND flagged_for_decay = 1
               ORDER BY created_at, rowid""",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def update_agent_topic(self, topic_id: str, **kwargs: object) -> dict | None:
        """Update tracked-topic fields, refreshing updated_at.

        Only columns in `_AGENT_TOPIC_COLUMNS` may be set; anything else raises,
        so a typo can never build unexpected SQL.
        """
        if not kwargs:
            return await self.get_agent_topic(topic_id)

        unknown = set(kwargs) - _AGENT_TOPIC_COLUMNS
        if unknown:
            raise ValueError(
                f"Cannot update unknown agent_topic_tracker column(s): {sorted(unknown)}"
            )

        sets = []
        values: list[object] = []
        for key, value in kwargs.items():
            if key == "flagged_for_decay" and isinstance(value, bool):
                value = int(value)
            sets.append(f"{key} = ?")
            values.append(value)

        sets.append("updated_at = ?")
        values.append(_utcnow())
        values.append(topic_id)
        await self._db.execute(
            f"UPDATE agent_topic_tracker SET {', '.join(sets)} WHERE id = ?", values
        )
        await self._db.commit()
        return await self.get_agent_topic(topic_id)

    async def get_agent_topic(self, topic_id: str) -> dict | None:
        """Get one tracked topic by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM agent_topic_tracker WHERE id = ?", (topic_id,)
        )
        row = await cursor.fetchone()
        return dict(row) if row is not None else None

    async def get_permanent_notes(
        self, peer_id: str, limit: int = 50
    ) -> list[Note]:
        """Get permanent notes for a peer, sorted by importance DESC."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND durability = 'permanent'
               ORDER BY importance DESC, created_at DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]
