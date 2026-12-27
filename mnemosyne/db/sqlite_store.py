"""SQLite store with FTS5 for Mnemosyne."""

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import aiosqlite

from mnemosyne.config import (
    FORGET_MIN_SQLITE,
    FORGOTTEN_CHAR,
    NOTE_TYPE_INFERENCE,
    SCHEMA_VERSION,
    TASK_DERIVE,
    TASK_DERIVE_VERBATIM,
    TASK_INDEX_MESSAGE,
    TASK_INDEX_NOTES,
    TRUST_AGENT,
    TRUST_USER,
    UNEXPANDED_LINK_TYPES,
)
from mnemosyne.db.migrations import (
    COMPACT_FLAG,
    delete_old_backups,
    execute_script,
    migrate,
    read_version,
    write_version,
)
from mnemosyne.models import (
    Evidence,
    FeedbackEvent,
    Link,
    Message,
    NewNote,
    Note,
    Peer,
    Replacement,
    Session,
    TaskItem,
    UnclearWord,
)
from mnemosyne.utils.ids import generate_id
from mnemosyne.utils.order import Place
from mnemosyne.utils.timestamps import to_timestamp

logger = logging.getLogger(__name__)

# Columns update_agent_topic() is allowed to set.  Keys are validated against
# this set before any SQL is built.
_AGENT_TOPIC_COLUMNS = frozenset({
    "topic_cluster",
    "consecutive_agent_sessions",
    "last_organic_session_id",
    "last_seen_session_id",
    "flagged_for_decay",
})

# Put around the matching words by search_messages(). Control characters do not
# occur in text that people type.
MATCH_START, MATCH_END = "\x02", "\x03"


def _utcnow(offset_seconds: float = 0.0) -> str:
    """Return the current UTC time, optionally offset, as an ISO-8601 string.

    SQLite DEFAULT columns use strftime('%f') which only has millisecond
    precision.  This helper provides microsecond precision so that UPDATE
    timestamps are always distinguishable from the INSERT defaults.
    """
    moment = datetime.now(timezone.utc) + timedelta(seconds=offset_seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _unclear_json(words: list[UnclearWord]) -> str:
    """Return the unclear words of a note as they are stored."""
    return json.dumps([word.model_dump() for word in words], ensure_ascii=False)


class SQLiteStore:
    """Async SQLite store with FTS5 full-text search."""

    def __init__(self, db_path: str) -> None:
        """Initialize with database file path."""
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self._writer: asyncio.Task | None = None  # the task inside transaction()
        # Held by whoever stores vectors, from reading a row until its vector is there.
        # Forgetting takes it, so that no vector of erased text arrives afterwards.
        self.vector_lock = asyncio.Lock()
        self.erasures = 0  # goes up with every forget(): what was read before may be gone

    async def initialize(self) -> None:
        """Connect to the database, apply PRAGMAs, and create or upgrade the schema.

        Raises:
            SchemaVersionError: If a newer version of Mnemosyne wrote the database.
        """
        # Autocommit mode: transactions begin and end only in transaction().
        self._db = await aiosqlite.connect(self.db_path, isolation_level=None)
        self._db.row_factory = aiosqlite.Row
        try:
            await self._open_schema()
            await self._compact()
        except BaseException:
            await self.close()
            raise
        delete_old_backups(self.db_path)
        logger.info("SQLiteStore initialized at %s", self.db_path)

    async def _open_schema(self) -> None:
        """Apply PRAGMAs and bring the schema to the current version."""
        await self._db.execute("PRAGMA journal_mode = WAL")
        await self._db.execute("PRAGMA synchronous = NORMAL")
        await self._db.execute("PRAGMA cache_size = -8000")
        await self._db.execute("PRAGMA busy_timeout = 5000")
        await self._db.execute("PRAGMA mmap_size = 268435456")
        await self._db.execute("PRAGMA temp_store = MEMORY")
        await self._db.execute("PRAGMA foreign_keys = ON")
        await self._db.execute("PRAGMA secure_delete = ON")

        await migrate(self._db, self.db_path)
        # Creates a new database, or whatever an old one never had.
        async with self.transaction():
            is_new = await read_version(self._db) is None
            await self._create_tables()
            await self._create_fts()
            await self._create_indexes()
            if is_new:
                await write_version(self._db, SCHEMA_VERSION)

    async def _compact(self) -> None:
        """Rewrite the whole file once after an upgrade to version 6. See there.

        VACUUM may number rows anew, and both indexes know rows by number, so they are
        built again. A crash in between leaves the flag, and the next start repeats it.
        """
        if not await self.has_flag(COMPACT_FLAG):
            return
        try:
            await self._db.execute("VACUUM")
        except sqlite3.OperationalError as exc:
            # The file is in use or the disk is full. Everything works without this.
            logger.warning("Could not rewrite the database, trying at the next start: %s", exc)
            return
        async with self.transaction():
            await self._db.execute("INSERT INTO notes_fts(notes_fts) VALUES ('rebuild')")
            await self._db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
            await self.set_flag(COMPACT_FLAG, False)
        await self.checkpoint()
        logger.info("Rewrote the database without its deleted text")

    @property
    def connection(self) -> aiosqlite.Connection:
        """The open connection, for a module of this package that has SQL of its own.

        It writes inside transaction(), like everything else.
        """
        return self._db

    async def checkpoint(self) -> bool:
        """Move the write-ahead log into the database and empty it.

        Returns False if somebody goes on reading from it for longer than the busy
        timeout. Not on the shared connection: there a search in progress is an error at
        once, while another connection waits for it.
        """
        async with self._write_lock:
            async with aiosqlite.connect(self.db_path, isolation_level=None) as db:
                await db.execute("PRAGMA busy_timeout = 5000")
                cursor = await db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                return (await cursor.fetchone())[0] == 0

    async def has_flag(self, key: str) -> bool:
        """Whether something still has to be done, as set_flag() said."""
        cursor = await self._db.execute("SELECT 1 FROM config WHERE key = ?", (key,))
        return await cursor.fetchone() is not None

    async def set_flag(self, key: str, is_set: bool) -> None:
        """Remember across a crash that something has to be done, or that it is."""
        async with self.transaction():
            if is_set:
                await self._db.execute(
                    "INSERT OR REPLACE INTO config (key, value) VALUES (?, '1')", (key,)
                )
            else:
                await self._db.execute("DELETE FROM config WHERE key = ?", (key,))

    async def close(self) -> None:
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """Run a block of writes that is saved whole or not at all.

        All coroutines share one connection, so only one task may write at a
        time: others wait here until it is done. Commits when the block ends and
        rolls back if it raises or its task is cancelled. Used again inside the
        block by the same task, it joins the outer transaction; if the inner
        block raises, only its own writes are undone, and the outer one decides
        what to do with the error.

        Do no slow work inside, such as embedding. asyncio.gather() inside a
        transaction must not write: it starts new tasks, which would wait for
        this one forever.
        """
        task = asyncio.current_task()
        if self._writer is task:
            await self._db.execute("SAVEPOINT nested")
            try:
                yield
            except BaseException:
                await self._db.execute("ROLLBACK TO nested")
                await self._db.execute("RELEASE nested")
                raise
            await self._db.execute("RELEASE nested")
            return

        async with self._write_lock:
            self._writer = task
            try:
                await self._db.execute("BEGIN IMMEDIATE")
                yield
                await self._db.execute("COMMIT")
            except BaseException:
                # Does nothing when no transaction is open.
                await asyncio.shield(self._db.rollback())
                raise
            finally:
                self._writer = None

    # ── Schema ──────────────────────────────────────────────────────

    async def _create_tables(self) -> None:
        """Create all tables."""
        await execute_script(self._db, """
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS peers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                peer_type TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                ended_at TEXT,
                summary TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                source TEXT,
                source_id TEXT
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                trust TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}',
                source TEXT,
                source_id TEXT
            );

            -- What the user erased: an import does not bring it back.
            CREATE TABLE IF NOT EXISTS forgotten_sources (
                peer_id TEXT NOT NULL REFERENCES peers(id),
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                PRIMARY KEY (peer_id, source, source_id)
            );

            CREATE TABLE IF NOT EXISTS message_chunks (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL REFERENCES messages(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                "start" INTEGER NOT NULL,
                "end" INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                source_message_id TEXT REFERENCES messages(id),
                content TEXT NOT NULL,
                source_start INTEGER,
                source_end INTEGER,
                passage_start INTEGER,
                passage_end INTEGER,
                context_message_id TEXT REFERENCES messages(id),
                context_quote TEXT,
                outcome_message_id TEXT REFERENCES messages(id),
                outcome_quote TEXT,
                context_description TEXT,
                keywords TEXT NOT NULL DEFAULT '[]',
                tags TEXT NOT NULL DEFAULT '[]',
                note_type TEXT NOT NULL DEFAULT 'observation',
                provenance TEXT NOT NULL DEFAULT 'organic',
                trust TEXT NOT NULL DEFAULT 'user',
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
                event_start TEXT,
                event_end TEXT,
                event_quote TEXT,
                clear_text TEXT,
                statement_kind TEXT,
                card_section TEXT,
                unclear TEXT NOT NULL DEFAULT '[]',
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

            -- What the agent did and how the user reacted. See behavior/store.py.
            CREATE TABLE IF NOT EXISTS behavioral_notes (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                kind TEXT NOT NULL,
                scope TEXT NOT NULL DEFAULT 'situational',
                status TEXT NOT NULL DEFAULT 'active',
                valence TEXT,
                context TEXT,
                trigger TEXT,
                behavior TEXT,
                reaction TEXT,
                behavior_quote TEXT,
                reaction_quote TEXT,
                lesson TEXT NOT NULL,
                confirmation TEXT,
                is_standing_instruction INTEGER NOT NULL DEFAULT 0,
                signals TEXT NOT NULL DEFAULT '[]',
                session_id TEXT REFERENCES sessions(id),
                behavior_message_id TEXT REFERENCES messages(id),
                source_message_id TEXT REFERENCES messages(id),
                strength REAL NOT NULL DEFAULT 0.0,
                embedding BLOB,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                last_supported_at TEXT,
                distilled_at TEXT,
                confirmed_at TEXT,
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );

            CREATE TABLE IF NOT EXISTS behavioral_evidence (
                inference_id TEXT NOT NULL REFERENCES behavioral_notes(id),
                direct_id TEXT NOT NULL REFERENCES behavioral_notes(id),
                relation TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                PRIMARY KEY (inference_id, direct_id)
            );

            CREATE TABLE IF NOT EXISTS behavioral_guidelines (
                peer_id TEXT NOT NULL REFERENCES peers(id),
                rank INTEGER NOT NULL,
                inference_id TEXT NOT NULL REFERENCES behavioral_notes(id),
                text TEXT NOT NULL,
                strength REAL NOT NULL,
                is_stale INTEGER NOT NULL DEFAULT 0,
                entered_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                PRIMARY KEY (peer_id, rank)
            );

            -- Conversations whose review failed, so that they are not paid for every day.
            -- Without a foreign key: a program that does not know this table can still
            -- delete a session. It holds nothing the user said.
            CREATE TABLE IF NOT EXISTS review_failures (
                session_id TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL,
                retry_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_reviews (
                session_id TEXT PRIMARY KEY REFERENCES sessions(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                message_count INTEGER NOT NULL,
                reviewed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
        """)

    async def _create_fts(self) -> None:
        """Create FTS5 virtual table and sync triggers."""
        await execute_script(self._db, """
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                content, clear_text, context_description, keywords, tags,
                content='notes', content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
                INSERT INTO notes_fts(rowid, content, clear_text, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.clear_text, new.context_description, new.keywords, new.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, clear_text, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.clear_text, old.context_description, old.keywords, old.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, clear_text, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.clear_text, old.context_description, old.keywords, old.tags);
                INSERT INTO notes_fts(rowid, content, clear_text, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.clear_text, new.context_description, new.keywords, new.tags);
            END;

            -- Only what the user wrote is searched. The view keeps it that way when
            -- the index is rebuilt, which reads every row of its content table.
            CREATE VIEW IF NOT EXISTS user_messages AS
                SELECT rowid, content FROM messages WHERE role = 'user';

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                content, content='user_messages', content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages
            WHEN new.role = 'user' BEGIN
                INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages
            WHEN old.role = 'user' BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
            END;

            CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content, role ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                SELECT 'delete', old.rowid, old.content WHERE old.role = 'user';
                INSERT INTO messages_fts(rowid, content)
                SELECT new.rowid, new.content WHERE new.role = 'user';
            END;
        """)
        if sqlite3.sqlite_version_info < FORGET_MIN_SQLITE:
            logger.warning("SQLite %s cannot forget: it is too old", sqlite3.sqlite_version)
            return
        # Without this FTS5 only marks a word as deleted and keeps it in the file. The
        # setting is stored. An index from before it is built again, once.
        for table in ("notes_fts", "messages_fts"):
            cursor = await self._db.execute(
                f"SELECT 1 FROM {table}_config WHERE k = 'secure-delete' AND v = 1"
            )
            if await cursor.fetchone() is None:
                await self._db.execute(
                    f"INSERT INTO {table}({table}, rank) VALUES ('secure-delete', 1)"
                )
                await self._db.execute(f"INSERT INTO {table}({table}) VALUES ('rebuild')")

    async def _create_indexes(self) -> None:
        """Create all indexes."""
        await execute_script(self._db, """
            CREATE INDEX IF NOT EXISTS idx_sessions_peer_id ON sessions(peer_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON sessions(started_at);
            CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_source
                ON sessions(peer_id, source, source_id) WHERE source IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_source
                ON messages(peer_id, source, source_id) WHERE source IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_message_chunks_message_id ON message_chunks(message_id);
            CREATE INDEX IF NOT EXISTS idx_notes_peer_id ON notes(peer_id);
            CREATE INDEX IF NOT EXISTS idx_notes_source_message_id ON notes(source_message_id);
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
            CREATE INDEX IF NOT EXISTS idx_behavioral_notes_peer_id ON behavioral_notes(peer_id);
            CREATE INDEX IF NOT EXISTS idx_behavioral_notes_session_id ON behavioral_notes(session_id);
            CREATE INDEX IF NOT EXISTS idx_behavioral_evidence_direct ON behavioral_evidence(direct_id);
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
        metadata: dict | None = None,
    ) -> Peer:
        """Create a new peer."""
        peer_id = generate_id()
        meta_json = json.dumps(metadata or {})
        async with self.transaction():
            await self._db.execute(
                "INSERT INTO peers (id, name, peer_type, metadata) VALUES (?, ?, ?, ?)",
                (peer_id, name, peer_type, meta_json),
            )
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
            if key == "metadata" and isinstance(value, dict):
                value = json.dumps(value)
            sets.append(f"{key} = ?")
            values.append(value)

        values.append(peer_id)
        sql = f"UPDATE peers SET {', '.join(sets)} WHERE id = ?"
        async with self.transaction():
            await self._db.execute(sql, values)
        return await self.get_peer(peer_id)

    async def list_peers(self) -> list[Peer]:
        """List all peers."""
        cursor = await self._db.execute("SELECT * FROM peers ORDER BY created_at")
        rows = await cursor.fetchall()
        return [Peer.from_row(dict(r)) for r in rows]

    # ── Sessions ────────────────────────────────────────────────────

    async def create_session(
        self,
        peer_id: str,
        metadata: dict | None = None,
        created_at: str | None = None,
        source: str | None = None,
        source_id: str | None = None,
    ) -> Session:
        """Create a new session, which began at `created_at`, by default now.

        `source` and `source_id` say which conversation of an export it is.
        """
        session_id = generate_id()
        meta_json = json.dumps(metadata or {})
        async with self.transaction():
            await self._db.execute(
                """INSERT INTO sessions (id, peer_id, metadata, source, source_id, started_at)
                   VALUES (?, ?, ?, ?, ?,
                           COALESCE(?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))""",
                (
                    session_id, peer_id, meta_json, source, source_id,
                    created_at and to_timestamp(created_at),
                ),
            )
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

    async def get_titles(self, session_ids: Collection[str]) -> dict[str, str]:
        """Return the titles of these conversations, as stored. Most live ones have none."""
        placeholders = ", ".join("?" for _ in session_ids)
        cursor = await self._db.execute(
            f"""SELECT id, json_extract(metadata, '$.title') AS title FROM sessions
                WHERE id IN ({placeholders}) AND title IS NOT NULL""",
            list(session_ids),
        )
        return {row["id"]: row["title"] for row in await cursor.fetchall()}

    async def end_session(
        self, session_id: str, summary: str | None = None, ended_at: str | None = None
    ) -> Session | None:
        """End a session, at `ended_at` or now."""
        async with self.transaction():
            await self._db.execute(
                """UPDATE sessions
                   SET ended_at = ?, summary = ?
                   WHERE id = ?""",
                (to_timestamp(ended_at) if ended_at else _utcnow(), summary, session_id),
            )
        return await self.get_session(session_id)

    async def list_sessions(self, peer_id: str) -> list[Session]:
        """List sessions for a peer."""
        cursor = await self._db.execute(
            "SELECT * FROM sessions WHERE peer_id = ? ORDER BY started_at",
            (peer_id,),
        )
        rows = await cursor.fetchall()
        return [Session.from_row(dict(r)) for r in rows]

    async def find_imported(self, peer_id: str, source: str, source_id: str) -> Session | None:
        """Get the session that a conversation of an export was stored as."""
        cursor = await self._db.execute(
            "SELECT * FROM sessions WHERE peer_id = ? AND source = ? AND source_id = ?",
            (peer_id, source, source_id),
        )
        row = await cursor.fetchone()
        return Session.from_row(dict(row)) if row is not None else None

    async def is_forgotten(self, peer_id: str, source: str, source_id: str) -> bool:
        """Whether the user had this conversation of an export forgotten."""
        cursor = await self._db.execute(
            """SELECT 1 FROM forgotten_sources
               WHERE peer_id = ? AND source = ? AND source_id = ?""",
            (peer_id, source, source_id),
        )
        return await cursor.fetchone() is not None

    # ── Messages ────────────────────────────────────────────────────

    async def get_imported_ids(self, peer_id: str, source: str, ids: list[str]) -> set[str]:
        """Return which messages of an export are stored already."""
        placeholders = ", ".join("?" for _ in ids)
        cursor = await self._db.execute(
            f"""SELECT source_id FROM messages
                WHERE peer_id = ? AND source = ? AND source_id IN ({placeholders})""",
            [peer_id, source, *ids],
        )
        return {row["source_id"] for row in await cursor.fetchall()}

    async def add_message(
        self,
        session_id: str,
        peer_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
        created_at: str | None = None,
        trust: str | None = None,
        source: str | None = None,
        source_id: str | None = None,
    ) -> Message:
        """Add a message to a session.

        `created_at` is when it was said, by default now. `trust` says who wrote
        the words, by default the user for role "user" and an agent otherwise.
        """
        if trust is None:
            trust = TRUST_USER if role == "user" else TRUST_AGENT
        msg_id = generate_id()
        meta_json = json.dumps(metadata or {})
        async with self.transaction():
            await self._db.execute(
                """INSERT INTO messages
                   (id, session_id, peer_id, role, content, metadata, trust, source,
                    source_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?,
                           COALESCE(?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))""",
                (
                    msg_id, session_id, peer_id, role, content, meta_json, trust,
                    source, source_id, created_at and to_timestamp(created_at),
                ),
            )
        return await self.get_message(msg_id)

    async def get_message(self, message_id: str) -> Message | None:
        """Get a message by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM messages WHERE id = ?", (message_id,)
        )
        row = await cursor.fetchone()
        return Message.from_row(dict(row)) if row is not None else None

    async def get_messages_by_ids(self, message_ids: list[str]) -> dict[str, Message]:
        """Batch fetch messages by IDs. Missing IDs are silently omitted."""
        if not message_ids:
            return {}
        placeholders = ", ".join("?" for _ in message_ids)
        cursor = await self._db.execute(
            f"SELECT * FROM messages WHERE id IN ({placeholders})", message_ids
        )
        return {row["id"]: Message.from_row(dict(row)) for row in await cursor.fetchall()}

    async def get_messages(
        self, session_id: str, limit: int | None = None
    ) -> list[Message]:
        """Get messages for a session, ordered by created_at."""
        sql = "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at, rowid"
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

    async def get_messages_before(
        self, message: Message, limit: int, role: str | None = None
    ) -> list[Message]:
        """Get what was said just before a message in its session, latest first."""
        cursor = await self._db.execute(
            """SELECT * FROM messages
               WHERE session_id = ? AND (? IS NULL OR role = ?)
                 AND rowid < (SELECT rowid FROM messages WHERE id = ?)
               ORDER BY rowid DESC LIMIT ?""",
            (message.session_id, role, role, message.id, limit),
        )
        return [Message.from_row(dict(r)) for r in await cursor.fetchall()]

    async def get_reply(self, message: Message) -> Message | None:
        """Get the assistant's answer to a message, if the next one in its session is one."""
        cursor = await self._db.execute(
            """SELECT * FROM messages
               WHERE session_id = ? AND rowid > (SELECT rowid FROM messages WHERE id = ?)
               ORDER BY rowid LIMIT 1""",
            (message.session_id, message.id),
        )
        row = await cursor.fetchone()
        return Message.from_row(dict(row)) if row and row["role"] == "assistant" else None

    async def get_next_user_messages(self, message: Message, limit: int) -> list[Message]:
        """Get what the user said next in the same session, oldest first."""
        cursor = await self._db.execute(
            """SELECT * FROM messages
               WHERE session_id = ? AND role = 'user'
                 AND rowid > (SELECT rowid FROM messages WHERE id = ?)
               ORDER BY rowid LIMIT ?""",
            (message.session_id, message.id, limit),
        )
        return [Message.from_row(dict(r)) for r in await cursor.fetchall()]

    async def search_messages(
        self, query: str, peer_id: str, limit: int
    ) -> list[tuple[Message, str]]:
        """Full-text search over what the user wrote, best match first.

        Returns each message with a copy of its text in which the matching words
        stand between MATCH_START and MATCH_END.
        """
        cursor = await self._db.execute(
            """SELECT messages.*, highlight(messages_fts, 0, ?, ?) AS marked
               FROM messages_fts
               JOIN messages ON messages.rowid = messages_fts.rowid
               WHERE messages_fts MATCH ? AND messages.peer_id = ?
               ORDER BY rank
               LIMIT ?""",
            (MATCH_START, MATCH_END, query, peer_id, limit),
        )
        found = []
        for row in await cursor.fetchall():
            data = dict(row)
            marked = data.pop("marked")
            found.append((Message.from_row(data), marked))
        return found

    async def save_message_chunks(
        self, message: Message, chunks: list[tuple[str, int, int]]
    ) -> None:
        """Replace a message's chunks, given as (id, start, end)."""
        async with self.transaction():
            await self._db.execute(
                "DELETE FROM message_chunks WHERE message_id = ?", (message.id,)
            )
            await self._db.executemany(
                """INSERT INTO message_chunks (id, message_id, peer_id, "start", "end")
                   VALUES (?, ?, ?, ?, ?)""",
                [(cid, message.id, message.peer_id, start, end) for cid, start, end in chunks],
            )

    async def get_message_chunks(
        self, chunk_ids: list[str], peer_id: str
    ) -> dict[str, tuple[str, int, int]]:
        """Return (message_id, start, end) by chunk ID, for the peer's chunks only."""
        if not chunk_ids:
            return {}
        placeholders = ", ".join("?" for _ in chunk_ids)
        cursor = await self._db.execute(
            f"""SELECT * FROM message_chunks
                WHERE peer_id = ? AND id IN ({placeholders})""",
            [peer_id, *chunk_ids],
        )
        return {
            row["id"]: (row["message_id"], row["start"], row["end"])
            for row in await cursor.fetchall()
        }

    # ── Notes ───────────────────────────────────────────────────────

    async def create_notes(
        self,
        peer_id: str,
        items: list[NewNote],
        *,
        session_id: str | None = None,
        source_message_id: str | None = None,
        created_at: str | None = None,
    ) -> list[Note]:
        """Store several notes, or none if one fails.

        They share one time, by default now, and their IDs sort in the order given.
        """
        note_ids = sorted(generate_id() for _ in items)
        said_at = to_timestamp(created_at or datetime.now(timezone.utc))
        async with self.transaction():
            for note_id, item in zip(note_ids, items):
                values: dict[str, object] = {
                    **item.model_dump(),
                    "id": note_id,
                    "peer_id": peer_id,
                    "session_id": session_id,
                    "source_message_id": source_message_id,
                    "created_at": said_at,
                    "keywords": json.dumps(item.keywords),
                    "tags": json.dumps(item.tags),
                    "unclear": _unclear_json(item.unclear),
                    "is_buffered": int(item.is_buffered),
                }
                # The column names are the field names of NewNote, never input.
                await self._db.execute(
                    f"""INSERT INTO notes ({", ".join(values)})
                        VALUES ({", ".join("?" for _ in values)})""",
                    list(values.values()),
                )
        stored = await self.get_notes_by_ids(note_ids)
        return [stored[note_id] for note_id in note_ids]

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
        created_at: str | None = None,
        trust: str = TRUST_USER,
    ) -> Note:
        """Store one note as a bare row. Everything else goes through NoteWriter."""
        item = NewNote(
            content=content,
            context_description=context_description,
            keywords=keywords or [],
            tags=tags or [],
            note_type=note_type,
            provenance=provenance,
            trust=trust,
            durability=durability,
            emotional_weight=emotional_weight,
            importance=importance,
            confidence=confidence,
            is_buffered=is_buffered,
            zvec_id=zvec_id,
            correction_of=correction_of,
        )
        return (await self.create_notes(
            peer_id, [item], session_id=session_id,
            source_message_id=source_message_id, created_at=created_at,
        ))[0]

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
            elif key == "unclear" and isinstance(value, list):
                value = _unclear_json(value)
            elif key in ("is_buffered", "is_invalidated") and isinstance(value, bool):
                value = int(value)
            sets.append(f"{key} = ?")
            values.append(value)

        sets.append("updated_at = ?")
        values.append(_utcnow())
        values.append(note_id)
        sql = f"UPDATE notes SET {', '.join(sets)} WHERE id = ?"
        async with self.transaction():
            await self._db.execute(sql, values)
        return await self.get_note(note_id)

    async def delete_note(self, note_id: str) -> bool:
        """Delete a note with its links, ColBERT tokens and entity mentions.

        Inferences drawn from it are retired. Copies that were merged into it
        return to dedup and the Dreamer, which knew only this one. What it had
        replaced returns to the Dreamer too, because it counts again. Its vector
        is removed by MemoryAPI.delete_note().
        """
        async with self.transaction():
            await self.retire_dependents([note_id])  # follows links, so it goes first
            await self._db.execute(
                """UPDATE notes SET dreamed_at = NULL WHERE id IN (
                       SELECT COALESCE(old.canonical_note_id, old.id)
                       FROM links JOIN notes AS old ON old.id = target_note_id
                       WHERE link_type = 'supersedes' AND source_note_id = ?
                   )""",
                (note_id,),
            )
            await self._db.execute(
                "DELETE FROM links WHERE source_note_id = ? OR target_note_id = ?",
                (note_id, note_id),
            )
            await self._db.execute(
                "DELETE FROM colbert_tokens WHERE note_id = ?", (note_id,)
            )
            await self._db.execute(
                "DELETE FROM entity_mentions WHERE note_id = ?", (note_id,)
            )
            await self._db.execute(
                """UPDATE notes
                   SET canonical_note_id = NULL, is_buffered = 1, dreamed_at = NULL
                   WHERE canonical_note_id = ?""",
                (note_id,),
            )
            await self._db.execute(
                "UPDATE notes SET invalidated_by = NULL WHERE invalidated_by = ?",
                (note_id,),
            )
            await self._db.execute(
                "UPDATE notes SET correction_of = NULL WHERE correction_of = ?",
                (note_id,),
            )
            cursor = await self._db.execute(
                "DELETE FROM notes WHERE id = ?", (note_id,)
            )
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
        sql += " ORDER BY created_at DESC, id DESC"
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
               ORDER BY created_at, id""",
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
               ORDER BY created_at, id""",
            (peer_id, int(undreamed_only)),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def mark_notes_dreamed(self, note_ids: list[str]) -> None:
        """Record that the Dreamer has processed the given notes."""
        now = _utcnow()
        async with self.transaction():
            await self._db.executemany(
                "UPDATE notes SET dreamed_at = ? WHERE id = ?",
                [(now, note_id) for note_id in note_ids],
            )

    async def fts_search_ranked(
        self, query: str, peer_id: str, limit: int = 30
    ) -> list[str]:
        """Full-text search returning note IDs in BM25 rank order."""
        cursor = await self._db.execute(
            """SELECT notes.id
               FROM notes_fts
               JOIN notes ON notes.rowid = notes_fts.rowid
               WHERE notes_fts MATCH ? AND notes.peer_id = ?
                 AND notes.is_invalidated = 0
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
        async with self.transaction():
            await self._db.execute(
                f"""UPDATE notes
                    SET access_count = access_count + 1,
                        times_surfaced = times_surfaced + 1,
                        last_accessed_at = ?,
                        updated_at = ?
                    WHERE id IN ({placeholders})""",
                [now, now, *note_ids],
            )

    async def count_notes(self, peer_id: str) -> int:
        """Count a peer's distinct live notes: neither invalidated nor merged."""
        cursor = await self._db.execute(
            """SELECT COUNT(*) FROM notes
               WHERE peer_id = ? AND is_invalidated = 0
                 AND canonical_note_id IS NULL""",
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
        async with self.transaction():
            await self._db.execute(
                """INSERT INTO links (id, source_note_id, target_note_id, link_type, strength, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (link_id, source_note_id, target_note_id, link_type, strength, meta_json),
            )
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
        async with self.transaction():
            cursor = await self._db.execute(
                "DELETE FROM links WHERE id = ?", (link_id,)
            )
        return cursor.rowcount > 0

    async def get_linked_notes(
        self, note_ids: list[str], depth: int = 1, max_per_seed: int = 5
    ) -> list[Note]:
        """Get live notes linked to the given seed IDs, excluding the seeds themselves.

        Traverses the link graph up to `depth` hops, returning at most
        `max_per_seed` neighbors per seed note. Results are deduplicated. Links of
        UNEXPANDED_LINK_TYPES are not followed.
        """
        if not note_ids:
            return []

        seen_ids = set(note_ids)
        frontier = list(note_ids)
        all_neighbor_ids: set[str] = set()
        skipped = ", ".join("?" for _ in UNEXPANDED_LINK_TYPES)

        for _ in range(depth):
            if not frontier:
                break

            placeholders = ", ".join("?" for _ in frontier)
            cursor = await self._db.execute(
                f"""SELECT source_note_id, target_note_id
                    FROM links
                    JOIN notes AS source ON source.id = source_note_id
                    JOIN notes AS target ON target.id = target_note_id
                    WHERE link_type NOT IN ({skipped})
                      AND ((source_note_id IN ({placeholders})
                            AND target.is_invalidated = 0)
                        OR (target_note_id IN ({placeholders})
                            AND source.is_invalidated = 0))""",
                UNEXPANDED_LINK_TYPES + frontier + frontier,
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
        async with self.transaction():
            await self._db.execute(
                """INSERT INTO task_queue (id, task_type, payload, priority, max_attempts)
                   VALUES (?, ?, ?, ?, ?)""",
                (task_id, task_type, payload_json, priority, max_attempts),
            )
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
        async with self.transaction():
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
        if row is None:
            return None
        return TaskItem.from_row(dict(row))

    async def complete_task(self, task_id: str) -> TaskItem | None:
        """Mark a task as completed."""
        async with self.transaction():
            await self._db.execute(
                """UPDATE task_queue
                   SET status = 'completed',
                       completed_at = ?
                   WHERE id = ?""",
                (_utcnow(), task_id),
            )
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
        async with self.transaction():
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
        cursor = await self._db.execute(
            "SELECT * FROM task_queue WHERE id = ?", (task_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return TaskItem.from_row(dict(row))

    async def postpone_task(self, task_id: str, error: str, delay: float) -> None:
        """Put a claimed task back for later as if it had not been tried."""
        async with self.transaction():
            await self._db.execute(
                """UPDATE task_queue
                   SET status = 'pending', attempts = MAX(attempts - 1, 0), error = ?,
                       started_at = NULL, next_attempt_at = ?
                   WHERE id = ?""",
                (error, _utcnow(delay), task_id),
            )

    async def make_tasks_due(self, task_type: str) -> None:
        """Let the waiting tasks of a type run now instead of after their delay."""
        async with self.transaction():
            await self._db.execute(
                """UPDATE task_queue SET next_attempt_at = NULL
                   WHERE task_type = ? AND status = 'pending'""",
                (task_type,),
            )

    async def count_pending_tasks(self, task_type: str) -> int:
        """Count the tasks of a type that are not done, in hand or given up."""
        cursor = await self._db.execute(
            "SELECT COUNT(*) FROM task_queue WHERE task_type = ? AND status = 'pending'",
            (task_type,),
        )
        return (await cursor.fetchone())[0]

    async def recover_tasks(self) -> int:
        """Take back the tasks that a crash left in "processing". Returns how many.

        One whose attempts are used up becomes a dead letter. Call this only when
        no worker can be running on this database.
        """
        async with self.transaction():
            cursor = await self._db.execute(
                """UPDATE task_queue
                   SET status = CASE WHEN attempts >= max_attempts
                                     THEN 'dead_letter' ELSE 'pending' END,
                       error = COALESCE(error, 'interrupted'),
                       started_at = NULL, next_attempt_at = NULL
                   WHERE status = 'processing'"""
            )
        if cursor.rowcount:
            logger.info("Recovered %d interrupted tasks", cursor.rowcount)
        return cursor.rowcount

    async def get_unindexed_note_ids(self) -> list[str]:
        """Return the live notes without a vector that no task is due to index."""
        cursor = await self._db.execute(
            """SELECT id FROM notes
               WHERE zvec_id IS NULL AND is_invalidated = 0 AND id NOT IN (
                   SELECT queued.value
                   FROM task_queue, json_each(task_queue.payload, '$.note_ids') AS queued
                   WHERE task_type = ? AND status IN ('pending', 'processing')
               )
               ORDER BY rowid""",
            (TASK_INDEX_NOTES,),
        )
        return [row["id"] for row in await cursor.fetchall()]

    async def get_unindexed_message_ids(self) -> list[str]:
        """Return the user messages without chunks that no task is due to index."""
        cursor = await self._db.execute(
            """SELECT id FROM messages
               WHERE role = 'user'
                 AND TRIM(REPLACE(content, ?, ''), char(9, 10, 13, 32)) != ''
                 AND id NOT IN (SELECT message_id FROM message_chunks)
                 AND id NOT IN (
                     SELECT json_extract(payload, '$.message_id') FROM task_queue
                     WHERE task_type = ? AND status != 'completed'
                       AND json_extract(payload, '$.message_id') IS NOT NULL
                 )
               ORDER BY rowid""",
            (FORGOTTEN_CHAR, TASK_INDEX_MESSAGE),
        )
        return [row["id"] for row in await cursor.fetchall()]

    async def get_notes_from_message(self, message_id: str) -> list[Note]:
        """Return every note made from a message, invalidated ones included."""
        cursor = await self._db.execute(
            "SELECT * FROM notes WHERE source_message_id = ? ORDER BY created_at, id",
            (message_id,),
        )
        return [Note.from_row(dict(r)) for r in await cursor.fetchall()]

    async def get_message_outcome(
        self, message_id: str
    ) -> tuple[TaskItem | None, list[Note]]:
        """Return a message's derive task and the notes it produced.

        The task is None if none was ever queued for the message.
        """
        cursor = await self._db.execute(
            """SELECT * FROM task_queue
               WHERE task_type IN (?, ?) AND json_extract(payload, '$.message_id') = ?
               ORDER BY created_at DESC, id DESC LIMIT 1""",
            (TASK_DERIVE, TASK_DERIVE_VERBATIM, message_id),
        )
        row = await cursor.fetchone()
        notes = await self.get_notes_from_message(message_id)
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
        async with self.transaction():
            cursor = await self._db.execute(
                """UPDATE task_queue
                   SET status = 'pending', attempts = 0, started_at = NULL,
                       completed_at = NULL, next_attempt_at = NULL
                   WHERE status = 'dead_letter' AND (? IS NULL OR task_type = ?)""",
                (task_type, task_type),
            )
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
                 AND notes.is_invalidated = 0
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
        async with self.transaction():
            await self._db.execute(
                """INSERT INTO entity_mentions (id, note_id, peer_id, entity_name, entity_type, mention_context)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (mention_id, note_id, peer_id, entity_name, entity_type, mention_context),
            )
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
               ORDER BY created_at, id""",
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

    async def get_note_ids_with_entities(self, note_ids: list[str]) -> set[str]:
        """Return which of the given notes already have entity mentions."""
        if not note_ids:
            return set()
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"SELECT DISTINCT note_id FROM entity_mentions WHERE note_id IN ({placeholders})",
            note_ids,
        )
        return {row["note_id"] for row in await cursor.fetchall()}

    async def store_colbert_tokens(
        self, note_id: str, token_embeddings_blob: bytes, num_tokens: int
    ) -> None:
        """Store or replace ColBERT token embeddings for a note."""
        async with self.transaction():
            await self._db.execute(
                """INSERT OR REPLACE INTO colbert_tokens (note_id, token_embeddings, num_tokens)
                   VALUES (?, ?, ?)""",
                (note_id, token_embeddings_blob, num_tokens),
            )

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
        async with self.transaction():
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

    async def count_occasions(self, note_ids: list[str]) -> int:
        """Count the occasions on which the given notes were said.

        An occasion is a distinct pair of session and UTC day, because one
        session can stay open for weeks. Copies merged into the notes count too.
        Notes without a session are not counted.
        """
        if not note_ids:
            return 0
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"""SELECT COUNT(*) FROM (
                    SELECT DISTINCT session_id, date(created_at) FROM notes
                    WHERE (id IN ({placeholders})
                           OR canonical_note_id IN ({placeholders}))
                      AND session_id IS NOT NULL
                )""",
            [*note_ids, *note_ids],
        )
        row = await cursor.fetchone()
        return row[0]

    # ── Q-Values and Feedback ────────────────────────────────────

    async def update_qvalue(self, note_id: str, q_value: float) -> None:
        """Set the Q-value for a single note."""
        async with self.transaction():
            await self._db.execute(
                "UPDATE notes SET q_value = ?, updated_at = ? WHERE id = ?",
                (q_value, _utcnow(), note_id),
            )

    async def batch_update_qvalues(self, updates: dict[str, float]) -> None:
        """Set Q-values for multiple notes in a single transaction."""
        if not updates:
            return
        now = _utcnow()
        async with self.transaction():
            await self._db.executemany(
                "UPDATE notes SET q_value = ?, updated_at = ? WHERE id = ?",
                [(q_value, now, note_id) for note_id, q_value in updates.items()],
            )

    async def get_qvalues(
        self, peer_id: str, limit: int = 100
    ) -> dict[str, float]:
        """Return {note_id: q_value} for a peer's most recent live notes.

        Ordered by created_at descending; dict insertion order preserves it.
        """
        cursor = await self._db.execute(
            """SELECT id, q_value FROM notes
               WHERE peer_id = ? AND is_invalidated = 0
               ORDER BY created_at DESC, id DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return {row["id"]: row["q_value"] for row in rows}

    async def get_notes_by_qvalue(
        self, peer_id: str, limit: int = 10
    ) -> list[Note]:
        """Return a peer's live notes sorted by q_value descending."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND is_invalidated = 0
               ORDER BY q_value DESC, created_at DESC, id DESC
               LIMIT ?""",
            (peer_id, limit),
        )
        rows = await cursor.fetchall()
        return [Note.from_row(dict(r)) for r in rows]

    async def invalidate_note(
        self, note_id: str, invalidated_by: str | None = None
    ) -> Note | None:
        """Mark a note and every note merged with it as wrong.

        Records the note that replaced them, and retires the inferences drawn
        from any of them. Nothing is deleted: invalidated notes are left out of
        every search, count and Dreamer request instead.
        """
        async with self.transaction():
            cursor = await self._db.execute(
                """WITH root(id) AS (
                       SELECT COALESCE(canonical_note_id, id) FROM notes WHERE id = ?
                   )
                   SELECT id FROM notes
                   WHERE (id IN (SELECT id FROM root)
                          OR canonical_note_id IN (SELECT id FROM root))
                     AND (id = ? OR is_invalidated = 0)
                     AND id IS NOT ?""",
                (note_id, note_id, invalidated_by),
            )
            note_ids = [row["id"] for row in await cursor.fetchall()]
            now = _utcnow()
            await self._db.executemany(
                """UPDATE notes
                   SET is_invalidated = 1, invalidated_by = ?, updated_at = ?
                   WHERE id = ?""",
                [(invalidated_by, now, nid) for nid in note_ids],
            )
            if invalidated_by is not None:
                await self._take_over_links(note_ids, invalidated_by)
            await self.retire_dependents(note_ids)
        return await self.get_note(note_id)

    async def settle_note(
        self, note_id: str, keep: list[str] | tuple[str, ...] = (), **fields: object
    ) -> Note:
        """Store another reading of a note, and undo what came of the one before.

        The note leaves the group it was merged with, loses its links and goes back to
        dedup and the Dreamer, like a new one. What it had replaced holds again. The
        statements drawn from it are retired, except those in `keep`, which are live
        afterwards even if they were not before.
        """
        async with self.transaction():
            note = await self.get_note(note_id)
            await self.retire_dependents([note_id], keep=keep)
            for statement_id in keep:
                await self.update_note(statement_id, is_invalidated=False)
            if note.canonical_note_id is not None:
                await self._db.execute(
                    """UPDATE notes SET evidence_count = MAX(evidence_count - 1, 1), is_buffered = 1
                       WHERE id = ?""",
                    (note.canonical_note_id,),
                )
            await self._db.execute(
                """UPDATE notes
                   SET canonical_note_id = NULL, is_buffered = 1, dreamed_at = NULL
                   WHERE canonical_note_id = ?""",
                (note_id,),
            )
            # A correction replaced something before anybody settled a word of it.
            kept_type = "supersedes" if note.correction_of and not note.unclear else ""
            await self._db.execute(
                """UPDATE notes SET dreamed_at = NULL WHERE id IN (
                       SELECT COALESCE(old.canonical_note_id, old.id)
                       FROM links JOIN notes AS old ON old.id = target_note_id
                       WHERE link_type = 'supersedes' AND source_note_id = ?
                         AND link_type != ?
                   )""",
                (note_id, kept_type),
            )
            await self._db.execute(
                """DELETE FROM links
                   WHERE (source_note_id = ? OR target_note_id = ?)
                     AND link_type NOT IN ('derived_from', ?)""",
                (note_id, note_id, kept_type),
            )
            await self._db.execute("DELETE FROM colbert_tokens WHERE note_id = ?", (note_id,))
            await self._db.execute("DELETE FROM entity_mentions WHERE note_id = ?", (note_id,))
            return await self.update_note(
                note_id, canonical_note_id=None, evidence_count=1, is_buffered=True,
                dreamed_at=None, zvec_id=None, **fields,
            )

    async def _take_over_links(self, note_ids: list[str], new_id: str) -> None:
        """Let a correction replace whatever the corrected notes had replaced.

        Not the other way round: a correction is newer than anything that may
        have replaced the note it corrects.
        """
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"""SELECT target_note_id, metadata FROM links
                WHERE link_type = 'supersedes' AND source_note_id IN ({placeholders})""",
            note_ids,
        )
        for row in await cursor.fetchall():
            old_quote = json.loads(row["metadata"]).get("old_quote")
            await self.supersede_note(row["target_note_id"], new_id, old_quote)

    async def replace_rewritten(self, note_ids: list[str]) -> None:
        """Invalidate notes in a model's wording once the exact words are saved.

        Unlike a correction this says nothing about notes merged with them: those
        may hold the exact words of another message. They return to dedup and the
        Dreamer.
        """
        if not note_ids:
            return
        placeholders = ", ".join("?" for _ in note_ids)
        async with self.transaction():
            await self._db.execute(
                f"""WITH root(id) AS (
                        SELECT COALESCE(canonical_note_id, id) FROM notes
                        WHERE id IN ({placeholders})
                    ), member(id) AS (
                        SELECT id FROM notes
                        WHERE id IN (SELECT id FROM root)
                           OR canonical_note_id IN (SELECT id FROM root)
                    )
                    UPDATE notes
                    SET dreamed_at = CASE WHEN canonical_note_id IS NULL
                                          THEN dreamed_at END,
                        canonical_note_id = NULL, evidence_count = 1, is_buffered = 1
                    WHERE id IN (SELECT id FROM member)
                      AND (canonical_note_id IS NOT NULL OR id IN (
                          SELECT canonical_note_id FROM notes
                          WHERE canonical_note_id IS NOT NULL))""",
                note_ids,
            )
            await self._db.execute(
                f"""UPDATE notes SET is_invalidated = 1, updated_at = ?
                    WHERE id IN ({placeholders})""",
                [_utcnow(), *note_ids],
            )
            await self.retire_dependents(note_ids)

    # ── Notes that replace or contradict each other ──────────────

    async def get_groups(self, note_ids: list[str]) -> dict[str, list[Note]]:
        """Return each note's live group: itself, what it was merged with, all copies.

        A group says one thing, and it is as new as its latest copy.
        """
        if not note_ids:
            return {}
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"""WITH root(id) AS (
                    SELECT COALESCE(canonical_note_id, id) FROM notes
                    WHERE id IN ({placeholders})
                )
                SELECT * FROM notes
                WHERE id IN (SELECT id FROM root)
                   OR canonical_note_id IN (SELECT id FROM root)
                ORDER BY created_at, id""",
            note_ids,
        )
        members: dict[str, list[Note]] = {}
        root_of: dict[str, str] = {}
        for row in await cursor.fetchall():
            note = Note.from_row(dict(row))
            root_of[note.id] = note.canonical_note_id or note.id
            if not note.is_invalidated:
                members.setdefault(root_of[note.id], []).append(note)
        return {i: members.get(root_of[i], []) for i in note_ids if i in root_of}

    async def get_places(self, notes: list[Note]) -> dict[str, Place]:
        """Return where in time each note was said. See said_before()."""
        message_ids = list({n.source_message_id for n in notes if n.source_message_id})
        placeholders = ", ".join("?" for _ in message_ids)
        cursor = await self._db.execute(
            f"SELECT id, rowid AS number FROM messages WHERE id IN ({placeholders})",
            message_ids,
        )
        numbers = {row["id"]: row["number"] for row in await cursor.fetchall()}
        return {
            n.id: Place(
                n.created_at, n.session_id, numbers.get(n.source_message_id, 0),
                n.source_start or 0, n.id,
            )
            for n in notes
        }

    async def supersede_note(
        self, old_id: str, new_id: str, old_quote: str | None = None,
        new_quote: str | None = None,
    ) -> bool:
        """Record that a note, or the part of it in `old_quote`, no longer holds.

        Nothing is deleted. Retires the inferences drawn from the old note and its
        copies. Returns False, and changes nothing, if the new one was itself
        replaced by the old, however indirectly.
        """
        async with self.transaction():
            groups = await self.get_groups([old_id, new_id])
            old_group = {n.id for n in groups.get(old_id, [])} | {old_id}
            new_group = {n.id for n in groups.get(new_id, [])} | {new_id}
            reached: set[str] = set()
            found = old_group
            while found:
                if found & new_group:
                    logger.warning("Not letting %s replace %s: it is a circle", new_id, old_id)
                    return False
                reached |= found
                placeholders = ", ".join("?" for _ in found)
                cursor = await self._db.execute(
                    f"""SELECT target_note_id FROM links
                        WHERE link_type = 'supersedes' AND source_note_id IN ({placeholders})""",
                    list(found),
                )
                targets = [row["target_note_id"] for row in await cursor.fetchall()]
                further = await self.get_groups(targets)
                found = {n.id for group in further.values() for n in group} - reached
            await self._db.execute(
                """INSERT OR IGNORE INTO links
                   (id, source_note_id, target_note_id, link_type, strength, metadata)
                   VALUES (?, ?, ?, 'supersedes', 1.0, ?)""",
                (generate_id(), new_id, old_id,
                 json.dumps({"old_quote": old_quote, "new_quote": new_quote})),
            )
            await self.retire_dependents(list(old_group))
        return True

    async def get_replacements(self, note_ids: list[str]) -> dict[str, Replacement]:
        """Return what replaced each of these notes, for those that were replaced.

        Being replaced is a property of the whole group: a merged copy is as
        outdated as the note it was merged into.
        """
        found: dict[str, Replacement] = {}
        roots: dict[str, str] = {}
        by_root: dict[str, Replacement] = {}
        latest: dict[str, Note] = {}
        wanted = list(dict.fromkeys(note_ids))
        # Upwards from each note to what replaced it, until nothing did.
        while wanted:
            for note_id, group in (await self.get_groups(wanted)).items():
                if group:
                    roots[note_id] = group[0].canonical_note_id or group[0].id
                    places = await self.get_places(group)
                    latest[roots[note_id]] = max(group, key=lambda n: places[n.id].sort_key)
            open_roots = [r for r in {roots[i] for i in wanted if i in roots} if r not in by_root]
            placeholders = ", ".join("?" for _ in open_roots)
            cursor = await self._db.execute(
                f"""SELECT COALESCE(old.canonical_note_id, old.id) AS root,
                           old.content, links.metadata, links.source_note_id
                    FROM links
                    JOIN notes AS old ON old.id = links.target_note_id
                    JOIN notes AS new ON new.id = links.source_note_id
                    WHERE links.link_type = 'supersedes' AND new.is_invalidated = 0
                      AND COALESCE(old.canonical_note_id, old.id) IN ({placeholders})
                    ORDER BY new.created_at, new.id""",
                open_roots,
            )
            rows = await cursor.fetchall()
            sources = await self.get_notes_by_ids(list({r["source_note_id"] for r in rows}))
            for row in rows:
                by_root.setdefault(row["root"], Replacement()).add(
                    row["content"], json.loads(row["metadata"]).get("old_quote"),
                    sources[row["source_note_id"]],
                )
            wanted = [i for i in sources if i not in roots]

        def _newest(note: Note) -> Note:
            """Follow a replacement to the last one, as long as all of it was replaced."""
            passed: set[str] = set()
            while (
                (root := roots.get(note.id)) is not None and root not in passed
                and root in by_root and by_root[root].is_whole
            ):
                passed.add(root)
                note = by_root[root].parts[-1].note
            return latest.get(roots.get(note.id, ""), note)

        for replacement in by_root.values():
            newest = {n.id: n for n in (_newest(part.note) for part in replacement.parts)}
            replacement.newest = sorted(
                newest.values(), key=lambda n: (n.created_at, n.id), reverse=True
            )
        for note_id in note_ids:
            if roots.get(note_id) in by_root:
                found[note_id] = by_root[roots[note_id]]
        return found

    async def get_superseded_notes(self, peer_id: str) -> list[Note]:
        """Return a peer's live notes that a later one replaced, in whole or in part."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND is_invalidated = 0
                 AND COALESCE(canonical_note_id, id) IN (
                     SELECT COALESCE(old.canonical_note_id, old.id)
                     FROM links
                     JOIN notes AS old ON old.id = links.target_note_id
                     JOIN notes AS new ON new.id = links.source_note_id
                     WHERE links.link_type = 'supersedes' AND new.is_invalidated = 0
                 )""",
            (peer_id,),
        )
        return [Note.from_row(dict(r)) for r in await cursor.fetchall()]

    async def get_conflicts(self, note_ids: list[str]) -> list[tuple[str, str]]:
        """Return the pairs among these notes that contradict each other, both ways round.

        Only links that carry checked quotes count: before there were any, a model
        created such links on its word alone.
        """
        groups = await self.get_groups(note_ids)
        roots = {i: g[0].canonical_note_id or g[0].id for i, g in groups.items() if g}
        placeholders = ", ".join("?" for _ in roots)
        cursor = await self._db.execute(
            f"""SELECT COALESCE(a.canonical_note_id, a.id) AS a,
                       COALESCE(b.canonical_note_id, b.id) AS b
                FROM links
                JOIN notes AS a ON a.id = links.source_note_id
                JOIN notes AS b ON b.id = links.target_note_id
                WHERE links.link_type = 'contradicts'
                  AND json_extract(links.metadata, '$.old_quote') IS NOT NULL
                  AND a.is_invalidated = 0 AND b.is_invalidated = 0
                  AND COALESCE(a.canonical_note_id, a.id) IN ({placeholders})
                  AND COALESCE(b.canonical_note_id, b.id) IN ({placeholders})""",
            [*roots.values(), *roots.values()],
        )
        linked = {frozenset((row["a"], row["b"])) for row in await cursor.fetchall()}
        if not linked:
            return []
        replaced = await self.get_replacements(note_ids)
        open_ids = [i for i in roots if i not in replaced or not replaced[i].is_whole]
        return [
            (a, b) for a in open_ids for b in open_ids
            if frozenset((roots[a], roots[b])) in linked
        ]

    async def get_related_pairs(self, note_ids: list[str]) -> set[frozenset[str]]:
        """Return the pairs of canonical notes that have been compared and related."""
        placeholders = ", ".join("?" for _ in note_ids)
        cursor = await self._db.execute(
            f"""SELECT COALESCE(a.canonical_note_id, a.id) AS a,
                       COALESCE(b.canonical_note_id, b.id) AS b
                FROM links
                JOIN notes AS a ON a.id = links.source_note_id
                JOIN notes AS b ON b.id = links.target_note_id
                WHERE (links.link_type = 'supersedes' OR (
                          links.link_type = 'contradicts'
                          AND json_extract(links.metadata, '$.old_quote') IS NOT NULL))
                  AND COALESCE(a.canonical_note_id, a.id) IN ({placeholders})
                  AND COALESCE(b.canonical_note_id, b.id) IN ({placeholders})""",
            [*note_ids, *note_ids],
        )
        return {frozenset((row["a"], row["b"])) for row in await cursor.fetchall()}

    async def count_waiting_notes(self, peer_id: str) -> int:
        """Count the live notes that dedup or the Dreamer has yet to process."""
        cursor = await self._db.execute(
            """SELECT COUNT(*) FROM notes
               WHERE peer_id = ? AND is_invalidated = 0 AND note_type != 'inference'
                 AND canonical_note_id IS NULL AND (is_buffered = 1 OR dreamed_at IS NULL)""",
            (peer_id,),
        )
        return (await cursor.fetchone())[0]

    async def get_corrected_notes(self, peer_id: str) -> list[Note]:
        """Return a peer's invalidated notes that another note replaced."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND is_invalidated = 1 AND invalidated_by IS NOT NULL""",
            (peer_id,),
        )
        return [Note.from_row(dict(r)) for r in await cursor.fetchall()]

    async def retire_dependents(
        self, note_ids: list[str], keep: list[str] | tuple[str, ...] = ()
    ) -> list[str]:
        """Invalidate the inferences that rest on any of the given notes, or beside them.

        Beside means on a note of the same message whose passage holds their words: the
        Dreamer read those too.

        The other notes they rested on go back to the Dreamer, which can then
        conclude again from what is left. So does a note of which a part still
        holds. Returns the retired inferences. Those in `keep` stay.

        Only inferences are followed: the Dreamer may also put a `derived_from`
        link between two things the user said, and those stand on their own.
        """
        retired: list[str] = []
        async with self.transaction():
            given = ", ".join("?" for _ in note_ids)
            cursor = await self._db.execute(
                f"""SELECT DISTINCT other.id FROM notes AS old
                    JOIN notes AS other ON other.source_message_id = old.source_message_id
                    WHERE old.id IN ({given}) AND other.is_invalidated = 0
                      AND other.passage_start < old.source_end
                      AND old.source_start < other.passage_end""",
                note_ids,
            )
            fallen = list({*note_ids, *(row["id"] for row in await cursor.fetchall())})
            while fallen:
                placeholders = ", ".join("?" for _ in fallen)
                kept = ", ".join("?" for _ in keep)
                cursor = await self._db.execute(
                    f"""UPDATE notes SET is_invalidated = 1, updated_at = ?
                        WHERE note_type = ? AND is_invalidated = 0 AND id NOT IN ({kept})
                          AND id IN (
                            SELECT source_note_id FROM links
                            WHERE link_type = 'derived_from'
                              AND target_note_id IN ({placeholders})
                        )
                        RETURNING id""",
                    [_utcnow(), NOTE_TYPE_INFERENCE, *keep, *fallen],
                )
                fallen = [row["id"] for row in await cursor.fetchall()]
                retired.extend(fallen)

            if retired:
                sources = ", ".join("?" for _ in retired)
                # The Dreamer sees a merged note only through its canonical one.
                cursor = await self._db.execute(
                    f"""SELECT id FROM notes
                        WHERE is_invalidated = 0 AND id IN (
                            SELECT COALESCE(notes.canonical_note_id, notes.id)
                            FROM links JOIN notes ON notes.id = links.target_note_id
                            WHERE links.link_type = 'derived_from'
                              AND links.source_note_id IN ({sources})
                        )""",
                    retired,
                )
                evidence = [row["id"] for row in await cursor.fetchall()]
                replaced = await self.get_replacements(evidence)
                await self._db.executemany(
                    "UPDATE notes SET dreamed_at = NULL WHERE id = ?",
                    [(i,) for i in evidence if i not in replaced or not replaced[i].is_whole],
                )
                logger.info("Retired %d inferences with their evidence", len(retired))
        return retired

    # ── Words that could mean several things ─────────────────────

    async def get_unclear_notes(self, message_ids: Collection[str]) -> list[Note]:
        """Return the live notes from these messages that have an open word."""
        placeholders = ", ".join("?" for _ in message_ids)
        cursor = await self._db.execute(
            f"""SELECT * FROM notes
                WHERE source_message_id IN ({placeholders}) AND unclear != '[]'
                  AND is_invalidated = 0""",
            list(message_ids),
        )
        notes = [Note.from_row(dict(r)) for r in await cursor.fetchall()]
        return [note for note in notes if note.open_words]

    async def get_statements_on(self, note_id: str) -> list[Note]:
        """Return the statements that rest or rested on a note, newest first.

        Also those that are retired by now, unless the user corrected them or something
        else they rested on fell away as well.
        """
        cursor = await self._db.execute(
            """SELECT statements.* FROM notes AS statements
               JOIN links ON links.source_note_id = statements.id
               WHERE links.link_type = 'derived_from' AND links.target_note_id = ?
                 AND statements.invalidated_by IS NULL
                 AND NOT EXISTS (
                     SELECT 1 FROM links AS other JOIN notes ON notes.id = other.target_note_id
                     WHERE other.link_type = 'derived_from'
                       AND other.source_note_id = statements.id AND notes.is_invalidated = 1)
               ORDER BY statements.created_at DESC, statements.id DESC""",
            (note_id,),
        )
        return [Note.from_row(dict(r)) for r in await cursor.fetchall()]

    # ── Statements and their evidence ────────────────────────────

    async def get_statements(self, peer_id: str) -> list[Note]:
        """Return the live statements that the Dreamer drew, newest evidence first."""
        cursor = await self._db.execute(
            """SELECT * FROM notes
               WHERE peer_id = ? AND statement_kind IS NOT NULL AND is_invalidated = 0
               ORDER BY created_at DESC, id DESC""",
            (peer_id,),
        )
        return [Note.from_row(dict(r)) for r in await cursor.fetchall()]

    async def get_corrected_statements(self, peer_id: str) -> list[tuple[Note, str]]:
        """Return the statements that the user corrected, each with the time of that."""
        cursor = await self._db.execute(
            """SELECT old.*, new.created_at AS corrected_at
               FROM notes AS old JOIN notes AS new ON new.correction_of = old.id
               WHERE old.peer_id = ? AND old.statement_kind IS NOT NULL
               ORDER BY new.created_at""",
            (peer_id,),
        )
        found = []
        for row in await cursor.fetchall():
            data = dict(row)
            corrected_at = data.pop("corrected_at")
            found.append((Note.from_row(data), corrected_at))
        return found

    async def get_evidence(self, statement_ids: list[str]) -> dict[str, list[Evidence]]:
        """Return the live notes behind each statement with their quotes, newest first."""
        placeholders = ", ".join("?" for _ in statement_ids)
        cursor = await self._db.execute(
            f"""SELECT notes.*, links.source_note_id AS statement_id,
                       links.metadata AS link_metadata
                FROM links JOIN notes ON notes.id = links.target_note_id
                WHERE links.link_type = 'derived_from' AND notes.is_invalidated = 0
                  AND json_extract(links.metadata, '$.quote') IS NOT NULL
                  AND links.source_note_id IN ({placeholders})
                ORDER BY notes.created_at DESC, notes.id DESC""",
            statement_ids,
        )
        found: dict[str, list[Evidence]] = {}
        for row in await cursor.fetchall():
            data = dict(row)
            statement_id = data.pop("statement_id")
            metadata = json.loads(data.pop("link_metadata"))
            found.setdefault(statement_id, []).append(Evidence(
                note=Note.from_row(data), quote=metadata["quote"],
                disputed_by=metadata.get("disputed_by"),
            ))
        return found

    async def get_opposing(self, note_ids: list[str]) -> dict[str, list[Note]]:
        """Return, for each note, those that contradict it while both still hold."""
        groups = await self.get_groups(note_ids)
        roots = {i: g[0].canonical_note_id or g[0].id for i, g in groups.items() if g}
        placeholders = ", ".join("?" for _ in roots)
        cursor = await self._db.execute(
            f"""SELECT source_note_id AS a, target_note_id AS b,
                       COALESCE(one.canonical_note_id, one.id) AS root_a,
                       COALESCE(two.canonical_note_id, two.id) AS root_b
                FROM links
                JOIN notes AS one ON one.id = source_note_id
                JOIN notes AS two ON two.id = target_note_id
                WHERE link_type = 'contradicts'
                  AND one.is_invalidated = 0 AND two.is_invalidated = 0
                  AND (COALESCE(one.canonical_note_id, one.id) IN ({placeholders})
                       OR COALESCE(two.canonical_note_id, two.id) IN ({placeholders}))""",
            [*roots.values(), *roots.values()],
        )
        rows = await cursor.fetchall()
        replaced = await self.get_replacements([row[side] for row in rows for side in "ab"])
        notes = await self.get_notes_by_ids([row[side] for row in rows for side in "ab"])
        found: dict[str, list[Note]] = {}
        for row in rows:
            if any(row[side] in replaced and replaced[row[side]].is_whole for side in "ab"):
                continue
            for mine, other in (("root_a", "b"), ("root_b", "a")):
                for note_id, root in roots.items():
                    if root == row[mine]:
                        found.setdefault(note_id, []).append(notes[row[other]])
        return found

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
        async with self.transaction():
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
        async with self.transaction():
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
        async with self.transaction():
            await self._db.execute(
                f"UPDATE agent_topic_tracker SET {', '.join(sets)} WHERE id = ?", values
            )
        return await self.get_agent_topic(topic_id)

    async def get_agent_topic(self, topic_id: str) -> dict | None:
        """Get one tracked topic by ID."""
        cursor = await self._db.execute(
            "SELECT * FROM agent_topic_tracker WHERE id = ?", (topic_id,)
        )
        row = await cursor.fetchone()
        return dict(row) if row is not None else None
