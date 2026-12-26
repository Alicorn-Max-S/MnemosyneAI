"""The behavioral tables: what is reviewed, and what was seen there."""

import json
import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from mnemosyne.behavior.validate import Observation
from mnemosyne.config import (
    BEHAVIOR_REVIEW_MAX_AGE_DAYS,
    BEHAVIOR_SESSION_IDLE_HOURS,
    FORGOTTEN_CHAR,
    SIGNAL_RESTART_SECONDS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import BehavioralNote, Message, Session
from mnemosyne.utils.ids import generate_id
from mnemosyne.utils.timestamps import to_timestamp

logger = logging.getLogger(__name__)

KIND_DIRECT = "direct"
KIND_INFERENCE = "inference"

# A conversation in which something was forgotten is not reviewed. The agent's replies may
# repeat the words, and a new note would bring them back. Takes FORGOTTEN_CHAR.
_NOTHING_FORGOTTEN = "SUM(instr(m.content, ?)) = 0"


@dataclass(frozen=True)
class Review:
    """A conversation as it was when its review began."""

    session: Session
    messages: list[Message]     # in the order they were said
    new_ids: frozenset[str]     # stored since the last review
    reviewed: int               # how many messages that one had seen
    next_started_at: str | None = None  # the user's next conversation, if it began soon after
    next_message: Message | None = None


class BehaviorStore:
    """Reads and writes the behavioral tables."""

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with the store that owns the connection."""
        self._db = db

    async def sessions_to_review(self, peer_id: str) -> list[str]:
        """Return the conversations that wait for a review, the latest first.

        They have at least one answer and two user messages, messages that no review has
        seen, and are over: ended, or silent for BEHAVIOR_SESSION_IDLE_HOURS. Those older
        than BEHAVIOR_REVIEW_MAX_AGE_DAYS are left out, and those with something forgotten.
        """
        now = datetime.now(UTC)
        cursor = await self._db.connection.execute(
            """SELECT s.id FROM sessions AS s
               JOIN messages AS m ON m.session_id = s.id
               LEFT JOIN session_reviews AS r ON r.session_id = s.id
               WHERE s.peer_id = ?
               GROUP BY s.id
               HAVING SUM(m.role = 'assistant') >= 1 AND SUM(m.role = 'user') >= 2
                  AND COUNT(*) > COALESCE(r.message_count, 0)
                  AND MAX(m.created_at) >= ?
                  AND (s.ended_at >= MAX(m.created_at) OR MAX(m.created_at) <= ?)
                  AND """ + _NOTHING_FORGOTTEN + """
               ORDER BY MAX(m.created_at) DESC, s.id DESC""",
            (
                peer_id,
                to_timestamp(now - timedelta(days=BEHAVIOR_REVIEW_MAX_AGE_DAYS)),
                to_timestamp(now - timedelta(hours=BEHAVIOR_SESSION_IDLE_HOURS)),
                FORGOTTEN_CHAR,
            ),
        )
        return [row["id"] for row in await cursor.fetchall()]

    async def begin_review(self, session_id: str) -> Review | None:
        """Read a conversation, or return None if it is gone."""
        session = await self._db.get_session(session_id)
        if session is None:
            return None
        reviewed = await self._reviewed(session_id)
        cursor = await self._db.connection.execute(
            "SELECT id FROM messages WHERE session_id = ? ORDER BY rowid", (session_id,)
        )
        stored = [row["id"] for row in await cursor.fetchall()]
        messages = [m for m in await self._db.get_messages(session_id) if m.id in set(stored)]
        following = await self._next_session(session, messages[-1]) if messages else None
        return Review(
            session, messages, frozenset(stored[reviewed:]), reviewed,
            following and following.started_at, following and await self._first_message(following),
        )

    async def _reviewed(self, session_id: str) -> int:
        """Return how many messages the last review of a conversation had seen."""
        cursor = await self._db.connection.execute(
            "SELECT message_count FROM session_reviews WHERE session_id = ?", (session_id,)
        )
        row = await cursor.fetchone()
        return row["message_count"] if row is not None else 0

    async def _next_session(self, session: Session, last: Message) -> Session | None:
        """Return the conversation the user began within minutes after a message."""
        latest = datetime.fromisoformat(last.created_at) + timedelta(seconds=SIGNAL_RESTART_SECONDS)
        cursor = await self._db.connection.execute(
            """SELECT * FROM sessions
               WHERE peer_id = ? AND id != ? AND started_at BETWEEN ? AND ?
               ORDER BY started_at, id LIMIT 1""",
            (session.peer_id, session.id, last.created_at, to_timestamp(latest)),
        )
        row = await cursor.fetchone()
        return Session.from_row(dict(row)) if row is not None else None

    async def _first_message(self, session: Session) -> Message | None:
        """Return the first thing the user said in a conversation."""
        cursor = await self._db.connection.execute(
            """SELECT * FROM messages WHERE session_id = ? AND role = 'user'
               ORDER BY created_at, rowid LIMIT 1""",
            (session.id,),
        )
        row = await cursor.fetchone()
        return Message.from_row(dict(row)) if row is not None else None

    async def save_review(
        self, review: Review, observations: Sequence[Observation],
        vectors: Sequence[Sequence[float]],
    ) -> bool:
        """Store what a review saw, and that the conversation is reviewed, or neither.

        A review takes minutes. Nothing is stored if the conversation is gone by then, if
        something in it was forgotten, or if another review came first.

        Args:
            review: What begin_review() returned.
            observations: What validate() let through.
            vectors: The vector of each, from vector_text().

        Returns:
            Whether it was stored.
        """
        session = review.session
        db = self._db.connection
        async with self._db.transaction():
            cursor = await db.execute(
                """SELECT m.session_id FROM messages AS m WHERE m.session_id = ?
                   GROUP BY m.session_id HAVING """ + _NOTHING_FORGOTTEN,
                (session.id, FORGOTTEN_CHAR),
            )
            is_whole = await cursor.fetchone() is not None
            if not is_whole or await self._reviewed(session.id) != review.reviewed:
                logger.info("Session %s changed during its review", session.id)
                return False
            for item, vector in zip(observations, vectors, strict=True):
                await db.execute(
                    """INSERT INTO behavioral_notes
                       (id, peer_id, kind, valence, context, trigger, behavior, reaction,
                        behavior_quote, reaction_quote, lesson, confirmation,
                        is_standing_instruction, signals, session_id, behavior_message_id,
                        source_message_id, embedding, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        generate_id(), session.peer_id, KIND_DIRECT, item.valence, item.context,
                        item.trigger, item.behavior, item.reaction, item.behavior_quote,
                        item.reaction_quote, item.lesson, item.confirmation,
                        item.is_standing_instruction, json.dumps(item.signals), session.id,
                        item.behavior_message.id,
                        item.reaction_message.id if item.reaction_message else None,
                        np.asarray(vector, dtype=np.float32).tobytes(), item.created_at,
                    ),
                )
            await db.execute(
                """INSERT INTO session_reviews (session_id, peer_id, message_count)
                   VALUES (?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET message_count = excluded.message_count,
                       reviewed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')""",
                (session.id, session.peer_id, len(review.messages)),
            )
        return True

    async def list_notes(
        self, peer_id: str, kind: str | None = None, session_ids: Collection[str] | None = None,
    ) -> list[BehavioralNote]:
        """Return a peer's behavioral notes, the oldest first.

        Args:
            peer_id: Whose they are.
            kind: "direct" or "inference". Both if not given.
            session_ids: Only what was seen in these conversations.
        """
        cursor = await self._db.connection.execute(
            """SELECT * FROM behavioral_notes
               WHERE peer_id = ? AND (? IS NULL OR kind = ?)
                 AND (? IS NULL OR session_id IN (SELECT value FROM json_each(?)))
               ORDER BY created_at, id""",
            (peer_id, kind, kind, *([None if session_ids is None else json.dumps(list(session_ids))] * 2)),
        )
        return [BehavioralNote.from_row(dict(row)) for row in await cursor.fetchall()]


def vector_text(trigger: str | None, lesson: str) -> str:
    """Return what a behavioral note is found by: the situation, and what to do in it."""
    return f"{trigger}. {lesson}" if trigger else lesson
