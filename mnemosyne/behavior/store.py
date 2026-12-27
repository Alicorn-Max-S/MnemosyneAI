"""The behavioral tables: what is reviewed, and what was seen there."""

import json
import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np

from mnemosyne.behavior.honesty import hides_problems
from mnemosyne.behavior.scoring import (
    Candidate,
    Reaction,
    choose,
    is_confirmed,
    strength,
    weight,
)
from mnemosyne.behavior.validate import Observation
from mnemosyne.config import (
    BEHAVIOR_CROWD,
    BEHAVIOR_MAX_DIRECT,
    BEHAVIOR_MAX_INFERENCES,
    BEHAVIOR_MAX_RESULTS,
    BEHAVIOR_MAX_SUCCESSES,
    BEHAVIOR_MIN_LEAD,
    BEHAVIOR_MIN_LEAD_INFERENCE,
    BEHAVIOR_RETRY_DAYS,
    BEHAVIOR_REVIEW_MAX_AGE_DAYS,
    BEHAVIOR_SESSION_IDLE_HOURS,
    BEHAVIOR_SIMILARITY_FLOOR,
    FORGOTTEN_CHAR,
    SIGNAL_RESTART_SECONDS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import BehavioralNote, BehavioralResult, Guideline, Message, Session
from mnemosyne.utils.ids import generate_id
from mnemosyne.utils.timestamps import to_timestamp

logger = logging.getLogger(__name__)

KIND_DIRECT = "direct"
KIND_INFERENCE = "inference"
ELSEWHERE = " (in something that is not part of the conversation)"
SCOPE_UNIVERSAL = "universal"
SCOPE_SITUATIONAL = "situational"
ACTIVE = "active"
DISMISSED = "dismissed"
SUPPORTS = "supports"
CONTRADICTS = "contradicts"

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


@dataclass
class EvidenceOf:
    """The direct notes for and against an inference, the newest first."""

    supports: list[BehavioralNote] = field(default_factory=list)
    contradicts: list[BehavioralNote] = field(default_factory=list)


@dataclass(frozen=True)
class NewInference:
    """An inference to store."""

    lesson: str
    trigger: str | None
    scope: str
    supports: list[str]             # IDs of direct notes
    vector: Sequence[float]         # from vector_text()


@dataclass
class Changes:
    """What one look at the direct notes led to."""

    new: list[NewInference] = field(default_factory=list)
    links: list[tuple[str, str, str]] = field(default_factory=list)  # inference, direct, relation


class BehaviorStore:
    """Reads and writes the behavioral tables."""

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with the store that owns the connection."""
        self._db = db

    async def sessions_to_review(self, peer_id: str, due_only: bool = False) -> list[str]:
        """Return the conversations that wait for a review, the latest first.

        They have at least one answer and two user messages, messages that no review has
        seen, and are over: ended, or silent for BEHAVIOR_SESSION_IDLE_HOURS. Those older
        than BEHAVIOR_REVIEW_MAX_AGE_DAYS are left out, and those with something forgotten.
        With `due_only` also those whose review failed not long ago.
        """
        now = datetime.now(UTC)
        cursor = await self._db.connection.execute(
            """SELECT s.id FROM sessions AS s
               JOIN messages AS m ON m.session_id = s.id
               LEFT JOIN session_reviews AS r ON r.session_id = s.id
               LEFT JOIN review_failures AS f ON f.session_id = s.id
               WHERE s.peer_id = ?
               GROUP BY s.id
               HAVING SUM(m.role = 'assistant') >= 1 AND SUM(m.role = 'user') >= 2
                  AND COUNT(*) > COALESCE(r.message_count, 0)
                  AND MAX(m.created_at) >= ?
                  AND (s.ended_at >= MAX(m.created_at) OR MAX(m.created_at) <= ?)
                  AND (NOT ? OR f.retry_at IS NULL OR f.retry_at <= ?)
                  AND """ + _NOTHING_FORGOTTEN + """
               ORDER BY MAX(m.created_at) DESC, s.id DESC""",
            (
                peer_id,
                to_timestamp(now - timedelta(days=BEHAVIOR_REVIEW_MAX_AGE_DAYS)),
                to_timestamp(now - timedelta(hours=BEHAVIOR_SESSION_IDLE_HOURS)),
                due_only, to_timestamp(now),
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

    async def record_failures(self, session_ids: Collection[str]) -> None:
        """Let conversations wait before their next review, twice as long each time.

        One that no model can answer for would else be paid for every day. It is never given
        up, since the provider may have been down, but until it is too old to be reviewed
        that is eight tries at most.
        """
        now = datetime.now(UTC)
        async with self._db.transaction():
            for session_id in session_ids:
                cursor = await self._db.connection.execute(
                    "SELECT attempts FROM review_failures WHERE session_id = ?", (session_id,)
                )
                row = await cursor.fetchone()
                attempts = 1 if row is None else row["attempts"] + 1
                wait = timedelta(days=BEHAVIOR_RETRY_DAYS * 2 ** (attempts - 1))
                await self._db.connection.execute(
                    """INSERT OR REPLACE INTO review_failures (session_id, attempts, retry_at)
                       VALUES (?, ?, ?)""", (session_id, attempts, to_timestamp(now + wait)),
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
                        item.trigger, item.behavior + (ELSEWHERE if item.is_elsewhere else ""),
                        item.reaction, item.behavior_quote,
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
            await db.execute("DELETE FROM review_failures WHERE session_id = ?", (session.id,))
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

    # ── Inferences ──────────────────────────────────────────────────

    async def notes_to_distill(
        self, peer_id: str, skip: Collection[str] = (), limit: int | None = None,
    ) -> list[BehavioralNote]:
        """Return the direct notes that support nothing yet, unseen ones first, then the newest.

        One that the distiller has seen comes back beside the unseen, so that a second
        occurrence weeks later can pair with it.
        """
        cursor = await self._db.connection.execute(
            """SELECT * FROM behavioral_notes AS n
               WHERE peer_id = ? AND kind = 'direct' AND status = 'active'
                 AND id NOT IN (SELECT value FROM json_each(?))
                 AND NOT EXISTS (SELECT 1 FROM behavioral_evidence
                                 WHERE direct_id = n.id AND relation = 'supports')
               ORDER BY distilled_at IS NOT NULL, created_at DESC, id DESC
               LIMIT ?""",
            (peer_id, json.dumps(list(skip)), -1 if limit is None else limit),
        )
        return [BehavioralNote.from_row(dict(row)) for row in await cursor.fetchall()]

    async def unseen(self, peer_id: str) -> list[str]:
        """Return the direct notes that the distiller has not seen, the newest first."""
        return [n.id for n in await self.notes_to_distill(peer_id) if n.distilled_at is None]

    async def inferences(self, peer_id: str) -> list[BehavioralNote]:
        """Return every inference, dismissed ones too, the oldest first."""
        return await self.list_notes(peer_id, KIND_INFERENCE)

    async def vectors_of(self, note_ids: Collection[str]) -> dict[str, np.ndarray]:
        """Return the stored vectors of behavioral notes."""
        cursor = await self._db.connection.execute(
            """SELECT id, embedding FROM behavioral_notes
               WHERE id IN (SELECT value FROM json_each(?)) AND embedding IS NOT NULL""",
            (json.dumps(list(note_ids)),),
        )
        return {
            row["id"]: np.frombuffer(row["embedding"], dtype=np.float32)
            for row in await cursor.fetchall()
        }

    async def evidence_of(self, inference_ids: Iterable[str]) -> dict[str, EvidenceOf]:
        """Return what speaks for and against inferences. A dismissed note does neither."""
        found = {i: EvidenceOf() for i in inference_ids}
        cursor = await self._db.connection.execute(
            """SELECT e.inference_id, e.relation, n.* FROM behavioral_evidence AS e
               JOIN behavioral_notes AS n ON n.id = e.direct_id
               WHERE n.status = 'active' AND e.inference_id IN (SELECT value FROM json_each(?))
               ORDER BY n.created_at DESC, n.id DESC""",
            (json.dumps(list(found)),),
        )
        for row in await cursor.fetchall():
            data = dict(row)
            evidence, relation = found[data.pop("inference_id")], data.pop("relation")
            side = evidence.supports if relation == SUPPORTS else evidence.contradicts
            side.append(BehavioralNote.from_row(data))
        return found

    async def save_distilled(
        self, peer_id: str, changes: Changes, seen_ids: Collection[str], erasures: int,
    ) -> bool:
        """Store what the distiller found, and which notes it has seen, or neither.

        Args:
            peer_id: Whose notes they are.
            changes: What to store.
            seen_ids: The direct notes that need no other look until there are new ones.
            erasures: SQLiteStore.erasures from before the notes were read. If something
                was forgotten since, nothing is stored.

        Returns:
            Whether it was stored.
        """
        db = self._db.connection
        used = {i for new in changes.new for i in new.supports} | {d for _, d, _ in changes.links}
        async with self._db.transaction():
            cursor = await db.execute(
                """SELECT id, created_at FROM behavioral_notes
                   WHERE status = 'active' AND id IN (SELECT value FROM json_each(?))""",
                (json.dumps(list(used)),),
            )
            said_at = {row["id"]: row["created_at"] for row in await cursor.fetchall()}
            if self._db.erasures != erasures or said_at.keys() != used:
                logger.info("Behavioral notes changed while they were distilled")
                return False
            links = list(changes.links)
            for item in changes.new:
                inference_id = generate_id()
                await db.execute(
                    """INSERT INTO behavioral_notes
                       (id, peer_id, kind, scope, trigger, lesson, embedding, created_at)
                       VALUES (?, ?, 'inference', ?, ?, ?, ?, ?)""",
                    (
                        inference_id, peer_id, item.scope, item.trigger, item.lesson,
                        np.asarray(item.vector, dtype=np.float32).tobytes(),
                        max(said_at[i] for i in item.supports),
                    ),
                )
                links += [(inference_id, i, SUPPORTS) for i in item.supports]
            await db.executemany(
                """INSERT OR IGNORE INTO behavioral_evidence (inference_id, direct_id, relation)
                   VALUES (?, ?, ?)""", links,
            )
            await db.execute(
                """UPDATE behavioral_notes SET distilled_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE distilled_at IS NULL AND id IN (SELECT value FROM json_each(?))""",
                (json.dumps(list(seen_ids)),),
            )
        return True

    async def refresh_guidelines(self, peer_id: str, now: datetime | None = None) -> list[Guideline]:
        """Weigh every active inference, and choose the guidelines anew.

        Needs no model. An inference seen in one context only is marked with it.
        """
        now = now or datetime.now(UTC)
        db = self._db.connection
        async with self._db.transaction():
            active = [n for n in await self.inferences(peer_id) if n.status == ACTIVE]
            evidence = await self.evidence_of(n.id for n in active)
            cursor = await db.execute(
                "SELECT inference_id, entered_at FROM behavioral_guidelines WHERE peer_id = ?",
                (peer_id,),
            )
            entered = {row["inference_id"]: row["entered_at"] for row in await cursor.fetchall()}
            sides = {
                i: ([Reaction.of(n) for n in e.supports], [Reaction.of(n) for n in e.contradicts])
                for i, e in evidence.items()
            }
            confirmed = {n.id for n in active if is_confirmed(sides[n.id][1], n.confirmed_at)}
            chosen = choose([
                Candidate(n.id, *sides[n.id], n.id in entered, n.id in confirmed)
                for n in active if n.scope == SCOPE_UNIVERSAL or n.id in confirmed
            ], now)
            weights = {i: strength(*reactions) for i, reactions in sides.items()}
            for note in active:
                supports = evidence[note.id].supports
                contexts = {n.context for n in supports}
                await db.execute(
                    """UPDATE behavioral_notes SET strength = ?, context = ?, last_supported_at = ?
                       WHERE id = ?""",
                    (weights[note.id], contexts.pop() if len(contexts) == 1 else None,
                     supports[0].created_at if supports else None, note.id),
                )
            await db.execute("DELETE FROM behavioral_guidelines WHERE peer_id = ?", (peer_id,))
            texts = {n.id: n.lesson for n in active}
            for rank, item in enumerate(chosen, start=1):
                await db.execute(
                    """INSERT INTO behavioral_guidelines
                       (peer_id, rank, inference_id, text, strength, is_stale, entered_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (peer_id, rank, item.id, texts[item.id], item.strength, item.is_stale,
                     entered.get(item.id) or to_timestamp(now)),
                )
            return await self.guidelines(peer_id)

    async def guidelines(self, peer_id: str) -> list[Guideline]:
        """Return the current guidelines, the strongest first, with what each rests on."""
        cursor = await self._db.connection.execute(
            """SELECT g.inference_id, g.text, n.trigger, g.strength, g.is_stale, n.confirmed_at
               FROM behavioral_guidelines AS g JOIN behavioral_notes AS n ON n.id = g.inference_id
               WHERE g.peer_id = ? ORDER BY g.rank""", (peer_id,),
        )
        rows = [dict(row) for row in await cursor.fetchall()]
        evidence = await self.evidence_of(row["inference_id"] for row in rows)
        found = []
        # Forgetting can leave a gap in the stored ranks until the next cycle.
        for rank, row in enumerate(rows, start=1):
            behind = evidence[row["inference_id"]]
            against = [Reaction.of(n) for n in behind.contradicts]
            found.append(Guideline(
                rank=rank, is_confirmed=is_confirmed(against, row.pop("confirmed_at")), **row,
                supports=behind.supports, contradicts=behind.contradicts,
                contexts=sorted({n.context for n in behind.supports if n.context}),
                sessions=len({n.session_id for n in behind.supports}),
                last_supported_at=behind.supports[0].created_at if behind.supports else None,
            ))
        return found

    async def dismiss(self, peer_id: str, behavior_id: str) -> BehavioralNote:
        """Mark a behavioral note as not true of the user, and choose the guidelines anew.

        Raises:
            ValueError: If the peer has no such note.
        """
        return await self._judge(peer_id, behavior_id, DISMISSED)

    async def confirm(self, peer_id: str, behavior_id: str) -> BehavioralNote:
        """Mark an inference as what the user always wants, and choose the guidelines anew.

        It is a guideline from then on, however weak its evidence is and whatever situation
        it was learned in, until the user dismisses it or states a rule against it.

        Raises:
            ValueError: If the peer has no such inference.
        """
        return await self._judge(peer_id, behavior_id, ACTIVE)

    async def _judge(self, peer_id: str, behavior_id: str, status: str) -> BehavioralNote:
        """Store what the user says of a note. Only an inference can be confirmed."""
        async with self._db.transaction():
            cursor = await self._db.connection.execute(
                """UPDATE behavioral_notes
                   SET status = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                       confirmed_at = CASE ? WHEN 'active'
                                      THEN strftime('%Y-%m-%dT%H:%M:%fZ', 'now') END
                   WHERE id = ? AND peer_id = ? AND (kind = 'inference' OR ? = 'dismissed')
                   RETURNING *""", (status, status, behavior_id, peer_id, status),
            )
            row = await cursor.fetchone()
            await cursor.close()
            if row is None:
                raise ValueError(
                    "There is no such observation of how the user likes to work. Take the ID "
                    "from the square brackets in front of a line of get_context()"
                )
            await self.refresh_guidelines(peer_id)
        logger.info("Behavioral note %s is now %s, as the user said", behavior_id, status)
        return BehavioralNote.from_row(dict(row))

    # ── Search ──────────────────────────────────────────────────────

    async def search(
        self, query_embedding: Sequence[float], peer_id: str, limit: int | None = None,
    ) -> list[BehavioralResult]:
        """Return what is known of the user's reactions in situations like this one.

        Guidelines are left out, since an agent has them anyway, and so is a reaction that
        only supports what the user dismissed. "Stop warning me about risks" is stored as
        what happened, and never found: an agent would follow it.

        Args:
            query_embedding: The vector of the question.
            peer_id: Whose notes to search.
            limit: The most results. Without one there are few, chosen to stand beside a
                message: caps per kind, nothing said twice, and nothing that is as near to
                everything else.
        """
        cursor = await self._db.connection.execute(
            """SELECT * FROM behavioral_notes AS n
               WHERE peer_id = ? AND status = 'active' AND embedding IS NOT NULL
                 AND (kind = 'direct' OR strength > 0)
                 AND id NOT IN (SELECT inference_id FROM behavioral_guidelines)
                 AND (NOT EXISTS (SELECT 1 FROM behavioral_evidence
                                  WHERE direct_id = n.id AND relation = 'supports')
                      OR EXISTS (SELECT 1 FROM behavioral_evidence AS e
                                 JOIN behavioral_notes AS i ON i.id = e.inference_id
                                 WHERE e.direct_id = n.id AND e.relation = 'supports'
                                   AND i.status = 'active'))""",
            (peer_id,),
        )
        rows = [dict(row) for row in await cursor.fetchall()]
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
        likeness = matrix @ np.asarray(query_embedding, dtype=np.float32)
        leads = _leads(rows, matrix, likeness) if limit is None else [True] * len(rows)
        now = datetime.now(UTC)
        results = []
        for row, similarity, is_ahead in zip(rows, likeness.tolist(), leads):
            if (
                similarity >= BEHAVIOR_SIMILARITY_FLOOR and is_ahead
                and not hides_problems(row["lesson"])
            ):
                note = BehavioralNote.from_row(row)
                sure = note.strength if note.kind == KIND_INFERENCE else weight(Reaction.of(note), now)
                results.append(BehavioralResult(
                    note=note, similarity=similarity, score=similarity * (0.7 + 0.3 * sure),
                ))
        results.sort(key=lambda r: (-r.score, r.note.id))
        return await self._few(peer_id, results) if limit is None else results[:limit]

    async def _few(self, peer_id: str, ranked: list[BehavioralResult]) -> list[BehavioralResult]:
        """Return the best results within the caps, each reaction told once.

        One behind a guideline is told already, in the system block.
        """
        chosen = [r for r in ranked if r.note.kind == KIND_INFERENCE][:BEHAVIOR_MAX_INFERENCES]
        cursor = await self._db.connection.execute(
            "SELECT inference_id FROM behavioral_guidelines WHERE peer_id = ?", (peer_id,)
        )
        guidelines = [row["inference_id"] for row in await cursor.fetchall()]
        cursor = await self._db.connection.execute(
            """SELECT DISTINCT inference_id FROM behavioral_evidence
               WHERE relation = 'supports' AND direct_id IN (SELECT value FROM json_each(?))""",
            (json.dumps([r.note.id for r in ranked]),),
        )
        behind = await self.evidence_of(row["inference_id"] for row in await cursor.fetchall())
        shown = {*guidelines, *(r.note.id for r in chosen)}
        told = {n.id for i, e in behind.items() if i in shown for n in e.supports}
        reactions: set[str] = set()
        directs = successes = 0
        for result in ranked:
            note = result.note
            is_success = note.valence == "success"
            if (
                note.kind != KIND_DIRECT or note.id in told or note.source_message_id in reactions
                or directs == BEHAVIOR_MAX_DIRECT
                or (is_success and successes == BEHAVIOR_MAX_SUCCESSES)
            ):
                continue
            directs += 1
            successes += is_success
            # Two that led to one inference say the same.
            told |= {
                n.id for e in behind.values() if note.id in {s.id for s in e.supports}
                for n in e.supports
            }
            if note.source_message_id is not None:
                reactions.add(note.source_message_id)
            chosen.append(result)
        return sorted(chosen, key=lambda r: (-r.score, r.note.id))[:BEHAVIOR_MAX_RESULTS]


def _leads(rows: Sequence[dict], matrix: np.ndarray, likeness: np.ndarray) -> list[bool]:
    """Return which notes are nearer to the question than to the other notes.

    Some are near to everything, and would stand beside every message. Among a few notes the
    average says nothing, so all of them pass.
    """
    count = len(rows)
    if count < BEHAVIOR_CROWD:
        return [True] * count
    to_itself = np.einsum("ij,ij->i", matrix, matrix)
    to_others = (matrix @ matrix.sum(axis=0) - to_itself) / (count - 1)
    needed = np.array([
        BEHAVIOR_MIN_LEAD_INFERENCE if row["kind"] == KIND_INFERENCE else BEHAVIOR_MIN_LEAD
        for row in rows
    ])
    return (likeness - to_others >= needed).tolist()


def vector_text(trigger: str | None, lesson: str) -> str:
    """Return what a behavioral note is found by: the situation, and what to do in it."""
    return f"{trigger}. {lesson}" if trigger else lesson
