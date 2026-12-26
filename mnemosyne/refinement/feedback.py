"""User feedback ingestion — explicit signals, implicit signals, and corrections."""

import logging

from mnemosyne.config import (
    FEEDBACK_CORRECTION_CONFIDENCE,
    FEEDBACK_HISTORY_LIMIT,
    FEEDBACK_REPLACEMENT_CONFIDENCE,
    FEEDBACK_REPLACEMENT_PROVENANCE,
    FEEDBACK_SIGNAL_NEGATIVE,
    FEEDBACK_SIGNAL_POSITIVE,
    FEEDBACK_TYPE_CORRECTION,
    FEEDBACK_TYPE_IMPLICIT_NEGATIVE,
    FEEDBACK_TYPE_IMPLICIT_POSITIVE,
    FEEDBACK_TYPE_THUMBS_DOWN,
    FEEDBACK_TYPE_THUMBS_UP,
    QVALUE_IMPLICIT_NEGATIVE,
    QVALUE_IMPLICIT_POSITIVE,
    QVALUE_NEGATIVE_REWARD,
    QVALUE_POSITIVE_REWARD,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import FeedbackEvent, NewNote, Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.retrieval.scorer import compute_importance

logger = logging.getLogger(__name__)

# signal_type -> (feedback_type, reward)
_IMPLICIT_SIGNALS: dict[str, tuple[str, float]] = {
    FEEDBACK_SIGNAL_POSITIVE: (FEEDBACK_TYPE_IMPLICIT_POSITIVE, QVALUE_IMPLICIT_POSITIVE),
    FEEDBACK_SIGNAL_NEGATIVE: (FEEDBACK_TYPE_IMPLICIT_NEGATIVE, QVALUE_IMPLICIT_NEGATIVE),
}


class FeedbackProcessor:
    """Routes user feedback into Q-value updates and memory corrections."""

    def __init__(
        self,
        db: SQLiteStore,
        qvalue_tracker: QValueTracker,
        note_writer: NoteWriter,
    ) -> None:
        """Initialize with store, Q-value tracker, and the writer for corrections."""
        self._db = db
        self._qvalue = qvalue_tracker
        self._writer = note_writer

    # ── Explicit and implicit signals ───────────────────────────────

    async def _record(
        self,
        peer_id: str,
        session_id: str | None,
        note_ids: list[str],
        feedback_type: str,
        reward: float,
        query: str | None = None,
    ) -> FeedbackEvent:
        """Persist a feedback event and apply its reward.

        With a `query` the rating is kept with that question and applies only to
        questions like it. Without one it changes the notes' Q-values, which
        count for every question.
        """
        event = await self._db.create_feedback_event(
            peer_id=peer_id,
            note_ids=note_ids,
            feedback_type=feedback_type,
            session_id=session_id,
            query=query,
        )
        if query is None:
            await self._qvalue.batch_update(note_ids, reward)
        logger.info(
            "Recorded %s for %d notes (peer %s)", feedback_type, len(note_ids), peer_id
        )
        return event

    async def record_thumbs_up(
        self,
        peer_id: str,
        session_id: str | None,
        note_ids: list[str],
        query: str | None = None,
    ) -> FeedbackEvent:
        """Record explicit positive feedback over the surfaced notes."""
        return await self._record(
            peer_id, session_id, note_ids,
            FEEDBACK_TYPE_THUMBS_UP, QVALUE_POSITIVE_REWARD, query,
        )

    async def record_thumbs_down(
        self,
        peer_id: str,
        session_id: str | None,
        note_ids: list[str],
        query: str | None = None,
    ) -> FeedbackEvent:
        """Record explicit negative feedback over the surfaced notes."""
        return await self._record(
            peer_id, session_id, note_ids,
            FEEDBACK_TYPE_THUMBS_DOWN, QVALUE_NEGATIVE_REWARD, query,
        )

    async def record_implicit(
        self,
        peer_id: str,
        session_id: str | None,
        note_ids: list[str],
        signal_type: str,
    ) -> FeedbackEvent:
        """Record an implicit signal — "positive" (engagement) or "negative" (topic change).

        Raises:
            ValueError: If signal_type is not "positive" or "negative".
        """
        mapping = _IMPLICIT_SIGNALS.get(signal_type)
        if mapping is None:
            raise ValueError(
                f"Unknown implicit signal_type {signal_type!r}; "
                f"expected one of {sorted(_IMPLICIT_SIGNALS)}"
            )
        feedback_type, reward = mapping
        return await self._record(peer_id, session_id, note_ids, feedback_type, reward)

    # ── Memory correction ───────────────────────────────────────────

    async def record_correction(
        self,
        peer_id: str,
        session_id: str | None,
        note_id: str,
        correction_text: str,
    ) -> Note:
        """Replace a contradicted memory with a user-confirmed one.

        Invalidates the old note with its merged copies and the inferences drawn
        from it (never deletes them), creates a replacement
        carrying the user's wording at full confidence and at least the old
        note's importance, indexes the replacement for vector search and ColBERT
        reranking, and penalizes the old note's Q-value.

        Returns the replacement note.

        Raises:
            ValueError: If note_id does not exist.
        """
        # 1. The whole correction or none of it, so that the old and the new fact
        #    are never both live. The replacement is searchable through FTS5 now.
        async with self._db.transaction():
            old_note = await self._db.get_note(note_id)
            if old_note is None:
                raise ValueError(f"Cannot correct unknown note {note_id!r}")

            # The user's statement always wins. It is their own words, also when it
            # corrects something the Dreamer wrote.
            replacement, = await self._writer.store(peer_id, [NewNote(
                content=correction_text,
                provenance=FEEDBACK_REPLACEMENT_PROVENANCE,
                durability=old_note.durability,
                emotional_weight=old_note.emotional_weight,
                importance=max(
                    old_note.importance, compute_importance(old_note.emotional_weight)
                ),
                confidence=FEEDBACK_REPLACEMENT_CONFIDENCE,
                correction_of=note_id,
            )], session_id=session_id)
            await self._db.update_note(
                note_id, confidence=FEEDBACK_CORRECTION_CONFIDENCE
            )
            await self._db.invalidate_note(note_id, invalidated_by=replacement.id)
            await self._qvalue.update(note_id, QVALUE_NEGATIVE_REWARD)
            await self._db.create_feedback_event(
                peer_id=peer_id,
                note_ids=[note_id],
                feedback_type=FEEDBACK_TYPE_CORRECTION,
                session_id=session_id,
                correction_text=correction_text,
            )

        # 2. Vectors, tokens, links and entities. Slow, so outside the transaction.
        await self._writer.index([replacement])
        replacement = await self._db.get_note(replacement.id) or replacement

        logger.info("Corrected note %s -> replacement %s", note_id, replacement.id)
        return replacement

    # ── History ─────────────────────────────────────────────────────

    async def get_feedback_history(
        self, peer_id: str, limit: int = FEEDBACK_HISTORY_LIMIT
    ) -> list[FeedbackEvent]:
        """Return the peer's most recent feedback events, newest first."""
        return await self._db.get_feedback_events(peer_id, limit=limit)
