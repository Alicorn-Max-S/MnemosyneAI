"""Memory correction detection — heuristic contradiction spotting, no LLM call.

A correction is recognized when the user's message both (a) contains an explicit
correction signal and (b) is semantically close enough to a note that was just
surfaced to be talking about it.
"""

import asyncio
import logging
import re
from dataclasses import dataclass

import numpy as np

from mnemosyne.config import (
    CORRECTION_SIGNAL_WORDS,
    CORRECTION_SIMILARITY_THRESHOLD,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Note
from mnemosyne.refinement.feedback import FeedbackProcessor
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

# Multi-word signals match as substrings; single words need word boundaries so
# that "no" does not fire on "nothing" or "know".
_PHRASE_SIGNALS = tuple(s for s in CORRECTION_SIGNAL_WORDS if " " in s)
_WORD_SIGNAL_PATTERN = re.compile(
    r"\b(?:%s)\b" % "|".join(
        re.escape(s) for s in CORRECTION_SIGNAL_WORDS if " " not in s
    )
)


@dataclass
class CorrectionCandidate:
    """A detected correction: which note the user contradicted, and with what."""

    note_id: str
    correction_text: str
    confidence: float


def has_correction_signal(message: str) -> bool:
    """Return True if the message contains an explicit correction signal."""
    lowered = message.lower()
    if any(phrase in lowered for phrase in _PHRASE_SIGNALS):
        return True
    return _WORD_SIGNAL_PATTERN.search(lowered) is not None


class CorrectionHandler:
    """Detects and applies conversational corrections to existing memories."""

    def __init__(
        self,
        db: SQLiteStore,
        embedder: Embedder,
        zvec: ZvecStore,
        feedback_processor: FeedbackProcessor,
    ) -> None:
        """Initialize with store, embedder, vector store, and feedback processor."""
        self._db = db
        self._embedder = embedder
        self._zvec = zvec
        self._feedback = feedback_processor

    async def detect_correction(
        self,
        user_message: str,
        surfaced_note_ids: list[str],
        peer_id: str,
    ) -> CorrectionCandidate | None:
        """Detect whether a user message corrects one of the surfaced notes.

        Requires both a correction signal word and cosine similarity above
        CORRECTION_SIMILARITY_THRESHOLD to a surfaced note. Returns the
        best-matching candidate, or None. Pure heuristic — no LLM call.
        """
        if not user_message or not user_message.strip() or not surfaced_note_ids:
            return None

        # Cheap gate first — skip embedding entirely when there is no signal.
        if not has_correction_signal(user_message):
            logger.debug("No correction signal in message, skipping detection")
            return None

        notes_map = await self._db.get_notes_by_ids(surfaced_note_ids)
        candidates: list[Note] = [
            note
            for note in notes_map.values()
            if note.peer_id == peer_id and not note.is_invalidated
        ]
        if not candidates:
            return None

        message_vec, note_vecs = await asyncio.gather(
            asyncio.to_thread(self._embedder.embed_query, user_message),
            asyncio.to_thread(
                self._embedder.embed_documents, [n.search_text for n in candidates]
            ),
        )

        query = _unit(message_vec)
        best_note_id: str | None = None
        best_similarity = 0.0
        for note, vec in zip(candidates, note_vecs):
            similarity = float(np.dot(query, _unit(vec)))
            if similarity > best_similarity:
                best_similarity = similarity
                best_note_id = note.id

        if best_note_id is None or best_similarity <= CORRECTION_SIMILARITY_THRESHOLD:
            logger.debug(
                "Best surfaced-note similarity %.3f below threshold %.2f",
                best_similarity, CORRECTION_SIMILARITY_THRESHOLD,
            )
            return None

        logger.info(
            "Detected correction of note %s (similarity %.3f)",
            best_note_id, best_similarity,
        )
        return CorrectionCandidate(
            note_id=best_note_id,
            correction_text=user_message,
            confidence=best_similarity,
        )

    async def apply_correction(
        self,
        candidate: CorrectionCandidate,
        peer_id: str,
        session_id: str | None = None,
    ) -> Note:
        """Apply a detected correction, returning the replacement note."""
        return await self._feedback.record_correction(
            peer_id=peer_id,
            session_id=session_id,
            note_id=candidate.note_id,
            correction_text=candidate.correction_text,
        )


def _unit(vector: list[float]) -> np.ndarray:
    """Return the L2-normalized form of a vector (zero vectors pass through)."""
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    return array / norm if norm > 0 else array
