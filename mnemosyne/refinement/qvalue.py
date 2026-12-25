"""MemRL Q-value tracking — learned per-memory utility from user feedback.

Q-values are updated with a temporal-difference rule and folded into the
retrieval composite score as an *additive* term, so a single bad Q-value can
never zero out an otherwise relevant memory.
"""

import asyncio
import logging
from collections.abc import Callable
from statistics import fmean, pstdev

import numpy as np

from mnemosyne.config import (
    FEEDBACK_TYPE_IMPLICIT_NEGATIVE,
    FEEDBACK_TYPE_IMPLICIT_POSITIVE,
    FEEDBACK_TYPE_THUMBS_DOWN,
    FEEDBACK_TYPE_THUMBS_UP,
    QVALUE_BOOST_CLAMP,
    QVALUE_DEFAULT,
    QVALUE_IMPLICIT_NEGATIVE,
    QVALUE_IMPLICIT_POSITIVE,
    QVALUE_LEARNING_RATE,
    QVALUE_NEGATIVE_REWARD,
    QVALUE_POSITIVE_REWARD,
    QVALUE_QUERY_EVENT_LIMIT,
    QVALUE_QUERY_SIMILARITY,
    QVALUE_QUERY_WEIGHT,
    QVALUE_STD_EPSILON,
    QVALUE_WEIGHT_IN_COMPOSITE,
    QVALUE_ZSCORE_MIN_SAMPLES,
    QVALUE_ZSCORE_WINDOW,
)
from mnemosyne.db.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

# (mean, std) over the recent Q-value window, or None when there are too few
# samples to normalize meaningfully.
_Stats = tuple[float, float] | None

_REWARDS = {
    FEEDBACK_TYPE_THUMBS_UP: QVALUE_POSITIVE_REWARD,
    FEEDBACK_TYPE_THUMBS_DOWN: QVALUE_NEGATIVE_REWARD,
    FEEDBACK_TYPE_IMPLICIT_POSITIVE: QVALUE_IMPLICIT_POSITIVE,
    FEEDBACK_TYPE_IMPLICIT_NEGATIVE: QVALUE_IMPLICIT_NEGATIVE,
}


def _clamp(boost: float) -> float:
    """Keep a boost within [-QVALUE_BOOST_CLAMP, QVALUE_BOOST_CLAMP]."""
    return max(-QVALUE_BOOST_CLAMP, min(QVALUE_BOOST_CLAMP, boost))


class QValueTracker:
    """Tracks and updates a learned utility score (Q-value) per memory note."""

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with a SQLiteStore reference."""
        self._db = db
        # Embeddings of rated questions, so each is computed once per process.
        self._query_vectors: dict[str, np.ndarray] = {}

    # ── Updates ─────────────────────────────────────────────────────

    @staticmethod
    def _td_update(old_q: float, reward: float) -> float:
        """Apply the temporal-difference rule: Q_new = (1-a)*Q_old + a*reward."""
        alpha = QVALUE_LEARNING_RATE
        return (1.0 - alpha) * old_q + alpha * reward

    async def update(self, note_id: str, reward: float) -> float:
        """Apply a temporal-difference update to one note's Q-value.

        Returns the new Q-value, or QVALUE_DEFAULT if the note does not exist.
        """
        note = await self._db.get_note(note_id)
        if note is None:
            logger.warning("Q-value update skipped: note %s not found", note_id)
            return QVALUE_DEFAULT

        new_q = self._td_update(note.q_value, reward)
        await self._db.update_qvalue(note_id, new_q)
        logger.debug("Q-value for %s: %.4f -> %.4f", note_id, note.q_value, new_q)
        return new_q

    async def batch_update(
        self, note_ids: list[str], reward: float
    ) -> dict[str, float]:
        """Apply the same reward to many notes in a single transaction.

        Returns {note_id: new_q_value}. Unknown IDs are silently skipped.
        """
        if not note_ids:
            return {}

        notes = await self._db.get_notes_by_ids(note_ids)
        updates = {
            note_id: self._td_update(note.q_value, reward)
            for note_id, note in notes.items()
        }
        if not updates:
            logger.warning("Q-value batch update matched no notes")
            return {}

        await self._db.batch_update_qvalues(updates)
        logger.info("Updated %d Q-values with reward %.2f", len(updates), reward)
        return updates

    # ── Normalization ───────────────────────────────────────────────

    async def _load_window(self, peer_id: str) -> tuple[dict[str, float], _Stats]:
        """Load the recent Q-value window and its (mean, std), if normalizable."""
        q_values = await self._db.get_qvalues(peer_id, limit=QVALUE_ZSCORE_WINDOW)
        if len(q_values) < QVALUE_ZSCORE_MIN_SAMPLES:
            logger.debug(
                "Skipping Q-value normalization for %s: %d samples < %d",
                peer_id, len(q_values), QVALUE_ZSCORE_MIN_SAMPLES,
            )
            return q_values, None

        values = list(q_values.values())
        return q_values, (fmean(values), pstdev(values))

    async def normalize_qvalues(self, peer_id: str) -> dict[str, float]:
        """Z-score normalize Q-values across the peer's recent notes.

        Uses the last QVALUE_ZSCORE_WINDOW notes by created_at. With fewer
        than QVALUE_ZSCORE_MIN_SAMPLES notes, raw Q-values are returned
        unchanged — normalizing a tiny sample amplifies noise.
        """
        q_values, stats = await self._load_window(peer_id)
        if stats is None:
            return dict(q_values)

        mean, std = stats
        divisor = max(std, QVALUE_STD_EPSILON)
        return {nid: (q - mean) / divisor for nid, q in q_values.items()}

    # ── Composite score contribution ────────────────────────────────

    @staticmethod
    def _boost(q_value: float, stats: _Stats) -> float:
        """Scale and clamp a Q-value into a composite-score contribution."""
        if stats is None:
            normalized = q_value
        else:
            mean, std = stats
            normalized = (q_value - mean) / max(std, QVALUE_STD_EPSILON)

        return _clamp(normalized * QVALUE_WEIGHT_IN_COMPOSITE)

    async def get_qvalue_boost(self, note_id: str, peer_id: str) -> float:
        """Return the additive composite-score contribution for one note.

        The Q-value is z-score normalized against the peer's recent window,
        scaled by QVALUE_WEIGHT_IN_COMPOSITE, and clamped to
        [-QVALUE_BOOST_CLAMP, QVALUE_BOOST_CLAMP].
        """
        q_values, stats = await self._load_window(peer_id)

        q_value = q_values.get(note_id)
        if q_value is None:
            # Note is older than the window — fetch its raw Q-value directly.
            note = await self._db.get_note(note_id)
            if note is None:
                logger.debug("Q-value boost 0.0: note %s not found", note_id)
                return 0.0
            q_value = note.q_value

        return self._boost(q_value, stats)

    async def get_qvalue_boosts(
        self, peer_id: str, q_values: dict[str, float]
    ) -> dict[str, float]:
        """Batch version of get_qvalue_boost for already-hydrated notes.

        Takes {note_id: raw_q_value} and returns {note_id: boost}. Computes
        the normalization window once, so scoring N retrieval candidates
        costs a single query rather than N.
        """
        if not q_values:
            return {}
        _, stats = await self._load_window(peer_id)
        return {nid: self._boost(q, stats) for nid, q in q_values.items()}

    async def get_query_boosts(
        self,
        peer_id: str,
        boosts: dict[str, float],
        query_embedding: list[float],
        embed_query: Callable[[str], list[float]],
    ) -> dict[str, float]:
        """Add to `boosts` the ratings given on questions like this one.

        `boosts` maps note ID to its question-independent boost. Returns the same
        notes with ratings from similar questions added, within the clamp.
        """
        events = await self._db.get_rated_queries(peer_id, QVALUE_QUERY_EVENT_LIMIT)
        rated = [e for e in events if any(nid in boosts for nid in e.note_ids)]
        unseen = list({e.query for e in rated} - self._query_vectors.keys())
        if unseen:
            vectors = await asyncio.to_thread(lambda: [embed_query(q) for q in unseen])
            self._query_vectors.update(
                (q, np.asarray(v, dtype=np.float64)) for q, v in zip(unseen, vectors)
            )

        current = np.asarray(query_embedding, dtype=np.float64)
        rewards = dict.fromkeys(boosts, 0.0)
        for event in rated:
            # Embeddings are L2-normalized, so the dot product is the cosine.
            if float(current @ self._query_vectors[event.query]) < QVALUE_QUERY_SIMILARITY:
                continue
            for note_id in event.note_ids:
                if note_id in rewards:
                    rewards[note_id] += _REWARDS.get(event.feedback_type, 0.0)

        return {
            nid: _clamp(boost + rewards[nid] * QVALUE_QUERY_WEIGHT)
            for nid, boost in boosts.items()
        }
