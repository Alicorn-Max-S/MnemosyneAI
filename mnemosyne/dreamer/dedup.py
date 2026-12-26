"""Batch deduplication of buffered notes that repeat each other word for word."""

import logging
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass

from mnemosyne.config import DURABILITY_EPHEMERAL
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Note
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.text import wording

logger = logging.getLogger(__name__)


@dataclass
class DedupResult:
    """Result of a batch dedup run."""

    notes_processed: int
    clusters_found: int
    notes_merged: int


class DedupProcessor:
    """Merges a peer's word-for-word repeats and scores every buffered note.

    Similar wording is not enough: "my sister is a vet" and "my brother is a vet"
    are closer to each other than many pairs that do say the same thing. Nor are
    the same words, if they answer something else or are about another day.
    """

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with a database reference."""
        self._db = db

    async def run(self, peer_id: str) -> DedupResult:
        """Run dedup on all buffered notes for a peer.

        Buffered notes are compared with each other and with the notes kept by
        earlier runs, so a fact repeated weeks later still counts as repeated.
        Every buffered note leaves the buffer with an importance score, whether
        or not it had a duplicate.

        Returns a DedupResult summarizing what happened.
        """
        async with self._db.transaction():
            buffered = await self._db.get_buffered_notes(peer_id)
            if not buffered:
                return DedupResult(notes_processed=0, clusters_found=0, notes_merged=0)

            notes = buffered + await self._db.get_canonical_notes(peer_id)
            # Said again after it was replaced, a thing is true again.
            replaced = await self._db.get_replacements([n.id for n in notes])
            clusters: dict[Hashable, list[Note]] = defaultdict(list)
            for note in notes:
                clusters[note.id if note.id in replaced else _meaning(note)].append(note)

            result = DedupResult(len(buffered), clusters_found=0, notes_merged=0)
            for cluster in clusters.values():
                if any(n.is_buffered for n in cluster):
                    await merge(self._db, cluster)
                    if len(cluster) > 1:
                        result.clusters_found += 1
                        result.notes_merged += len(cluster) - 1
        return result


def _meaning(note: Note) -> Hashable:
    """Return what must be equal for two notes to be a repeat, word for word."""
    words = wording(note.content)
    # Without a single word left to compare, a note is only itself. So is one with an open
    # word: "it" can be something else each time.
    if not words or note.open_words:
        return note.id
    return (
        words, wording(note.clear_text or ""), wording(note.context_quote or ""),
        wording(note.outcome_quote or ""),
        note.event_start, note.event_end,
    )


async def merge(db: SQLiteStore, notes: list[Note]) -> None:
    """Merge notes that say the same thing, and set their importance."""
    # The user's own correction stands for the others, otherwise the earliest.
    canonical = min(notes, key=lambda n: (n.correction_of is None, n.created_at, n.id))
    merged_ids = [n.id for n in notes if n.id != canonical.id]
    async with db.transaction():
        if merged_ids:
            await db.merge_notes(canonical.id, merged_ids)
            logger.info("Merged %d notes into %s", len(merged_ids), canonical.id)
        # The Dreamer may never have seen a short-lived one from long ago. Said again, by
        # a note that waits, it is news.
        if canonical.durability == DURABILITY_EPHEMERAL and any(n.dreamed_at is None for n in notes):
            await db.update_note(canonical.id, dreamed_at=None)
        # Merged duplicates stay retrievable, so they need a score as well.
        occasions = await db.count_occasions([canonical.id])
        for note in notes:
            await db.update_note(
                note.id,
                importance=compute_importance(note.emotional_weight, occasions),
                is_buffered=False,
            )
