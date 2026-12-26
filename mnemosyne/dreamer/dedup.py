"""Batch deduplication of buffered notes that repeat each other word for word."""

import logging
from collections import defaultdict
from dataclasses import dataclass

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
    are closer to each other than many pairs that do say the same thing.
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

            clusters: dict[str, list[Note]] = defaultdict(list)
            for note in buffered + await self._db.get_canonical_notes(peer_id):
                # Without a single word left to compare, a note is only itself.
                clusters[wording(note.search_text) or note.id].append(note)

            result = DedupResult(len(buffered), clusters_found=0, notes_merged=0)
            for notes in clusters.values():
                if any(n.is_buffered for n in notes):
                    await self._settle(notes, result)
        return result

    async def _settle(self, notes: list[Note], result: DedupResult) -> None:
        """Merge notes that say the same words, and set their importance."""
        # The user's own correction stands for the others, otherwise the earliest.
        canonical = min(notes, key=lambda n: (n.correction_of is None, n.created_at, n.id))
        merged_ids = [n.id for n in notes if n.id != canonical.id]
        if merged_ids:
            await self._db.merge_notes(canonical.id, merged_ids)
            result.clusters_found += 1
            result.notes_merged += len(merged_ids)
            logger.info(
                "Dedup cluster: canonical=%s, merged=%d notes", canonical.id, len(merged_ids)
            )

        # Merged duplicates stay retrievable, so they need a score as well.
        occasions = await self._db.count_occasions([canonical.id])
        for note in notes:
            await self._db.update_note(
                note.id,
                importance=compute_importance(note.emotional_weight, occasions),
                is_buffered=False,
            )
