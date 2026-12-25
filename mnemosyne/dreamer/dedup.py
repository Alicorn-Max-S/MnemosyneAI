"""Batch deduplication of buffered notes using cosine similarity and union-find."""

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from mnemosyne.config import DEDUP_COSINE_THRESHOLD, DEDUP_MIN_CLUSTER_SIZE
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.text import wording
from mnemosyne.utils.unionfind import UnionFind as _UnionFind
from mnemosyne.vectors.embedder import Embedder

logger = logging.getLogger(__name__)


@dataclass
class DedupResult:
    """Result of a batch dedup run."""

    notes_processed: int
    clusters_found: int
    notes_merged: int


class DedupProcessor:
    """Deduplicates buffered notes for a peer using embedding cosine similarity."""

    def __init__(self, db: SQLiteStore, embedder: Embedder) -> None:
        """Initialize with database and embedder references."""
        self._db = db
        self._embedder = embedder

    async def run(self, peer_id: str) -> DedupResult:
        """Run dedup on all buffered notes for a peer.

        Buffered notes are compared with each other and with the notes kept by
        earlier runs, so a fact repeated weeks later still counts as repeated.
        Every buffered note leaves the buffer with an importance score, whether
        or not it had a duplicate.

        Returns a DedupResult summarizing what happened.
        """
        buffered = await self._db.get_buffered_notes(peer_id)
        if not buffered:
            return DedupResult(notes_processed=0, clusters_found=0, notes_merged=0)

        notes = buffered + await self._db.get_canonical_notes(peer_id)
        texts = [n.content for n in notes]
        embeddings = await asyncio.to_thread(self._embedder.embed_documents, texts)
        emb = np.array(embeddings)

        # Cosine similarity of new notes to all notes (embeddings are already
        # L2-normalized). Pairs of earlier notes were settled by earlier runs.
        sim_matrix = np.dot(emb[:len(buffered)], emb.T)

        # Union-find clustering
        ids = [n.id for n in notes]
        uf = _UnionFind(ids)
        for i, j in np.argwhere(sim_matrix >= DEDUP_COSINE_THRESHOLD):
            if i != j:
                uf.union(ids[i], ids[j])

        # Group by root
        clusters: dict[str, list[int]] = defaultdict(list)
        for idx, nid in enumerate(ids):
            clusters[uf.find(nid)].append(idx)

        clusters_found = 0
        total_merged = 0
        for indices in clusters.values():
            cluster_notes = [notes[i] for i in indices]
            if not any(n.is_buffered for n in cluster_notes):
                continue  # an earlier note that nothing new resembles

            # What looks like a repeat may be an update ("in Cuba" after "in
            # Miami"), and only the canonical note reaches the Dreamer. So the
            # latest statement wins, the user's own correction first; if it only
            # repeats a note word for word, the one already kept stays.
            latest = max(
                cluster_notes,
                key=lambda n: (n.correction_of is not None, n.created_at, n.id),
            )
            canonical = min(
                (n for n in cluster_notes if wording(n.content) == wording(latest.content)),
                key=lambda n: (n.is_buffered, n.created_at, n.id),
            )
            cluster_ids = [n.id for n in cluster_notes]

            if len(cluster_notes) >= DEDUP_MIN_CLUSTER_SIZE:
                merged_ids = [nid for nid in cluster_ids if nid != canonical.id]
                await self._db.merge_notes(canonical.id, merged_ids)
                clusters_found += 1
                total_merged += len(merged_ids)
                logger.info(
                    "Dedup cluster: canonical=%s, merged=%d notes",
                    canonical.id,
                    len(merged_ids),
                )

            # Merged duplicates stay retrievable, so they need a score as well.
            unique_sessions = await self._db.count_cluster_sessions(canonical.id)
            for note in cluster_notes:
                await self._db.update_note(
                    note.id,
                    importance=compute_importance(note.emotional_weight, unique_sessions),
                    is_buffered=False,
                )

        return DedupResult(
            notes_processed=len(buffered),
            clusters_found=clusters_found,
            notes_merged=total_merged,
        )
