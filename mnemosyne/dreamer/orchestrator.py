"""Coordinates a full Dreamer cycle: dedup → batch → process → graph."""

import asyncio
import logging
from dataclasses import dataclass, field

import numpy as np

from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.chat_client import ChatBatchClient
from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.dreamer.gemini_client import GeminiClient, GeminiError
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.dreamer.task_builder import (
    build_contradiction_requests,
    build_link_requests,
    build_pattern_requests,
    build_profile_request,
)
from mnemosyne.graph.magma import MAGMAGraph
from mnemosyne.models import Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

_CONTRADICTION_COSINE_THRESHOLD = 0.80


@dataclass
class CycleResult:
    """Summary of a single Dreamer cycle."""

    notes_deduped: int = 0
    links_created: int = 0
    patterns_found: int = 0
    contradictions_found: int = 0
    profile_updated: bool = False
    # Batch requests that returned nothing usable, out of those sent.
    requests_sent: int = 0
    requests_failed: int = 0


class DreamerOrchestrator:
    """Coordinates the full Dreamer background processing cycle."""

    def __init__(
        self,
        db: SQLiteStore,
        embedder: Embedder,
        zvec: ZvecStore,
        gemini_client: GeminiClient | ChatBatchClient,
        deriver: object,
        note_writer: NoteWriter | None = None,
    ) -> None:
        """Initialize with all required dependencies.

        Args:
            db: SQLite store for all CRUD operations.
            embedder: Embedding model for vectorization.
            zvec: Vector store for similarity search.
            gemini_client: Batch backend, the Gemini Batch API or a chat provider.
            deriver: Deriver API reference (reserved for future use).
            note_writer: Stores inferences. Built from the stores if not given.
        """
        self._db = db
        self._embedder = embedder
        self._zvec = zvec
        self._gemini = gemini_client
        self._deriver = deriver
        self._dedup = DedupProcessor(db)
        self._processor = DreamerProcessor(
            db, note_writer or NoteWriter(db, embedder, zvec)
        )
        self._graph = MAGMAGraph(db)

    async def run_cycle(self, peer_id: str) -> CycleResult:
        """Run one full Dreamer cycle for a peer.

        Steps: dedup → find contradictions → build batch → submit →
        poll → process results → MAGMA update.

        Returns a CycleResult with counts. If the batch fails, returns a partial
        result with dedup counts only, and the next cycle sends its notes again.
        """
        result = CycleResult()

        # Step 1: Get buffered notes before dedup (need IDs to re-fetch after)
        pre_dedup_notes = await self._db.get_buffered_notes(peer_id)
        pre_dedup_ids = [n.id for n in pre_dedup_notes]

        # Step 2: Run dedup
        dedup_result = await self._dedup.run(peer_id)
        result.notes_deduped = dedup_result.notes_merged
        logger.info(
            "Dedup complete for peer %s: %d processed, %d merged",
            peer_id,
            dedup_result.notes_processed,
            dedup_result.notes_merged,
        )

        # Step 3: Collect the notes to send. Dedup empties the buffer, so notes
        # whose earlier batch failed are found by their missing dreamed_at.
        pending = await self._db.get_canonical_notes(peer_id, undreamed_only=True)
        if not pending:
            logger.info("Nothing to dream about for peer %s, returning early", peer_id)
            return result

        # Steps 4-6: Batch (wrapped for graceful failure)
        try:
            await self._run_batch(peer_id, pending, result)
            await self._db.mark_notes_dreamed([n.id for n in pending])
        except GeminiError as exc:
            logger.warning(
                "Dreamer batch failed for peer %s, will retry its %d notes next cycle: %s",
                peer_id, len(pending), exc,
            )
        except Exception:
            logger.warning(
                "Unexpected error in batch processing for peer %s",
                peer_id,
                exc_info=True,
            )

        # Step 7: MAGMA entity graph update
        try:
            await self._graph.load(peer_id)
            newly_deduped = set(pre_dedup_ids)
            for note in pending:
                if note.id not in newly_deduped:
                    continue  # its entities were added in an earlier cycle
                entities = self._graph.extract_entities(note.search_text)
                if entities:
                    await self._graph.add_note_entities(note, entities)
            logger.info("MAGMA graph updated for peer %s", peer_id)
        except Exception:
            logger.warning(
                "MAGMA graph update failed for peer %s", peer_id, exc_info=True
            )

        return result

    async def _run_batch(
        self, peer_id: str, notes: list[Note], result: CycleResult
    ) -> None:
        """Build, submit, poll, and process a batch job.

        Raises:
            GeminiError: If the job fails or not one request returned a result.
        """
        # Find contradiction candidates (cosine > 0.80), also against notes that
        # earlier cycles already processed
        new_ids = {n.id for n in notes}
        earlier = [
            n for n in await self._db.get_canonical_notes(peer_id) if n.id not in new_ids
        ]
        candidate_pairs = await self._find_contradiction_candidates(notes, earlier)

        # Gather existing links for link generation
        existing_links = []
        for note in notes:
            existing_links.extend(await self._db.get_links(note.id))

        # Build all batch requests
        link_requests = build_link_requests(notes, existing_links)
        sessions = await self._db.list_sessions(peer_id)
        pattern_requests = build_pattern_requests(notes, sessions)
        contradiction_requests = build_contradiction_requests(candidate_pairs)
        permanent_notes = await self._db.get_permanent_notes(peer_id)
        peer = await self._db.get_peer(peer_id)
        current_profile = peer.static_profile if peer else None
        profile_request = build_profile_request(permanent_notes, current_profile)

        # Combine into single batch with index tracking
        all_requests = (
            link_requests
            + pattern_requests
            + contradiction_requests
            + [profile_request]
        )

        n_link = len(link_requests)
        n_pattern = len(pattern_requests)
        n_contradiction = len(contradiction_requests)

        # Submit and poll
        job_name = await self._gemini.submit_batch(
            all_requests, f"dreamer-{peer_id}"
        )
        job = await self._gemini.poll_until_done(job_name)
        all_results = await self._gemini.get_results(job)

        result.requests_sent = len(all_requests)
        result.requests_failed = len(all_requests) - sum(
            isinstance(r, dict) for r in all_results
        )
        if result.requests_failed == len(all_requests):
            raise GeminiError(f"None of the {len(all_requests)} requests returned a result")
        if result.requests_failed:
            logger.warning(
                "%d of %d Dreamer requests returned no usable result",
                result.requests_failed, len(all_requests),
            )

        def _usable(results: list[dict | None]) -> list[dict]:
            """Drop the slots of failed requests."""
            return [r for r in results if isinstance(r, dict)]

        # Route results to processors by index boundaries
        link_results = _usable(all_results[:n_link])
        pattern_results = _usable(all_results[n_link : n_link + n_pattern])
        contradiction_results = _usable(all_results[
            n_link + n_pattern : n_link + n_pattern + n_contradiction
        ])
        profile_idx = n_link + n_pattern + n_contradiction
        profile_result = all_results[profile_idx] if profile_idx < len(all_results) else None

        # Process each result type (best-effort per type)
        try:
            result.links_created = await self._processor.process_links(link_results)
        except Exception:
            logger.warning("Link processing failed", exc_info=True)

        try:
            result.patterns_found = await self._processor.process_patterns(
                pattern_results, peer_id
            )
        except Exception:
            logger.warning("Pattern processing failed", exc_info=True)

        try:
            result.contradictions_found = await self._processor.process_contradictions(
                contradiction_results
            )
        except Exception:
            logger.warning("Contradiction processing failed", exc_info=True)

        if isinstance(profile_result, dict):
            try:
                await self._processor.process_profile(profile_result, peer_id)
                result.profile_updated = True
            except Exception:
                logger.warning("Profile processing failed", exc_info=True)

    async def _find_contradiction_candidates(
        self, notes: list[Note], earlier: list[Note]
    ) -> list[tuple[Note, Note]]:
        """Find similar note pairs (cosine > 0.80) to check for contradictions.

        Pairs each new note with the other new notes and with `earlier` ones.
        """
        pool = notes + earlier
        if len(pool) < 2:
            return []

        contents = [n.search_text for n in pool]
        embeddings = await asyncio.to_thread(
            self._embedder.embed_documents, contents
        )
        emb_matrix = np.array(embeddings)

        # Cosine similarity (embeddings are L2-normalized)
        similarity = emb_matrix[:len(notes)] @ emb_matrix.T

        pairs = [
            (pool[i], pool[j])
            for i, j in np.argwhere(similarity > _CONTRADICTION_COSINE_THRESHOLD)
            if i < j
        ]

        logger.info("Found %d contradiction candidate pairs", len(pairs))
        return pairs
