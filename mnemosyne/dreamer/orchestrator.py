"""Coordinates a Dreamer cycle: dedup → relations → links and patterns → graph."""

import logging
from collections.abc import Collection
from dataclasses import dataclass, field

from mnemosyne.config import (
    DREAM_NOTES_PER_CYCLE,
    LINK_NOTES_PER_REQUEST,
    RELATION_PAIRS_PER_REQUEST,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.chat_client import ChatBatchClient, Refusal
from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.dreamer.gemini_client import GeminiClient, GeminiError
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.dreamer.relations import RelationFinder, read_relations
from mnemosyne.dreamer.task_builder import (
    build_link_requests,
    build_pattern_requests,
    build_profile_request,
    build_relation_requests,
)
from mnemosyne.graph.magma import MAGMAGraph
from mnemosyne.models import Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)


@dataclass
class CycleResult:
    """Summary of a single Dreamer cycle."""

    notes_deduped: int = 0
    superseded: int = 0
    links_created: int = 0
    patterns_found: int = 0
    contradictions_found: int = 0
    profile_updated: bool = False
    # Notes that are done, and those left for this or a later cycle.
    notes_dreamed: int = 0
    notes_waiting: int = 0
    # Notes of this cycle that a request failed for. They wait like the others.
    failed_note_ids: list[str] = field(default_factory=list)
    # Batch requests that returned nothing usable, out of those sent.
    requests_sent: int = 0
    requests_failed: int = 0
    # Why another cycle would fail as well, and the HTTP status if there was one.
    stopped: str | None = None
    stopped_status: int | None = None
    stopped_provider: str | None = None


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
        self._relations = RelationFinder(db, embedder, zvec)
        self._graph = MAGMAGraph(db)

    async def run_cycle(self, peer_id: str, skip: Collection[str] = ()) -> CycleResult:
        """Run one Dreamer cycle for a peer, on the oldest notes that wait.

        Each step is a batch of its own, because the next needs its results. What a
        step has done stays done when a later one fails. A note is done when every
        request about its relations and links that contained it was answered. The
        others wait for another cycle. Never raises for a failed batch.

        Args:
            peer_id: Whose notes to process.
            skip: Notes to leave out, such as those that just failed.

        Returns:
            Counts, and in `stopped` why there is no point in trying again now.
        """
        result = CycleResult()
        result.notes_deduped = (await self._dedup.run(peer_id)).notes_merged

        skipped = set(skip)
        waiting = await self._db.get_canonical_notes(peer_id, undreamed_only=True)
        notes = [n for n in waiting if n.id not in skipped][:DREAM_NOTES_PER_CYCLE]
        if notes:
            try:
                failed = await self._compare(notes, result)
                if result.stopped is None:
                    failed |= await self._conclude(peer_id, notes, result)
                if result.stopped is None:
                    done = [n.id for n in notes if n.id not in failed]
                    await self._db.mark_notes_dreamed(done)
                    result.notes_dreamed = len(done)
                    result.failed_note_ids = [n.id for n in notes if n.id in failed]
            except GeminiError as exc:
                logger.warning("Dreamer batch failed, %d notes wait: %s", len(notes), exc)
                result.stopped = str(exc)
            except Exception as exc:
                logger.warning("Unexpected error in a Dreamer batch", exc_info=True)
                result.stopped = str(exc) or type(exc).__name__
            await self._update_graph(peer_id, notes)
        else:
            logger.info("Nothing to dream about for peer %s", peer_id)
        result.notes_waiting = await self._db.count_waiting_notes(peer_id)
        return result

    async def _send(
        self, requests: list[dict], name: str, result: CycleResult
    ) -> list[dict | None]:
        """Run one batch. Returns a reply per request, None where there is none.

        Raises:
            GeminiError: If the batch fails, or if none of several requests got a reply.
        """
        job = await self._gemini.poll_until_done(
            await self._gemini.submit_batch(requests, name)
        )
        replies = [
            reply if isinstance(reply, dict) else None
            for reply in await self._gemini.get_results(job)
        ][:len(requests)]
        replies += [None] * (len(requests) - len(replies))

        refusal = getattr(job, "refusal", None)
        refusal = refusal if isinstance(refusal, Refusal) else None
        failed = replies.count(None) - (refusal.unsent if refusal else 0)
        result.requests_sent += len(requests) - (refusal.unsent if refusal else 0)
        result.requests_failed += failed
        if refusal is not None:
            result.stopped = refusal.message
            result.stopped_status = refusal.status
            result.stopped_provider = refusal.provider
        elif failed == len(requests) > 1:
            raise GeminiError(f"None of the {len(requests)} requests returned a result")
        elif failed:
            logger.warning("%d of %d requests of %s failed", failed, len(requests), name)
        return replies

    async def _compare(self, notes: list[Note], result: CycleResult) -> set[str]:
        """Find out which notes repeat, replace or contradict each other.

        Returns the notes of which a comparison failed.
        """
        pairs = await self._relations.find_pairs(notes)
        requests = build_relation_requests(pairs)
        if not requests:
            return set()
        replies = await self._send(requests, f"relations-{notes[0].peer_id}", result)
        # Also when the provider stopped halfway: these answers are paid for.
        counts = await self._processor.process_relations(replies, pairs)
        result.superseded = counts.superseded
        result.contradictions_found = counts.conflicts
        result.notes_deduped += counts.merged
        size = RELATION_PAIRS_PER_REQUEST
        return {
            root for i, reply in enumerate(replies) if read_relations(reply) is None
            for pair in pairs[i * size:(i + 1) * size] for root in pair.roots
        }

    async def _conclude(
        self, peer_id: str, notes: list[Note], result: CycleResult
    ) -> set[str]:
        """Link the notes that still hold, and look for patterns and the profile in them.

        Returns the notes whose links failed. Patterns and the profile see all notes
        at once, so a failure there does not count: everything would be paid twice.
        """
        fresh = await self._db.get_notes_by_ids([n.id for n in notes])
        current = await self._current([
            fresh[n.id] for n in notes
            if n.id in fresh and fresh[n.id].canonical_note_id is None
            and not fresh[n.id].is_invalidated
        ])
        if not current:
            return set()
        existing_links = [
            link for note in current for link in await self._db.get_links(note.id)
        ]
        link_requests = build_link_requests(current, existing_links)
        pattern_requests = build_pattern_requests(
            current, await self._db.list_sessions(peer_id)
        )
        peer = await self._db.get_peer(peer_id)
        profile_request = build_profile_request(
            await self._current(await self._db.get_permanent_notes(peer_id)),
            peer.static_profile if peer else None,
        )
        replies = await self._send(
            link_requests + pattern_requests + [profile_request],
            f"dreamer-{peer_id}", result,
        )
        n_link = len(link_requests)
        links, patterns = replies[:n_link], replies[n_link:-1]

        result.links_created = await self._processor.process_links(
            [r for r in links if r is not None]
        )
        result.patterns_found = await self._processor.process_patterns(
            [r for r in patterns if r is not None], peer_id
        )
        if replies[-1] is not None:
            await self._processor.process_profile(replies[-1], peer_id)
            result.profile_updated = True
        size = LINK_NOTES_PER_REQUEST
        return {
            note.id for i, reply in enumerate(links)
            if reply is None or not isinstance(reply.get("links"), list)
            for note in current[i * size:(i + 1) * size]
        }

    async def _current(self, notes: list[Note]) -> list[Note]:
        """Leave out the notes of which nothing holds any more."""
        replaced = await self._db.get_replacements([n.id for n in notes])
        return [n for n in notes if n.id not in replaced or not replaced[n.id].is_whole]

    async def _update_graph(self, peer_id: str, notes: list[Note]) -> None:
        """Add the entities of notes that have none yet to the graph. Best-effort."""
        try:
            await self._graph.load(peer_id)
            done = await self._db.get_note_ids_with_entities([n.id for n in notes])
            for note in notes:
                entities = self._graph.extract_entities(note.search_text)
                if entities and note.id not in done:
                    await self._graph.add_note_entities(note, entities)
        except Exception:
            logger.warning("Updating the entity graph failed", exc_info=True)
