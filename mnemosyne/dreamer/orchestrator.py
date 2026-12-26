"""Coordinates a Dreamer cycle: dedup → relations → links and statements → checks → graph → behavior."""

import logging
from collections.abc import Collection
from dataclasses import dataclass, field

from mnemosyne.behavior.distiller import BehaviorDistiller
from mnemosyne.behavior.reviewer import SessionReviewer
from mnemosyne.behavior.store import BehaviorStore
from mnemosyne.config import (
    BEHAVIOR_CHECKS_PER_REQUEST,
    BEHAVIOR_DISTILL_DIRECT_LIMIT,
    BEHAVIOR_REVIEWS_PER_CYCLE,
    DREAM_NOTES_PER_CYCLE,
    LINK_NOTES_PER_REQUEST,
    RELATION_PAIRS_PER_REQUEST,
    VERIFY_CLAIMS_PER_REQUEST,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.chat_client import ChatBatchClient, Refusal
from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.dreamer.gemini_client import GeminiClient, GeminiError
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.dreamer.relations import RelationFinder, read_relations
from mnemosyne.dreamer.statements import (
    Group,
    StatementMaker,
    read_missed,
    read_statements,
)
from mnemosyne.dreamer.task_builder import (
    build_behavior_check_requests,
    build_distill_requests,
    build_link_requests,
    build_match_requests,
    build_missed_limit_request,
    build_reaction_check_requests,
    build_relation_requests,
    build_review_requests,
    build_statement_requests,
    build_verify_requests,
)
from mnemosyne.dreamer.verify import Claim, may_try_again, read_verdicts
from mnemosyne.graph.magma import MAGMAGraph
from mnemosyne.llm.usage import count_tokens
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
    statements_found: int = 0
    statements_rejected: int = 0
    contradictions_found: int = 0
    # Notes that are done, and those left for this or a later cycle.
    notes_dreamed: int = 0
    notes_waiting: int = 0
    # Notes of this cycle that a request failed for. They wait like the others.
    failed_note_ids: list[str] = field(default_factory=list)
    # Behavioral memory: conversations reviewed, and what was seen in them.
    sessions_reviewed: int = 0
    behaviors_recorded: int = 0
    behaviors_without_words: int = 0  # of those recorded: they rest on signals alone
    behaviors_dropped: int = 0
    sessions_waiting: int = 0
    failed_session_ids: list[str] = field(default_factory=list)
    # What follows from it: reactions looked at and those that wait, inferences, guidelines.
    behaviors_distilled: int = 0
    behaviors_waiting: int = 0
    failed_behavior_ids: list[str] = field(default_factory=list)
    inferences_created: int = 0
    inferences_dropped: int = 0
    guidelines: int = 0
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
        small_client: ChatBatchClient | None = None,
    ) -> None:
        """Initialize with all required dependencies.

        Args:
            db: SQLite store for all CRUD operations.
            embedder: Embedding model for vectorization.
            zvec: Vector store for similarity search.
            gemini_client: Batch backend, the Gemini Batch API or a chat provider.
            deriver: Deriver API reference (reserved for future use).
            note_writer: Stores statements. Built from the stores if not given.
            small_client: A cheaper model that looks for limits the first one passed over.
                Without it `gemini_client` does that too.
        """
        self._db = db
        self._embedder = embedder
        self._zvec = zvec
        self._gemini = gemini_client
        self._small = small_client or gemini_client
        self._deriver = deriver
        self._dedup = DedupProcessor(db)
        self._processor = DreamerProcessor(db)
        self._statements = StatementMaker(
            db, embedder, zvec, note_writer or NoteWriter(db, embedder, zvec)
        )
        self._relations = RelationFinder(db, embedder, zvec)
        self._graph = MAGMAGraph(db)
        self._reviewer = SessionReviewer(db, embedder)
        self._distiller = BehaviorDistiller(db, embedder)
        self._behavior = BehaviorStore(db)

    async def run_cycle(self, peer_id: str, skip: Collection[str] = ()) -> CycleResult:
        """Run one Dreamer cycle for a peer, on the oldest notes that wait.

        Each step is a batch of its own, because the next needs its results. What a
        step has done stays done when a later one fails. A note is done when every
        request about its relations, links and statements was answered and whatever was
        concluded from it has been judged. The others wait for another cycle. Never
        raises for a failed batch.

        Conversations are reviewed last, also when no notes wait, and what was seen there
        is distilled into guidelines. A failure there changes nothing about the notes.

        Args:
            peer_id: Whose notes to process.
            skip: IDs of notes, sessions and direct notes to leave out, such as those that just failed.

        Returns:
            Counts, and in `stopped` why there is no point in trying again now.
        """
        with count_tokens() as used:
            try:
                return await self._run_cycle(peer_id, skip)
            finally:
                logger.info("Tokens of a Dreamer cycle: %s", used)

    async def _run_cycle(self, peer_id: str, skip: Collection[str]) -> CycleResult:
        """Do the work of run_cycle()."""
        result = CycleResult()
        self._statements.begin()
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
                    async with self._db.transaction():
                        # One that the user settled meanwhile was read as it was before.
                        now = await self._db.get_notes_by_ids([n.id for n in notes])
                        done = [
                            n.id for n in notes if n.id not in failed
                            and n.id in now and now[n.id].reading == n.reading
                        ]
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
        await self._review(peer_id, skipped, result)
        await self._distill(peer_id, skipped, result)
        return result

    async def _review(self, peer_id: str, skipped: set[str], result: CycleResult) -> None:
        """Review the latest conversations that wait. Never raises.

        If the batch fails as a whole, all that wait count as failed. The next ones would
        fail as well, and there can be hundreds. A conversation whose review failed is put
        off, unless the provider refused the account: that says nothing about it.
        """
        waiting: list[str] = []
        chosen: list[str] = []
        try:
            waiting = await self._reviewer.waiting(peer_id)
            result.sessions_waiting = len(waiting)
            due = await self._reviewer.due(peer_id)
            chosen = [i for i in due if i not in skipped][:BEHAVIOR_REVIEWS_PER_CYCLE]
            # An account that was just refused is refused again.
            if not chosen or result.stopped_status is not None:
                return
            reviews = await self._reviewer.review(
                chosen,
                send=lambda shown: self._send(
                    build_review_requests(shown), f"review-{peer_id}", result
                ),
                check=lambda notes: self._send(
                    build_reaction_check_requests(notes), f"check-reactions-{peer_id}", result
                ),
            )
            result.sessions_reviewed = reviews.reviewed
            result.behaviors_recorded = reviews.recorded
            result.behaviors_without_words = reviews.without_words
            result.behaviors_dropped = len(reviews.dropped)
            result.failed_session_ids = reviews.failed_session_ids
            result.sessions_waiting = len(await self._reviewer.waiting(peer_id))
            to_put_off = reviews.failed_session_ids
        except Exception:
            logger.warning("Reviewing conversations failed", exc_info=True)
            result.failed_session_ids = waiting
            to_put_off = chosen
        if to_put_off and result.stopped_status is None:
            try:
                await self._reviewer.put_off(to_put_off)
            except Exception:
                logger.warning("Could not put off failed reviews", exc_info=True)

    async def _distill(self, peer_id: str, skipped: set[str], result: CycleResult) -> None:
        """Find out what the user's reactions say, and choose the guidelines. Never raises.

        Waits while many conversations still do: an import is then distilled in a few steps
        instead of one per cycle, with reactions from different contexts side by side. One
        whose review failed does not count, or it would hold this up for good. The guidelines
        are chosen in every cycle: evidence may have been forgotten, and support gone stale.
        """
        waiting: list[str] = []
        try:
            waiting = await self._distiller.waiting(peer_id)
            result.behaviors_waiting = len(waiting)
            to_try = [i for i in waiting if i not in skipped]
            still_to_review = [
                i for i in await self._reviewer.due(peer_id)
                if i not in skipped and i not in result.failed_session_ids
            ]
            is_early = (
                len(still_to_review) > BEHAVIOR_REVIEWS_PER_CYCLE
                and len(to_try) < BEHAVIOR_DISTILL_DIRECT_LIMIT
            )
            if to_try and not is_early and result.stopped_status is None:
                found = await self._distiller.run(
                    peer_id, skip=skipped,
                    match=lambda payloads: self._send(
                        build_match_requests(payloads), f"match-{peer_id}", result
                    ),
                    draw=lambda payloads: self._send(
                        build_distill_requests(payloads), f"distill-{peer_id}", result
                    ),
                    check=lambda rules: self._check_rules(rules, peer_id, result),
                )
                result.behaviors_distilled = found.seen
                result.failed_behavior_ids = found.failed_ids
                result.inferences_created = found.created
                result.inferences_dropped = len(found.dropped_lessons)
                result.behaviors_waiting = len(await self._distiller.waiting(peer_id))
        except Exception:
            logger.warning("Distilling reactions failed", exc_info=True)
            result.failed_behavior_ids = waiting
        try:
            result.guidelines = len(await self._behavior.refresh_guidelines(peer_id))
        except Exception:
            logger.warning("Choosing the guidelines failed", exc_info=True)

    async def _check_rules(
        self, rules: list[dict], peer_id: str, result: CycleResult
    ) -> list[dict | None]:
        """Ask whether rules follow from their quotes. Returns a verdict for each."""
        answers = await self._send(
            build_behavior_check_requests(rules), f"check-{peer_id}", result
        )
        read, size = [read_verdicts(a) or {} for a in answers], BEHAVIOR_CHECKS_PER_REQUEST
        return [read[i // size].get(i % size + 1) for i in range(len(rules))]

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
        """Link the notes that still hold, and draw statements from them.

        Returns the notes of which a request about links or statements failed, or whose
        statements could not be checked.
        """
        fresh = await self._db.get_notes_by_ids([n.id for n in notes])
        current = await self._current([
            fresh[n.id] for n in notes
            if n.id in fresh and fresh[n.id].canonical_note_id is None
            and not fresh[n.id].is_invalidated
        ])
        if not current:
            return set()
        cycle = {n.id for n in current}
        existing_links = [
            link for note in current for link in await self._db.get_links(note.id)
        ]
        link_requests = build_link_requests(current, existing_links)
        groups = await self._statements.groups(peer_id, current, cycle)
        replies = await self._send(
            link_requests + build_statement_requests(groups), f"dreamer-{peer_id}", result
        )
        links, drawn = replies[:len(link_requests)], replies[len(link_requests):]
        result.links_created = await self._processor.process_links(
            [r for r in links if r is not None]
        )
        size = LINK_NOTES_PER_REQUEST
        failed = {
            note.id for i, reply in enumerate(links)
            if reply is None or not isinstance(reply.get("links"), list)
            for note in current[i * size:(i + 1) * size]
        }
        if result.stopped is not None:
            return failed

        refused = await self._judge(peer_id, groups, drawn, result, failed)
        # One second try: the model is told what was wrong with each.
        again = [c for c in refused if may_try_again(c)]
        if result.stopped is None:
            again += await self._missed(peer_id, groups, drawn)
        wanted = {note_id for c in again for note_id, _ in c.cited} & cycle
        if not wanted or result.stopped is not None:
            return failed
        groups = await self._statements.groups(
            peer_id, [n for n in current if n.id in wanted], cycle, refused=again
        )
        if groups:
            drawn = await self._send(
                build_statement_requests(groups), f"again-{peer_id}", result
            )
            if result.stopped is None:
                await self._judge(peer_id, groups, drawn, result, failed)
        return failed

    async def _missed(
        self, peer_id: str, groups: list[Group], replies: list[dict | None]
    ) -> list[Claim]:
        """Return the limits in notes that the first model made nothing of.

        About one in thirty is passed over, by chance and whatever the prompt says. This
        is a safety net: when it fails the cycle goes on as if it had found nothing.
        """
        asked = [
            (group, entries) for group, reply in zip(groups, replies)
            if (entries := self._statements.passed_over(group, reply))
        ]
        if not asked:
            return []
        try:
            job = await self._small.poll_until_done(await self._small.submit_batch(
                [build_missed_limit_request(entries) for _, entries in asked], f"missed-{peer_id}"
            ))
            answers = list(await self._small.get_results(job))
        except Exception:
            logger.warning("Looking for missed limits failed", exc_info=True)
            return []
        found, failed = [], max(len(asked) - len(answers), 0)
        for (group, entries), answer in zip(asked, answers):
            claims = read_missed(answer, group, entries)
            failed += claims is None
            found += claims or []
        if failed:
            logger.warning("%d of %d requests for missed limits failed", failed, len(asked))
        logger.info(
            "Looked at %d unused notes again: %d may hold a limit",
            sum(len(entries) for _, entries in asked), len(found),
        )
        return found

    async def _judge(
        self, peer_id: str, groups: list[Group], replies: list[dict | None],
        result: CycleResult, failed: set[str],
    ) -> list[Claim]:
        """Check what the replies claim, store what stands, and return what was refused.

        Notes whose claims nobody could judge are added to `failed`.
        """
        for group, reply in zip(groups, replies):
            if read_statements(reply, group) is None:
                failed |= group.new
        claims = await self._statements.check(peer_id, groups, replies)
        refused = [c for c in claims if c.refused is not None]
        result.statements_rejected += len(refused)
        claims = [c for c in claims if c.refused is None]
        if not claims:
            return refused
        answers = await self._send(
            build_verify_requests(await self._statements.questions(peer_id, claims)),
            f"verify-{peer_id}", result,
        )
        size = VERIFY_CLAIMS_PER_REQUEST
        read = [read_verdicts(answer) or {} for answer in answers]
        counts = await self._statements.process_statements(
            peer_id, claims, [read[i // size].get(i % size + 1) for i in range(len(claims))]
        )
        result.statements_found += counts.stored
        result.statements_rejected += counts.refused
        failed |= counts.unanswered
        return refused + [
            c for c in claims
            if c.refused is not None and not {e.note.id for e in c.evidence} & counts.unanswered
        ]

    async def _current(self, notes: list[Note]) -> list[Note]:
        """Leave out the notes of which nothing holds any more."""
        replaced = await self._db.get_replacements([n.id for n in notes])
        return [n for n in notes if n.id not in replaced or not replaced[n.id].is_whole]

    async def _update_graph(self, peer_id: str, notes: list[Note]) -> None:
        """Add the entities of notes that have none yet to the graph. Best-effort."""
        try:
            await self._graph.load(peer_id)
            stored = await self._db.get_notes_by_ids([n.id for n in notes])
            done = await self._db.get_note_ids_with_entities(list(stored))
            for note in stored.values():
                entities = self._graph.extract_entities(note.search_text)
                if entities and note.id not in done:
                    await self._graph.add_note_entities(note, entities)
        except Exception:
            logger.warning("Updating the entity graph failed", exc_info=True)
