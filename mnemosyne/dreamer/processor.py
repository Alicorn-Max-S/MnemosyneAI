"""Processes Dreamer batch results back into SQLite and Zvec stores."""

import logging
import sqlite3
from dataclasses import dataclass

from mnemosyne.config import (
    DEFAULT_CONFIDENCE_INFERENCE,
    DEFAULT_EMOTIONAL_WEIGHT,
    DURABILITY_CONTEXTUAL,
    NOTE_TYPE_INFERENCE,
    OFFERED_LINK_TYPES,
    PROVENANCE_INFERRED,
    RELATION_PAIRS_PER_REQUEST,
    TRUST_AGENT,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.dedup import merge
from mnemosyne.dreamer.relations import (
    KIND_FIXED,
    KIND_SEVERAL,
    RELATION_CONFLICT,
    RELATION_SAME,
    RELATION_SEPARATE,
    RELATION_UPDATE,
    Pair,
    may_relate,
    read_relations,
    root_id,
)
from mnemosyne.models import NewNote
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.clear import numbers
from mnemosyne.utils.quotes import find_quote, opens_like_a_correction, says_it_changed
from mnemosyne.utils.text import wording

logger = logging.getLogger(__name__)


def _items(result: dict, key: str) -> list[dict]:
    """Return the dict entries of a result list, ignoring anything malformed."""
    value = result.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


@dataclass
class RelationCounts:
    """What came of comparing pairs of notes."""

    superseded: int = 0
    conflicts: int = 0
    merged: int = 0


@dataclass
class _Verdict:
    """What will be done about a pair, with the user's own words that show it."""

    pair: Pair
    relation: str
    quote_a: str | None = None
    quote_b: str | None = None


def _check(pair: Pair, entry: dict) -> _Verdict:
    """Turn the model's answer into what may be done. When in doubt that is nothing."""
    separate = _Verdict(pair, RELATION_SEPARATE)
    relation = entry["relation"]
    if relation == RELATION_SEPARATE:
        return separate
    if relation != RELATION_SAME and entry.get("still") is True:
        logger.info("Dropped a relation: the model says that the older note still holds")
        return separate

    older, newer = pair.older, pair.newer
    quotes = []
    for note, key in ((older, "quote_a"), (newer, "quote_b")):
        quote = entry.get(key)
        span = find_quote(note.content, quote) if isinstance(quote, str) else None
        if span is None:
            logger.info("Dropped a relation: its quote is not in note %s", note.id)
            return separate
        quotes.append(note.content[slice(*span)])

    if (
        relation == RELATION_UPDATE and entry.get("kind") == KIND_SEVERAL
        and not says_it_changed(newer.content)
    ):
        logger.info("Dropped an update: a second job or car does not end the first")
        return separate
    if relation == RELATION_UPDATE and (
        not pair.in_order  # nothing tells which of them holds now
        or (entry.get("kind") == KIND_FIXED and not opens_like_a_correction(newer.content))
    ):
        relation = RELATION_CONFLICT
    if relation == RELATION_SAME:
        is_repeat = (
            numbers(older.search_text) == numbers(newer.search_text)
            and (older.event_start, older.event_end) == (newer.event_start, newer.event_end)
            and older.trust == newer.trust
        )
        return _Verdict(pair, relation, *quotes) if is_repeat else separate
    if wording(quotes[0]) == wording(quotes[1]):  # the same words change nothing
        return separate
    if relation == RELATION_CONFLICT and older.trust != newer.trust:
        return separate
    if not may_relate(older, newer, pair.in_order):
        return separate
    return _Verdict(pair, relation, *quotes)


class DreamerProcessor:
    """Processes Dreamer batch results into persistent stores.

    All methods are best-effort: individual failures are logged but never
    raised. Return values reflect partial success counts.
    """

    def __init__(self, db: SQLiteStore, note_writer: NoteWriter) -> None:
        """Initialize with the database and the writer for inferences."""
        self._db = db
        self._writer = note_writer

    async def process_links(self, results: list[dict]) -> int:
        """Parse link generation results and create links in SQLite.

        Args:
            results: Parsed JSON dicts from Gemini, each containing a
                ``links`` list.

        Returns:
            Number of links successfully created.
        """
        count = 0
        for result in results:
            links = _items(result, "links")
            for link_data in links:
                try:
                    source_id = link_data.get("source_id")
                    target_id = link_data.get("target_id")
                    link_type = link_data.get("link_type")
                    strength = link_data.get("strength", 0.5)

                    if not source_id or not target_id or not link_type:
                        logger.debug("Skipping link with missing fields: %s", link_data)
                        continue

                    if link_type not in OFFERED_LINK_TYPES:
                        logger.debug("Skipping invalid link type: %s", link_type)
                        continue

                    strength = max(0.0, min(1.0, float(strength)))

                    await self._db.create_link(
                        source_note_id=source_id,
                        target_note_id=target_id,
                        link_type=link_type,
                        strength=strength,
                    )
                    count += 1
                except sqlite3.IntegrityError:
                    logger.debug(
                        "Duplicate link %s→%s (%s), skipping",
                        link_data.get("source_id"),
                        link_data.get("target_id"),
                        link_data.get("link_type"),
                    )
                except Exception:
                    logger.warning(
                        "Failed to create link: %s", link_data, exc_info=True
                    )

        logger.info("Processed links: %d created", count)
        return count

    async def process_patterns(self, results: list[dict], peer_id: str) -> int:
        """Create inference notes from detected patterns.

        Each pattern becomes a Note with ``note_type="inference"``,
        ``provenance="inferred"``, ``durability="contextual"``.

        Args:
            results: Parsed JSON dicts from Gemini, each containing a
                ``patterns`` list.
            peer_id: The peer these patterns belong to.

        Returns:
            Number of inference notes successfully created.
        """
        count = 0
        for result in results:
            patterns = _items(result, "patterns")
            for pattern in patterns:
                try:
                    content = pattern.get("content")
                    if not isinstance(content, str) or not content.strip():
                        continue

                    keywords = [
                        k for k in pattern.get("keywords") or [] if isinstance(k, str)
                    ]
                    supporting_ids = [
                        i for i in pattern.get("supporting_note_ids") or []
                        if isinstance(i, str)
                    ]
                    occasions = await self._db.count_occasions(supporting_ids)

                    # An inference is never stored without its evidence.
                    async with self._db.transaction():
                        note, = await self._writer.store(peer_id, [NewNote(
                            content=content,
                            keywords=keywords,
                            note_type=NOTE_TYPE_INFERENCE,
                            provenance=PROVENANCE_INFERRED,
                            trust=TRUST_AGENT,
                            durability=DURABILITY_CONTEXTUAL,
                            importance=compute_importance(DEFAULT_EMOTIONAL_WEIGHT, occasions),
                            confidence=DEFAULT_CONFIDENCE_INFERENCE,
                            is_buffered=False,
                        )])
                        for supporting_id in supporting_ids:
                            try:
                                await self._db.create_link(
                                    source_note_id=note.id,
                                    target_note_id=supporting_id,
                                    link_type="derived_from",
                                )
                            except sqlite3.IntegrityError:
                                logger.debug("No derived_from link to %s", supporting_id)
                    await self._writer.index([note])

                    count += 1
                except Exception:
                    logger.warning(
                        "Failed to process pattern: %s",
                        str(pattern.get("content"))[:80],
                        exc_info=True,
                    )

        logger.info("Processed patterns: %d created", count)
        return count

    async def process_relations(
        self, results: list[dict | None], pairs: list[Pair]
    ) -> RelationCounts:
        """Check what the model said about each pair, and apply it.

        Args:
            results: One reply per request of build_relation_requests(pairs).
            pairs: The pairs, in the order in which they were asked about.

        Updates come first, oldest first: "I live in Berlin", said before and after
        "I moved to Munich", is not to be merged across it.
        """
        verdicts: list[_Verdict] = []
        unlike: set[frozenset[str]] = set()  # asked about, and not the same
        for i, result in enumerate(results):
            entries = read_relations(result) or {}
            start = i * RELATION_PAIRS_PER_REQUEST
            for n, pair in enumerate(pairs[start:start + RELATION_PAIRS_PER_REQUEST], start=1):
                if n in entries:
                    verdict = _check(pair, entries[n])
                    if verdict.relation != RELATION_SAME:
                        unlike.add(frozenset(pair.roots))
                    verdicts.append(verdict)

        counts = RelationCounts()
        by_time = sorted(verdicts, key=lambda v: (v.pair.newer.created_at, v.pair.newer.id))
        for relation, apply in (
            (RELATION_UPDATE, self._apply_update), (RELATION_CONFLICT, self._apply_conflict),
        ):
            for verdict in by_time:
                if verdict.relation == relation:
                    try:
                        await apply(verdict, counts)
                    except Exception:
                        logger.warning("Could not apply a relation", exc_info=True)
        joined: dict[str, set[str]] = {}
        for verdict in by_time:
            if verdict.relation == RELATION_SAME:
                try:
                    await self._apply_same(verdict.pair, joined, unlike, counts)
                except Exception:
                    logger.warning("Could not merge two notes", exc_info=True)
        logger.info(
            "Relations: %d replaced, %d conflicts, %d merged",
            counts.superseded, counts.conflicts, counts.merged,
        )
        return counts

    async def _still_there(self, pair: Pair) -> bool:
        """Whether both notes are live. A batch can take hours."""
        found = await self._db.get_notes_by_ids([pair.older.id, pair.newer.id])
        return len(found) == 2 and not any(n.is_invalidated for n in found.values())

    async def _apply_update(self, verdict: _Verdict, counts: RelationCounts) -> None:
        """Let the newer note replace what no longer holds of the older one."""
        pair = verdict.pair
        async with self._db.transaction():
            if await self._still_there(pair):
                counts.superseded += await self._db.supersede_note(
                    pair.older.id, pair.newer.id, verdict.quote_a, verdict.quote_b
                )

    async def _apply_conflict(self, verdict: _Verdict, counts: RelationCounts) -> None:
        """Record that two notes contradict each other, if both still hold."""
        pair = verdict.pair
        async with self._db.transaction():
            if not await self._still_there(pair):
                return
            replaced = await self._db.get_replacements([pair.older.id, pair.newer.id])
            if any(r.is_whole for r in replaced.values()):
                return
            links = await self._db.get_links(pair.older.id)
            for link in links:  # one made before quotes were checked
                if link.link_type == "contradicts" and pair.newer.id in (
                    link.source_note_id, link.target_note_id
                ):
                    await self._db.delete_link(link.id)
            await self._db.create_link(
                pair.newer.id, pair.older.id, "contradicts", strength=1.0,
                metadata={"old_quote": verdict.quote_a, "new_quote": verdict.quote_b},
            )
            counts.conflicts += 1

    async def _apply_same(
        self, pair: Pair, joined: dict[str, set[str]], unlike: set[frozenset[str]],
        counts: RelationCounts,
    ) -> None:
        """Merge two notes, unless that would hide something.

        `joined` holds, by canonical ID, the notes that were merged in this run.
        """
        async with self._db.transaction():
            if not await self._still_there(pair):
                return
            notes = await self._db.get_notes_by_ids([pair.older.id, pair.newer.id])
            roots = list(dict.fromkeys(root_id(n) for n in notes.values()))
            if len(roots) < 2 or await self._db.get_replacements(roots):
                return
            first, second = (joined.get(root, {root}) for root in roots)
            if any(frozenset((a, b)) in unlike for a in first for b in second):
                return
            canonical = await self._db.get_notes_by_ids(roots)
            await merge(self._db, list(canonical.values()))
            merged = await self._db.get_notes_by_ids(roots)
            joined[root_id(merged[roots[0]])] = first | second
            counts.merged += 1

    async def process_profile(self, result: dict, peer_id: str) -> None:
        """Update the peer's static profile from Gemini results.

        Args:
            result: Parsed JSON dict containing profile sections.
            peer_id: The peer to update.
        """
        try:
            # Handle both {"profile": {...}} and direct section dict
            profile = result.get("profile", result)

            if not isinstance(profile, dict):
                logger.warning("Invalid profile format: expected dict, got %s", type(profile))
                return

            await self._db.update_peer(peer_id, static_profile=profile)
            logger.info("Updated static profile for peer %s", peer_id)
        except Exception:
            logger.warning(
                "Failed to update profile for peer %s", peer_id, exc_info=True
            )
