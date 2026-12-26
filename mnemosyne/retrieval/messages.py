"""Search over raw messages: what was said, also where no note was made of it.

Search has no sense of time, and a correction is often too short to resemble what
it corrects. So nothing here relies on ranking to put a correction first: it is
looked up for each message found and placed directly above it.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, replace

import numpy as np

from mnemosyne.config import (
    CORRECTED_MIN_WORDS,
    FOLLOW_UP_WINDOW,
    RAW_MESSAGE_RESULTS,
    RECENCY_SIMILARITY_THRESHOLD,
    RETRIEVAL_FTS_LIMIT,
    RETRIEVAL_VECTOR_LIMIT,
    TRUST_USER,
)
from mnemosyne.db.sqlite_store import MATCH_END, MATCH_START, SQLiteStore
from mnemosyne.models import Message, MessageResult, Note
from mnemosyne.pipeline.message_index import chunk_id, chunk_spans
from mnemosyne.retrieval.fusion import rrf_fuse
from mnemosyne.retrieval.keywords import build_fts_query
from mnemosyne.retrieval.render import days_of
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.clear import is_covered
from mnemosyne.utils.quotes import opens_like_a_correction
from mnemosyne.utils.text import hide_forgotten, is_forgotten, wording
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

_Chunk = tuple[str, int, int]  # message ID, start, end


@dataclass(frozen=True)
class _Outdated:
    """Words from a note that were corrected or replaced."""

    note: Note
    words: str
    first: Note         # what first said otherwise
    newest: list[Note]  # what holds now, newest first
    change: str         # "corrected" or "replaced"
    day: str = ""


def _holds(text: str, words: str) -> bool:
    """Whether a text contains some wording, at word boundaries."""
    return bool(words) and f" {words} " in f" {wording(text)} "


class MessageSearch:
    """Finds what the user wrote, by keyword and by meaning."""

    def __init__(
        self, db: SQLiteStore, embedder: Embedder, zvec_messages: ZvecStore
    ) -> None:
        """Initialize with the store, the embedder and the vectors of message chunks."""
        self._db = db
        self._embedder = embedder
        self._zvec = zvec_messages

    async def search(
        self,
        query: str,
        peer_id: str,
        limit: int = RAW_MESSAGE_RESULTS,
        exclude: list[Note] | tuple[Note, ...] = (),
        query_embedding: list[float] | None = None,
    ) -> list[MessageResult]:
        """Return the messages that fit a question best, exactly as written.

        Chunks whose words are already in a note of `exclude` are left out. A
        message that corrects a result is attached to it and not counted. The query is
        embedded here unless `query_embedding` holds its vector.
        """
        if not re.search(r"\w", query) or limit <= 0:
            return []
        shown = [wording(note.content) for note in exclude]

        by_word, by_meaning = await asyncio.gather(
            self._by_word(query, peer_id, shown),
            self._by_meaning(query, peer_id, shown, query_embedding),
        )
        # Fuse per message, then show its best chunk.
        scores = rrf_fuse([[c[0] for c in by_word.values()], [c[0] for c in by_meaning.values()]])
        best: dict[str, str] = {}
        chunk_scores = rrf_fuse([list(by_word), list(by_meaning)])
        chunks = by_word | by_meaning
        for key in sorted(chunk_scores, key=chunk_scores.__getitem__, reverse=True):
            best.setdefault(chunks[key][0], key)

        messages = await self._db.get_messages_by_ids(list(scores))
        vectors = await asyncio.to_thread(self._zvec.fetch, list(best.values()))
        ordered = _newest_first(
            [(m, scores[m.id], vectors.get(best[m.id])) for m in messages.values()]
        )
        found = [
            _result(message, score, chunks[best[message.id]]) for message, score in ordered
        ]
        results = await self._with_corrections(found, messages, peer_id, limit)
        return await self._with_open_words(results)

    # ── The two searches ────────────────────────────────────────────

    async def _by_word(
        self, query: str, peer_id: str, shown: list[str]
    ) -> dict[str, _Chunk]:
        """Return the chunk with most matching words of each message, best first.

        Works from the stored text, so it finds a message the moment it is saved.
        """
        fts_query = build_fts_query(query)
        if not fts_query:
            return {}
        try:
            rows = await self._db.search_messages(fts_query, peer_id, RETRIEVAL_FTS_LIMIT)
        except Exception:
            logger.warning("Keyword search over messages failed", exc_info=True)
            return {}
        found: dict[str, _Chunk] = {}
        for message, marked in rows:
            hits = _match_positions(marked)
            counts = [
                (sum(start <= hit < end for hit in hits), n, start, end)
                for n, (start, end) in enumerate(chunk_spans(message.content))
                if not _is_shown(message.content[start:end], shown)
            ]
            count, n, start, end = max(counts, key=lambda c: (c[0], -c[1]), default=(0, 0, 0, 0))
            if count:
                found[chunk_id(message.id, n)] = (message.id, start, end)
        return found

    async def _by_meaning(
        self, query: str, peer_id: str, shown: list[str], embedding: list[float] | None = None,
    ) -> dict[str, _Chunk]:
        """Return the nearest chunk of each message, best first.

        Zvec knows no peers, and a long message can fill many places, so it is
        asked for more until there are enough messages or it has no more to give.
        """
        try:
            if embedding is None:
                embedding = await asyncio.to_thread(self._embedder.embed_query, query)
            top_k, seen = RETRIEVAL_VECTOR_LIMIT, 0
            found: dict[str, _Chunk] = {}
            while True:
                hits = await asyncio.to_thread(self._zvec.search, embedding, top_k)
                rows = await self._db.get_message_chunks([h["id"] for h in hits[seen:]], peer_id)
                messages = await self._db.get_messages_by_ids(
                    list({row[0] for row in rows.values()})
                )
                taken = {chunk[0] for chunk in found.values()}
                for hit in hits[seen:]:
                    row = rows.get(hit["id"])
                    if row is None or row[0] in taken or len(found) == RETRIEVAL_VECTOR_LIMIT:
                        continue
                    if not _is_shown(messages[row[0]].content[row[1]:row[2]], shown):
                        taken.add(row[0])
                        found[hit["id"]] = row
                if len(found) == RETRIEVAL_VECTOR_LIMIT or len(hits) < top_k:
                    return found
                seen, top_k = len(hits), top_k * 4
        except Exception:
            logger.warning("Vector search over messages failed", exc_info=True)
            return {}

    # ── Corrections ─────────────────────────────────────────────────

    async def _with_corrections(
        self,
        found: list[MessageResult],
        messages: dict[str, Message],
        peer_id: str,
        limit: int,
    ) -> list[MessageResult]:
        """Attach to each result what corrected it, and keep the first `limit`."""
        outdated = await self._corrected(peer_id) + await self._superseded(peer_id)

        results: list[MessageResult] = []
        attached: set[str] = set()

        async def annotate(result: MessageResult, message: Message, depth: int) -> MessageResult:
            """Add the notes that replaced it, or else the message that may correct it."""
            if change := _change(message, result.excerpt, outdated):
                return result.model_copy(update=change)
            if depth == 0:
                return result
            following = await self._db.get_next_user_messages(message, FOLLOW_UP_WINDOW)
            later = next(
                (m for m in following
                 if m.trust == TRUST_USER and opens_like_a_correction(m.content)), None,
            )
            if later is None or later.id in attached:
                return result
            attached.add(later.id)
            start, end = chunk_spans(later.content)[0]
            # A correction can itself be taken back by the next one.
            nested = await annotate(
                _result(later, 0.0, (later.id, start, end)), later, depth - 1
            )
            return result.model_copy(update={"followed_by": nested})

        for result in found:
            if result.message_id in attached:
                continue
            annotated = await annotate(result, messages[result.message_id], FOLLOW_UP_WINDOW)
            # The search may have found the correction on its own, and higher up.
            # It is shown once, above what it corrects, in the better place.
            chain, below = set(), annotated.followed_by
            while below is not None:
                chain.add(below.message_id)
                below = below.followed_by
            places = [i for i, r in enumerate(results) if r.message_id in chain]
            if places:
                results = [r for r in results if r.message_id not in chain]
                results.insert(places[0], annotated)
            elif len(results) < limit:
                results.append(annotated)
            else:
                break
        return results

    async def _with_open_words(self, results: list[MessageResult]) -> list[MessageResult]:
        """Mark the words in each excerpt that could mean several things."""
        shown: list[MessageResult] = []
        for result in results:
            below: MessageResult | None = result
            while below is not None:
                shown.append(below)
                below = below.followed_by
        unclear: dict[str, list[Note]] = {}
        for note in await self._db.get_unclear_notes({r.message_id for r in shown}):
            unclear.setdefault(note.source_message_id, []).append(note)

        def _mark(result: MessageResult) -> MessageResult:
            """Add the open words of the notes whose quote is in the excerpt."""
            return result.model_copy(update={
                "unclear": [
                    question for note in unclear.get(result.message_id, ())
                    if note.content in result.excerpt for question in note.questions
                ],
                "followed_by": result.followed_by and _mark(result.followed_by),
            })

        return [_mark(r) for r in results] if unclear else results

    async def _corrected(self, peer_id: str) -> list[_Outdated]:
        """Return what the user corrected, with the newest live version of each."""
        corrected = await self._db.get_corrected_notes(peer_id)
        by_id = {note.id: note for note in corrected}
        wanted = {n.invalidated_by for n in corrected} - set(by_id)
        by_id |= await self._db.get_notes_by_ids(list(wanted))
        found: list[_Outdated] = []
        for note in corrected:
            first = latest = by_id.get(note.invalidated_by)
            passed = {note.id}
            while latest is not None and latest.is_invalidated and latest.id not in passed:
                passed.add(latest.id)
                latest = by_id.get(latest.invalidated_by)
            if first is not None and latest is not None and not latest.is_invalidated:
                found.append(_Outdated(note, note.content, first, [latest], "corrected"))
        return await self._with_days(found)

    async def _superseded(self, peer_id: str) -> list[_Outdated]:
        """Return what the user said otherwise later, whole notes or parts of them."""
        notes = await self._db.get_superseded_notes(peer_id)
        replacements = await self._db.get_replacements([n.id for n in notes])
        found: list[_Outdated] = []
        for note in notes:
            replacement = replacements[note.id]
            if replacement.is_whole:
                found.append(_Outdated(
                    note, note.content, replacement.ended_by, replacement.newest, "replaced"
                ))
            else:
                found += [
                    _Outdated(note, part.quote, part.note, replacement.newest, "replaced")
                    for part in replacement.parts
                ]
        return await self._with_days(found)

    async def _with_days(self, found: list[_Outdated]) -> list[_Outdated]:
        """Add the day on which each was replaced."""
        days = await days_of(self._db, [o.first for o in found])
        return [replace(o, day=days[o.first.id]) for o in found]


# ── Helpers ─────────────────────────────────────────────────────────


def _result(message: Message, score: float, chunk: _Chunk) -> MessageResult:
    """Build a result around one chunk of a message."""
    excerpt = message.content[chunk[1]:chunk[2]].strip()
    return MessageResult(
        message_id=message.id,
        created_at=message.created_at,
        trust=message.trust,
        excerpt=hide_forgotten(excerpt),
        is_excerpt=excerpt != message.content.strip(),
        score=score,
        said_on=local_time(
            message.created_at, message.metadata.get("timezone")
        ).date().isoformat(),
    )


def _is_shown(chunk: str, shown: list[str]) -> bool:
    """Whether a chunk says nothing beyond a note that is already shown."""
    if is_forgotten(chunk):
        return True
    words = wording(chunk)
    return not words or any(f" {words} " in f" {note} " for note in shown)


def _match_positions(marked: str) -> list[int]:
    """Return where the marked words start in the text without the marks."""
    positions, marks = [], 0
    for i, char in enumerate(marked):
        if char == MATCH_START:
            positions.append(i - marks)
        if char in (MATCH_START, MATCH_END):
            marks += 1
    return positions


def _change(message: Message, excerpt: str, outdated: list[_Outdated]) -> dict[str, object]:
    """Return what later notes changed about a message, or {} if nothing.

    Outdated words belong to the message they came from, and to any other that says
    the same. Said again after the change, they stand. What a message itself changed
    its mind about is in plain sight.
    """
    newest: dict[str, Note] = {}
    applied: list[_Outdated] = []
    for old in outdated:
        words = wording(old.words)
        if old.first.source_message_id == message.id or not (
            old.note.source_message_id == message.id or (
                len(words.split()) >= CORRECTED_MIN_WORDS
                and message.created_at < old.first.created_at
                and _holds(message.content, words)
            )
        ):
            continue
        applied.append(old)
        newest |= {n.id: n for n in old.newest if n.source_message_id != message.id}
    if not newest:
        return {}
    is_correction = any(old.change == "corrected" for old in applied)
    kind = "corrected" if is_correction else "replaced"
    return {
        "replaced_by": sorted(
            newest.values(), key=lambda n: (n.created_at, n.id), reverse=True
        ),
        "change": kind,
        "changed_on": max(old.day for old in applied if old.change == kind),
        "is_partly_changed": not is_covered(excerpt, [old.words for old in applied]),
    }


def _newest_first(
    found: list[tuple[Message, float, list[float] | None]],
) -> list[tuple[Message, float]]:
    """Sort by score, with a newer message above an older one that says the same.

    As with notes, the newer one takes the older one's score, so that a chain of
    updates carries it all the way forward.
    """
    ranked: list[tuple[Message, float, np.ndarray | None]] = []
    for message, score, vector in sorted(found, key=lambda f: (f[0].created_at, f[0].id)):
        unit = None if vector is None else np.asarray(vector, dtype=np.float64)
        if unit is not None:
            for _, older_score, other in ranked:
                if (
                    other is not None and older_score > score
                    and float(unit @ other) >= RECENCY_SIMILARITY_THRESHOLD
                ):
                    score = older_score
        ranked.append((message, score, unit))
    ranked.sort(key=lambda r: (r[1], r[0].created_at, r[0].id), reverse=True)
    return [(message, score) for message, score, _ in ranked]
