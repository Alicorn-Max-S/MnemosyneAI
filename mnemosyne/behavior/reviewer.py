"""Peer review of finished conversations: how did the user take what the agent did?

The reviewer never sees what is believed about the user already. It would find it again.
"""

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from mnemosyne.behavior.recheck import recheck, shown_text, to_check
from mnemosyne.behavior.signals import (
    NextSession,
    Signal,
    Vector,
    find_signals,
    in_words,
    seconds_between,
)
from mnemosyne.behavior.store import BehaviorStore, Review, vector_text
from mnemosyne.behavior.validate import (
    OVER_THE_LIMIT,
    Checked,
    Dropped,
    Observation,
    Shown,
    keep_best,
    read_observations,
    validate,
)
from mnemosyne.config import (
    BEHAVIOR_REVIEW_CHUNK_CHARS,
    BEHAVIOR_REVIEW_OVERLAP,
    SIGNAL_EMBED_CHARS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Message
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.text import hide_forgotten
from mnemosyne.vectors.embedder import Embedder

logger = logging.getLogger(__name__)

# Shows conversations to the model, and returns a reply for each, None where there is none.
Send = Callable[[list[dict]], Awaitable[list[dict | None]]]


@dataclass
class ReviewResult:
    """What a batch of reviews came to."""

    reviewed: int = 0
    recorded: int = 0
    without_words: int = 0  # of those recorded: only signals, no words of the user
    failed_session_ids: list[str] = field(default_factory=list)  # they wait for another try
    dropped: list[tuple[str, Dropped]] = field(default_factory=list)  # with their session ID
    signals_removed: int = 0
    standing_cleared: int = 0

    @property
    def dropped_by_rule(self) -> Counter[str]:
        """How many observations each rule dropped."""
        return Counter(item.rule for _, item in self.dropped)


@dataclass(frozen=True)
class _Chunk:
    """A part of a conversation that goes into one request."""

    review: Review
    shown: Shown

    @property
    def payload(self) -> dict:
        """What the model gets to see."""
        messages = self.review.messages
        entries = []
        for n, message in self.shown.messages.items():
            entry: dict = {"n": n, "role": message.role}
            if n > 1:
                entry["after"] = in_words(max(
                    seconds_between(messages[n - 2].created_at, message.created_at), 0
                ))
            if n not in self.shown.new:
                entry["seen"] = True
            if fired := [f"{s.kind}: {s.detail}" for s in self.shown.signals if s.message_number == n]:
                entry["signals"] = fired
            entries.append(entry | {"text": shown_text(message)})
        first = messages[0]
        day = local_time(first.created_at, first.metadata.get("timezone")).date().isoformat()
        return {"date": day, "messages": entries}


class SessionReviewer:
    """Asks a model how the user took the agent's answers, and stores what holds."""

    def __init__(self, db: SQLiteStore, embedder: Embedder) -> None:
        """Initialize with the store and the embedding model."""
        self._store = BehaviorStore(db)
        self._embedder = embedder

    async def waiting(self, peer_id: str) -> list[str]:
        """Return the conversations that wait for a review, the latest first."""
        return await self._store.sessions_to_review(peer_id)

    async def due(self, peer_id: str) -> list[str]:
        """Return those that wait, without the ones whose review failed not long ago."""
        return await self._store.sessions_to_review(peer_id, due_only=True)

    async def put_off(self, session_ids: Sequence[str]) -> None:
        """Try these again later, because their review failed."""
        await self._store.record_failures(session_ids)

    async def review(self, session_ids: Sequence[str], send: Send, check: Send) -> ReviewResult:
        """Review conversations, and store what was seen in them.

        A conversation is reviewed once every part of it got a usable answer, also when
        there was nothing to see, and its notes were looked at a second time. The others
        are listed as failed.

        Args:
            session_ids: Which conversations.
            send: Asks what was seen in conversations.
            check: Asks whether notes read the user right. See recheck.py.

        Raises:
            GeminiError: Whatever `send` or `check` raises when a batch fails as a whole.
        """
        result = ReviewResult()
        reviews = [r for i in session_ids if (r := await self._store.begin_review(i)) is not None]
        chunks = [_split(review, await self._signals(review)) for review in reviews]
        payloads = [c.payload for parts in chunks for c in parts]
        replies = iter(await send(payloads) if payloads else [])
        seen: list[tuple[Review, list[Checked]]] = []
        for review, parts in zip(reviews, chunks):
            answers = [next(replies) for _ in parts]
            if any(read_observations(answer) is None for answer in answers):
                result.failed_session_ids.append(review.session.id)
                continue
            seen.append((review, [validate(a, c.shown) for a, c in zip(answers, parts)]))
        found = [[o for part in checked for o in part.observations] for _, checked in seen]
        payloads = [to_check(r.messages, notes) for (r, _), notes in zip(seen, found) if notes]
        verdicts = iter(await check(payloads) if payloads else [])
        for (review, checked), notes in zip(seen, found):
            judged = recheck(next(verdicts), review.messages, notes) if notes else ([], [])
            if judged is None:
                result.failed_session_ids.append(review.session.id)
                continue
            try:
                await self._store_one(review, checked, *judged, result)
            except Exception:
                logger.warning("Could not store a review", exc_info=True)
                result.failed_session_ids.append(review.session.id)
        logger.info(
            "Reviewed %d sessions: %d behavioral notes, %d without words, %d failed, dropped %s",
            result.reviewed, result.recorded, result.without_words, len(result.failed_session_ids),
            dict(result.dropped_by_rule),
        )
        return result

    async def _store_one(
        self, review: Review, checked: list[Checked], notes: list[Observation],
        dropped: list[Dropped], result: ReviewResult,
    ) -> None:
        """Store what holds of one conversation, and count the rest."""
        found, left_out = keep_best(notes)
        vectors = await self._embed([vector_text(o.trigger, o.lesson) for o in found])
        if not await self._store.save_review(review, found, vectors):
            return  # it is gone, or no longer to be reviewed
        result.reviewed += 1
        result.recorded += len(found)
        result.without_words += sum(o.reaction_message is None for o in found)
        result.signals_removed += sum(c.signals_removed for c in checked)
        result.standing_cleared += sum(c.standing_cleared for c in checked)
        session_id = review.session.id
        result.dropped += [(session_id, item) for c in checked for item in c.dropped]
        result.dropped += [(session_id, item) for item in dropped]
        result.dropped += [(session_id, Dropped(OVER_THE_LIMIT, None))] * left_out

    async def _signals(self, review: Review) -> list[Signal]:
        """Find the signals of a conversation. Only the user's messages are embedded."""
        users = [n for n, m in enumerate(review.messages, start=1) if m.role == "user"]
        texts = [_embedded_text(review.messages[n - 1]) for n in users]
        if review.next_message is not None:
            texts.append(_embedded_text(review.next_message))
        vectors = await self._embed(texts)
        following = None
        if review.next_message is not None:
            following = NextSession(review.next_started_at, vectors[-1])
        return find_signals(
            review.messages, dict(zip(users, vectors)), following,
            is_imported=review.session.source is not None,
        )

    async def _embed(self, texts: list[str]) -> list[Vector]:
        """Return the vectors of some texts."""
        return await asyncio.to_thread(self._embedder.embed_documents, texts) if texts else []


def _embedded_text(message: Message) -> str:
    """Return the part of a message that is compared with others."""
    return hide_forgotten(message.content[:SIGNAL_EMBED_CHARS])


def _split(review: Review, signals: list[Signal]) -> list[_Chunk]:
    """Divide what is new into parts, each with a few messages before it as context.

    Every message is new in exactly one part, so no reaction is found twice. A part without
    a new user message has no reaction to find and is left out.
    """
    numbered = dict(enumerate(review.messages, start=1))
    new = [n for n, m in numbered.items() if m.id in review.new_ids]
    parts: list[list[int]] = []
    size = 0
    for n in new:
        length = len(shown_text(numbered[n]))
        if not parts or size + length > BEHAVIOR_REVIEW_CHUNK_CHARS:
            parts.append([])
            size = 0
        parts[-1].append(n)
        size += length
    chunks = []
    for part in parts:
        if any(numbered[n].role == "user" for n in part):
            first = max(part[0] - BEHAVIOR_REVIEW_OVERLAP, 1)
            messages = {n: numbered[n] for n in range(first, part[-1] + 1)}
            chunks.append(_Chunk(review, Shown(
                messages, frozenset(part), [s for s in signals if s.message_number in messages],
            )))
    return chunks
