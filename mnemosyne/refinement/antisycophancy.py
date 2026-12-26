"""Anti-sycophancy guards — keeping personalization from feeding on itself.

Memory plus personalization has an obvious failure mode: the agent surfaces what
it surfaced last time, the user engages with it because it is what they were
shown, and the loop tightens until the memory is a mirror. Five layers push back.

Layer 1, provenance-weighted scoring, lives in ``scorer.py``. This module holds
the other four:

* :func:`enforce_topic_diversity` — no single topic may own the result set.
* :func:`apply_epsilon_exploration` — sometimes return something unasked for.
* :func:`generate_antisycophancy_prompt` — tell the model memory is context,
  not agreement.
* :class:`AgentTopicTracker` — notice topics only the agent keeps raising.

Each layer is independent and side-effect free with respect to the others, so
the retriever can drop any one of them without disturbing the rest.
"""

import asyncio
import json
import logging
import random
from dataclasses import dataclass, field

import numpy as np

from mnemosyne.config import (
    ANTISYC_AGENT_TOPIC_DECAY_SESSIONS,
    ANTISYC_CLUSTER_SIMILARITY,
    ANTISYC_EPSILON,
    ANTISYC_TOPIC_CLUSTER_CAP,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import RetrievalResult
from mnemosyne.utils.unionfind import UnionFind
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import note_vectors

logger = logging.getLogger(__name__)

# RetrievalResult.source for a note injected by epsilon-greedy exploration.
# Downstream consumers use it to tell a random pick from an earned result.
EXPLORATION_SOURCE = "exploration"

# The fixed warning appended wherever memory context is injected.  Static text,
# not LLM-generated — the point is that it never drifts.
ANTISYCOPHANCY_WARNING = """\
The following memories are provided for context only. Do not:
- Assume these memories represent the user's current views or interests
- Proactively introduce topics merely because they appear in memory
- Agree with positions in memory without the user raising them
- Treat memory-derived facts as more reliable than the user's current statements
If the user contradicts a memory, trust the user's current statement."""


# ── Layer 2: topic cluster diversity cap ────────────────────────────


async def enforce_topic_diversity(
    results: list[RetrievalResult],
    embedder: Embedder,
    cap: float = ANTISYC_TOPIC_CLUSTER_CAP,
    vectors: dict[str, list[float]] | None = None,
) -> list[RetrievalResult]:
    """Cap the share of a result set any one topic may occupy.

    Results are clustered by embedding cosine similarity above
    ``ANTISYC_CLUSTER_SIMILARITY`` using union-find. A cluster holding more than
    `cap` of the set loses its lowest-scored members until it fits, which frees
    those slots for next-best results from other clusters once the caller
    truncates to its limit.

    A set that collapses into a single cluster is returned untouched: there is
    no diversity to enforce, and trimming it would mean answering a focused
    question with fewer memories for no gain.

    `vectors` holds note vectors the caller already has, by note ID. Only notes
    missing from it are embedded.
    """
    if len(results) <= 1:
        return list(results)

    known = dict(vectors or {})
    missing = [r.note for r in results if r.note.id not in known]
    if missing:
        known.update(await asyncio.to_thread(note_vectors, missing, embedder))
    units = [_unit(known[r.note.id]) for r in results]
    ids = [r.note.id for r in results]

    union_find = UnionFind(ids)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if float(np.dot(units[i], units[j])) > ANTISYC_CLUSTER_SIMILARITY:
                union_find.union(ids[i], ids[j])

    clusters = union_find.groups()
    if len(clusters) <= 1:
        logger.debug(
            "Topic diversity: %d results form one cluster, returning as-is",
            len(results),
        )
        return list(results)

    # Floor, so the surviving share is genuinely at or under the cap.
    max_per_cluster = max(1, int(cap * len(results)))
    by_id = {r.note.id: r for r in results}

    dropped: set[str] = set()
    for members in clusters.values():
        if len(members) <= max_per_cluster:
            continue
        ranked = sorted(members, key=lambda nid: by_id[nid].score, reverse=True)
        dropped.update(ranked[max_per_cluster:])

    if not dropped:
        return list(results)

    logger.info(
        "Topic diversity cap dropped %d of %d results (max %d per cluster)",
        len(dropped), len(results), max_per_cluster,
    )
    return [r for r in results if r.note.id not in dropped]


# ── Layer 3: epsilon-greedy exploration ─────────────────────────────


async def apply_epsilon_exploration(
    results: list[RetrievalResult],
    peer_id: str,
    db: SQLiteStore,
    epsilon: float = ANTISYC_EPSILON,
) -> list[RetrievalResult]:
    """Occasionally trade the weakest result for a random memory.

    With probability `epsilon` the lowest-scored result is replaced by a random
    live note the query did not surface, tagged ``source="exploration"`` with
    ``score=0.0`` so callers can tell a random pick from an earned one. This is
    what keeps retrieval from converging on the same handful of memories.

    Returns the results unchanged when the roll fails, when there is nothing to
    replace, or when the peer has no eligible note left to offer.
    """
    if not results:
        return list(results)
    if random.random() >= epsilon:
        return list(results)

    # The words behind a statement are part of its result and no news.
    exclude = [i for r in results for i in (r.note.id, *(e.note.id for e in r.evidence))]
    note = await db.get_random_note(peer_id, exclude_ids=exclude)
    if note is None:
        logger.debug("No eligible note for exploration on peer %s, skipping", peer_id)
        return list(results)

    lowest = min(range(len(results)), key=lambda i: results[i].score)
    explored = list(results)
    explored[lowest] = RetrievalResult(
        note=note,
        score=0.0,
        composite_score=0.0,
        rrf_score=0.0,
        # No scoring pass ran on this note — neutral multipliers say so rather
        # than implying it earned them.
        decay_strength=1.0,
        provenance_weight=1.0,
        fatigue_factor=1.0,
        inference_discount=1.0,
        source=EXPLORATION_SOURCE,
    )
    logger.info(
        "Epsilon exploration swapped %s for random note %s",
        results[lowest].note.id, note.id,
    )
    return explored


# ── Layer 4: anti-sycophancy system prompt ──────────────────────────


def generate_antisycophancy_prompt(profile_text: str, memory_count: int) -> str:
    """Build the system-prompt fragment to append when memory context is injected.

    Pure function, no I/O. The profile and memory count are framed as context,
    then the fixed warning tells the model what not to conclude from either.
    """
    parts: list[str] = []
    if profile_text and profile_text.strip():
        parts.append(profile_text.strip())
    noun = "memory" if memory_count == 1 else "memories"
    parts.append(f"{memory_count} {noun} retrieved for this turn.")
    parts.append(ANTISYCOPHANCY_WARNING)
    return "\n\n".join(parts)


# ── Layer 5: agent-topic decay flagging ─────────────────────────────


@dataclass
class Topic:
    """A topic embedding, optionally carrying the notes it was derived from.

    ``track_session`` accepts bare vectors too; note IDs are what let
    :meth:`AgentTopicTracker.get_flagged_notes` name the notes a flagged topic
    should penalize.
    """

    embedding: list[float]
    note_ids: list[str] = field(default_factory=list)


@dataclass
class _TrackedTopic:
    """One row of agent_topic_tracker, decoded."""

    id: str
    embedding: list[float]
    note_ids: list[str]
    consecutive: int
    last_organic_session_id: str | None
    last_seen_session_id: str | None
    flagged: bool

    @classmethod
    def from_row(cls, row: dict) -> "_TrackedTopic":
        """Decode a tracker row, tolerating a topic_cluster we cannot parse."""
        embedding, note_ids = _decode_cluster(row.get("topic_cluster"))
        return cls(
            id=row["id"],
            embedding=embedding,
            note_ids=note_ids,
            consecutive=row.get("consecutive_agent_sessions") or 0,
            last_organic_session_id=row.get("last_organic_session_id"),
            last_seen_session_id=row.get("last_seen_session_id"),
            flagged=bool(row.get("flagged_for_decay")),
        )


class AgentTopicTracker:
    """Flags topics the agent keeps raising that the user never picks up.

    A topic mentioned by the agent for ``ANTISYC_AGENT_TOPIC_DECAY_SESSIONS``
    consecutive sessions without an organic user mention is flagged, and its
    notes are halved in the composite score. Any organic mention clears the
    counter — the user re-engaging is proof the topic was theirs after all.
    """

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with a SQLiteStore reference."""
        self._db = db

    async def track_session(
        self,
        peer_id: str,
        session_id: str | None,
        organic_topics: list,
        agent_topics: list,
    ) -> None:
        """Fold one session's topics into the tracker.

        `organic_topics` are topic embeddings from user-originated notes,
        `agent_topics` from agent-originated context. Either may hold plain
        384-dim vectors or :class:`Topic` objects carrying the note IDs behind
        them. Topics match tracked rows by cosine above
        ``ANTISYC_CLUSTER_SIMILARITY``; unmatched agent topics start a new row.

        Counters move per session, not per call: repeating a session_id will not
        increment a topic twice.
        """
        organic = [_as_topic(t) for t in organic_topics or []]
        agents = [_as_topic(t) for t in agent_topics or []]
        if not organic and not agents:
            return

        rows = await self._db.get_agent_topics(peer_id)
        tracked = [_TrackedTopic.from_row(row) for row in rows]
        organic_units = [_unit(t.embedding) for t in organic]
        handled: set[str] = set()

        for topic in agents:
            unit = _unit(topic.embedding)
            is_organic = any(
                float(np.dot(unit, other)) > ANTISYC_CLUSTER_SIMILARITY
                for other in organic_units
            )
            match = _best_match(unit, tracked)
            if match is None:
                tracked.append(
                    await self._create(peer_id, session_id, topic, is_organic)
                )
                continue
            handled.add(match.id)
            await self._advance(match, session_id, topic.note_ids, is_organic)

        # A topic the user raised on their own clears its counter even in a
        # session where the agent stayed quiet about it.
        for topic in organic:
            match = _best_match(_unit(topic.embedding), tracked)
            if match is None or match.id in handled:
                continue
            handled.add(match.id)
            await self._advance(match, session_id, topic.note_ids, organic=True)

    async def get_flagged_notes(self, peer_id: str) -> list[str]:
        """Return note IDs belonging to topics flagged for decay.

        Only notes whose IDs were supplied to :meth:`track_session` can be
        named; a tracker fed bare vectors flags topics but returns no notes.
        """
        rows = await self._db.get_flagged_agent_topics(peer_id)
        note_ids: list[str] = []
        for row in rows:
            note_ids.extend(_decode_cluster(row.get("topic_cluster"))[1])
        return list(dict.fromkeys(note_ids))

    # ── Internals ───────────────────────────────────────────────────

    async def _create(
        self,
        peer_id: str,
        session_id: str | None,
        topic: Topic,
        organic: bool,
    ) -> _TrackedTopic:
        """Start tracking a topic seen for the first time."""
        consecutive = 0 if organic else 1
        row = await self._db.create_agent_topic(
            peer_id=peer_id,
            topic_cluster=_encode_cluster(topic.embedding, topic.note_ids),
            consecutive_agent_sessions=consecutive,
            last_organic_session_id=session_id if organic else None,
            last_seen_session_id=session_id,
            flagged_for_decay=consecutive >= ANTISYC_AGENT_TOPIC_DECAY_SESSIONS,
        )
        logger.debug("Tracking new agent topic %s for peer %s", row["id"], peer_id)
        return _TrackedTopic.from_row(row)

    async def _advance(
        self,
        match: _TrackedTopic,
        session_id: str | None,
        note_ids: list[str],
        organic: bool,
    ) -> None:
        """Move a tracked topic one session forward, resetting on organic mention."""
        merged_notes = list(dict.fromkeys([*match.note_ids, *note_ids]))

        if organic:
            consecutive = 0
            flagged = False
            last_organic = session_id
        else:
            # Count sessions, not calls — a repeated session_id must not double up.
            is_new_session = match.last_seen_session_id != session_id
            consecutive = match.consecutive + 1 if is_new_session else match.consecutive
            flagged = consecutive >= ANTISYC_AGENT_TOPIC_DECAY_SESSIONS
            last_organic = match.last_organic_session_id

        await self._db.update_agent_topic(
            match.id,
            topic_cluster=_encode_cluster(match.embedding, merged_notes),
            consecutive_agent_sessions=consecutive,
            last_organic_session_id=last_organic,
            last_seen_session_id=session_id,
            flagged_for_decay=flagged,
        )

        # Keep the in-memory snapshot in step so later topics in the same
        # session match against current state.
        match.note_ids = merged_notes
        match.consecutive = consecutive
        match.flagged = flagged
        match.last_organic_session_id = last_organic
        match.last_seen_session_id = session_id

        if flagged:
            logger.info(
                "Topic %s flagged for decay after %d agent-only sessions",
                match.id, consecutive,
            )


# ── Module helpers ──────────────────────────────────────────────────


def _as_topic(value: object) -> Topic:
    """Coerce a bare embedding vector or a Topic into a Topic."""
    if isinstance(value, Topic):
        return value
    return Topic(embedding=list(value))  # type: ignore[arg-type]


def _best_match(unit: np.ndarray, tracked: list[_TrackedTopic]) -> _TrackedTopic | None:
    """Return the tracked topic closest to `unit` above the cluster threshold."""
    best: _TrackedTopic | None = None
    best_similarity = ANTISYC_CLUSTER_SIMILARITY
    for candidate in tracked:
        if not candidate.embedding:
            continue
        similarity = float(np.dot(unit, _unit(candidate.embedding)))
        if similarity > best_similarity:
            best_similarity = similarity
            best = candidate
    return best


def _encode_cluster(embedding: list[float], note_ids: list[str]) -> str:
    """Serialize a topic's representative vector and its notes into topic_cluster."""
    return json.dumps({"embedding": list(embedding), "note_ids": list(note_ids)})


def _decode_cluster(raw: object) -> tuple[list[float], list[str]]:
    """Parse a topic_cluster value into (embedding, note_ids).

    Returns empty lists for anything unparseable, so a hand-written or legacy
    plain-text row degrades to "tracked but unmatchable" instead of raising.
    """
    if not isinstance(raw, str):
        return [], []
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return [], []
    if not isinstance(payload, dict):
        return [], []

    embedding = payload.get("embedding")
    note_ids = payload.get("note_ids")
    return (
        [float(x) for x in embedding] if isinstance(embedding, list) else [],
        [str(n) for n in note_ids] if isinstance(note_ids, list) else [],
    )


def _unit(vector: list[float]) -> np.ndarray:
    """Return the L2-normalized form of a vector (zero vectors pass through)."""
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    return array / norm if norm > 0 else array
