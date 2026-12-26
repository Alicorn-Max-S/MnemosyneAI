"""Finds the pairs of notes that may repeat, replace or contradict each other.

Similarity picks what to compare and decides nothing: "my rent is $900" is as close
to "my rent is $1400" as to a copy of itself. A model answers for each pair, and
DreamerProcessor.process_relations() checks and applies what it says.
"""

import asyncio
import logging
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

from mnemosyne.config import (
    RELATION_MAX_NEIGHBORS,
    RELATION_MAX_RECENT,
    RELATION_PRECEDING_MESSAGES,
    RELATION_SAID_BEFORE_CHARS,
    RELATION_SIMILARITY_FLOOR,
    TRUST_AGENT,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Note
from mnemosyne.retrieval.render import add_sources, note_fields, unscored
from mnemosyne.utils.order import said_before
from mnemosyne.utils.quotes import opens_like_a_correction
from mnemosyne.utils.text import hide_forgotten, shorten
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import note_vectors, search_live_notes
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

RELATION_SAME = "same"
RELATION_UPDATE = "update"
RELATION_CONFLICT = "conflict"
RELATION_SEPARATE = "separate"
# The model's word for what people have more than one of: jobs, cars, tests, tastes.
KIND_SEVERAL = "several"
# And for what cannot change, such as where somebody was born.
KIND_FIXED = "fixed"
RELATIONS = (RELATION_SAME, RELATION_UPDATE, RELATION_CONFLICT, RELATION_SEPARATE)


@dataclass
class Pair:
    """Two notes to compare. Each is the latest copy of what it says."""

    older: Note
    newer: Note
    in_order: bool = True  # False if nothing tells which was said first
    # How each is shown to the model.
    older_text: dict[str, str] = field(default_factory=dict)
    newer_text: dict[str, str] = field(default_factory=dict)

    @property
    def roots(self) -> tuple[str, str]:
        """The IDs of the canonical notes, older first."""
        return root_id(self.older), root_id(self.newer)


def root_id(note: Note) -> str:
    """Return the ID of the note that stands for this one and its copies."""
    return note.canonical_note_id or note.id


def points_back(note: Note) -> bool:
    """Whether a note opens like "no, it's $1400", which means nothing by itself."""
    return opens_like_a_correction(note.content)


def may_relate(older: Note, newer: Note, in_order: bool = True) -> bool:
    """Whether any answer about two notes could have an effect.

    What an agent wrote replaces, contradicts or repeats nothing the user said. The
    user can replace what an agent wrote.
    """
    return older.trust == newer.trust or (in_order and older.trust == TRUST_AGENT)


class RelationFinder:
    """Picks the pairs that are worth asking about."""

    def __init__(self, db: SQLiteStore, embedder: Embedder, zvec: ZvecStore) -> None:
        """Initialize with the stores."""
        self._db = db
        self._embedder = embedder
        self._zvec = zvec

    async def find_pairs(self, notes: list[Note]) -> list[Pair]:
        """Return the pairs to ask about for the notes of one cycle, each pair once.

        A note is paired with those most like it, among notes of this cycle and of
        earlier ones, and with those said around it. A short correction ("no, it's
        $1400") does not look like what it corrects.
        """
        if not notes:
            return []
        peer_id, cycle = notes[0].peer_id, {note.id for note in notes}
        known = [
            n for n in await self._db.get_canonical_notes(peer_id)
            if n.dreamed_at is not None or n.id in cycle
        ]
        replaced = await self._db.get_replacements([n.id for n in known])
        eligible = {n.id for n in known if n.id not in replaced or not replaced[n.id].is_whole}
        notes = [note for note in notes if note.id in eligible]
        vectors = await asyncio.to_thread(note_vectors, notes, self._embedder, self._zvec)

        wanted: dict[frozenset[str], None] = {}
        around: set[frozenset[str]] = set()
        for note in notes:
            others = eligible - {note.id}
            similar = await self._similar(note, vectors[note.id], others)
            recent = await self._recent(note, vectors[note.id], others - set(similar))
            recent += await self._behind_corrected(note, others - {*similar, *recent})
            for other in similar + recent:
                key = frozenset((note.id, other))
                wanted[key] = None
                if other in recent:
                    around.add(key)

        pairs = await self._build([tuple(key) for key in wanted], around)
        logger.info("Found %d pairs to compare for %d notes", len(pairs), len(notes))
        return pairs

    async def _similar(self, note: Note, vector: list[float], others: set[str]) -> list[str]:
        """Return the canonical notes whose text is most like this one's."""
        found = await search_live_notes(
            self._db, self._zvec, vector, note.peer_id,
            RELATION_MAX_NEIGHBORS * 3,  # copies of one note share a place below
            text_only=True, keep=lambda n: root_id(n) in others,
            min_score=RELATION_SIMILARITY_FLOOR,
        )
        return list(dict.fromkeys(root_id(n) for n, _ in found))[:RELATION_MAX_NEIGHBORS]

    async def _recent(self, note: Note, vector: list[float], others: set[str]) -> list[str]:
        """Return the canonical notes most like this one from around its message.

        That is the message itself, the one it answers and the user's few before it.
        There is no floor, only a limit, because one long message can hold dozens.
        """
        if note.source_message_id is None:
            return []
        message = await self._db.get_message(note.source_message_id)
        before = await self._db.get_messages_before(
            message, RELATION_PRECEDING_MESSAGES, role="user"
        )
        message_ids = dict.fromkeys(
            [message.id, note.context_message_id or message.id, *(m.id for m in before)]
        )
        candidates = [
            n for message_id in message_ids
            for n in await self._db.get_notes_from_message(message_id)
            if not n.is_invalidated and root_id(n) in others
        ]
        if not candidates:
            return []
        known = await asyncio.to_thread(note_vectors, candidates, self._embedder, self._zvec)
        candidates.sort(key=lambda n: float(np.dot(known[n.id], vector)), reverse=True)
        return list(dict.fromkeys(map(root_id, candidates)))[:RELATION_MAX_RECENT]

    async def _behind_corrected(self, note: Note, others: set[str]) -> list[str]:
        """Return the notes behind a statement that this one corrects.

        The user corrected a conclusion. Whether their own words behind it still hold
        is not known yet.
        """
        if note.correction_of is None:
            return []
        behind = (await self._db.get_evidence([note.correction_of])).get(note.correction_of, [])
        return [i for i in dict.fromkeys(root_id(e.note) for e in behind) if i in others]

    async def _build(
        self, keys: list[tuple[str, str]], around: Collection[frozenset[str]] = ()
    ) -> list[Pair]:
        """Put pairs in order of time and describe them for the model."""
        groups = await self._db.get_groups(list({i for key in keys for i in key}))
        members = [n for group in groups.values() for n in group]
        places = await self._db.get_places(members)
        settled = await self._db.get_related_pairs(list(groups))
        latest = {
            root: max(group, key=lambda n: places[n.id].sort_key)
            for root, group in groups.items() if group
        }
        pairs: list[Pair] = []
        for key in keys:
            if frozenset(key) in settled or not latest.keys() >= set(key):
                continue
            older, newer = sorted(
                (latest[i] for i in key), key=lambda n: places[n.id].sort_key
            )
            in_order = said_before(places[older.id], places[newer.id]) is not None
            if may_relate(older, newer, in_order):
                pairs.append(Pair(older, newer, in_order))

        shown = {n.id: n for pair in pairs for n in (pair.older, pair.newer)}
        texts = {
            result.note.id: note_fields(result)
            for result in await add_sources(self._db, [unscored(n) for n in shown.values()])
        }
        before = {i: await self._turn_before(note) for i, note in shown.items()}
        for pair in pairs:
            pair.older_text = texts[pair.older.id]
            pair.newer_text = texts[pair.newer.id]
            if points_back(pair.older):
                pair.older_text = pair.older_text | before[pair.older.id]
            if points_back(pair.newer) or frozenset(pair.roots) in around:
                pair.newer_text = pair.newer_text | before[pair.newer.id]
        return pairs

    async def _turn_before(self, note: Note) -> dict[str, str]:
        """Return what was said just before a note, if nothing else explains it."""
        if note.clear_text or note.context_quote or note.source_message_id is None:
            return {}
        message = await self._db.get_message(note.source_message_id)
        before = await self._db.get_messages_before(message, 1)
        if not before:
            return {}
        text = shorten(hide_forgotten(before[0].content), RELATION_SAID_BEFORE_CHARS)
        return {"said_before": f"{before[0].role}: {text}"}


def read_relations(result: object) -> dict[int, dict] | None:
    """Return a reply's entries by pair number, or None if it is no answer at all.

    A pair it left out is not in it. That is no reason to ask about the others again.
    """
    entries = result.get("relations") if isinstance(result, dict) else None
    if not isinstance(entries, list):
        return None
    found: dict[int, dict] = {}
    for entry in entries:
        if isinstance(entry, dict) and entry.get("relation") in RELATIONS:
            try:
                found.setdefault(int(entry["pair"]), entry)
            except (KeyError, TypeError, ValueError):
                logger.debug("Ignoring a relation without a pair number")
    return found or None
