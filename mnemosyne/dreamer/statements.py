"""Standing facts, rules and patterns that the Dreamer draws from what the user said.

A search for "help me plan dinner" never finds "ugh, shrimp made my throat close up
again". So a model writes down what the user's words mean and when that matters. It
writes freely, which is why nothing here is stored before verify.py and a second call
have checked it. No quote is ever changed.
"""

import asyncio
import logging
import sqlite3
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import numpy as np

from mnemosyne.config import (
    DEFAULT_CONFIDENCE_INFERENCE,
    DURABILITY_CONTEXTUAL,
    DURABILITY_PERMANENT,
    LIMIT_KINDS,
    NOTE_TYPE_INFERENCE,
    PROFILE_LIMIT_SECTIONS,
    PROVENANCE_INFERRED,
    STATEMENT_FACT,
    STATEMENT_GROUP_NOTES,
    STATEMENT_KNOWN_SHOWN,
    STATEMENT_NEIGHBOR_SIMILARITY,
    STATEMENT_NEW_NOTES,
    STATEMENT_PATTERN,
    STATEMENT_REPLY_CHARS,
    STATEMENT_WHEN_MAX_CHARS,
    TRUST_AGENT,
    TRUST_USER,
    VERIFY_QUOTES_SHOWN,
    VERIFY_SIMILAR_SHOWN,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.verify import (
    USER_CORRECTED,
    Claim,
    EvidenceChecker,
    accept,
    card_section,
    evidence_quote,
    limit_kind,
    words_gone,
)
from mnemosyne.models import Evidence, Message, NewNote, Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.retrieval.render import add_sources, note_fields, unscored
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.clear import content_words, numbers
from mnemosyne.utils.text import hide_forgotten, shorten, wording
from mnemosyne.utils.unclear import leaves_open
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import note_vectors
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

_OUTDATED_MARK = "[words that no longer hold]"


@dataclass
class Group:
    """The notes of one request, by the numbers it gives them."""

    notes: dict[int, Note]
    new: set[str]                # IDs of those that wait for the Dreamer
    shown: list[dict]            # the notes as the model sees them
    statements: dict[str, Note]  # existing statements by their label, such as "S1"
    refused: list[dict[str, str]] = field(default_factory=list)


@dataclass
class StatementCounts:
    """What came of the claims of one round."""

    stored: int = 0
    refused: int = 0
    unanswered: set[str] = field(default_factory=set)  # notes whose claims got no verdict


class StatementMaker:
    """Asks for statements, checks them and stores what stands."""

    def __init__(
        self, db: SQLiteStore, embedder: Embedder, zvec: ZvecStore, note_writer: NoteWriter
    ) -> None:
        """Initialize with the stores and the writer for what is accepted."""
        self._db = db
        self._embedder = embedder
        self._zvec = zvec
        self._writer = note_writer
        self._checker = EvidenceChecker(db)
        self._erasures = db.erasures

    def begin(self) -> None:
        """Note what the store holds now. If something is forgotten later, nothing that a
        model wrote before that is stored, because it may have read it.
        """
        self._erasures = self._db.erasures

    # ── Groups ──────────────────────────────────────────────────────

    async def groups(
        self, peer_id: str, notes: list[Note], cycle: Collection[str],
        refused: Iterable[Claim] = (),
    ) -> list[Group]:
        """Put each of the given notes in one group, with the known notes most like it.

        A day's notes rarely hold a pattern on their own, so the known ones come from
        the whole store. Left out are notes that wait for a later cycle: nobody has
        compared them yet, and they may be outdated. `cycle` holds the IDs of this one.
        """
        known = {
            n.id: n for n in await self._db.get_canonical_notes(peer_id)
            if n.trust == TRUST_USER and (n.dreamed_at is not None or n.id in cycle)
        }
        gone: dict[str, list[str]] = {}
        for note_id, replacement in (await self._db.get_replacements(list(known))).items():
            words = None if replacement.is_whole else words_gone(
                known[note_id], [part.quote for part in replacement.parts]
            )
            if words is None:
                del known[note_id]
            else:
                gone[note_id] = words
        waiting = [n for n in notes if n.id in known]
        if not waiting:
            return []

        ids = list(known)
        vectors = await asyncio.to_thread(
            note_vectors, list(known.values()), self._embedder, self._zvec
        )
        matrix = np.array([vectors[i] for i in ids])
        row = {note_id: n for n, note_id in enumerate(ids)}
        statements = await self._db.get_statements(peer_id)
        resting = await self._db.get_evidence([s.id for s in statements])
        statements = [s for s in statements if not _is_outgrown(s, resting.get(s.id, []))]
        statement_vectors = await asyncio.to_thread(
            note_vectors, statements, self._embedder, self._zvec
        )

        found = []
        for new in _pack(waiting, matrix, row):
            likeness = (matrix @ matrix[[row[i] for i in new]].T).max(axis=1)
            nearest = [ids[n] for n in np.argsort(-likeness, kind="stable")
                       if likeness[n] >= STATEMENT_NEIGHBOR_SIMILARITY and ids[n] not in new]
            members = new + nearest[:STATEMENT_GROUP_NOTES - len(new)]

            def _closeness(statement: Note) -> tuple[bool, float]:
                """Statements on these notes first, then those most like the new ones."""
                roots = {e.note.canonical_note_id or e.note.id for e in resting.get(statement.id, ())}
                vector = np.array(statement_vectors[statement.id])
                return bool(roots & set(members)), float((matrix[[row[i] for i in new]] @ vector).max())

            shown = sorted(statements, key=_closeness, reverse=True)[:STATEMENT_KNOWN_SHOWN]
            found.append(await self._group(
                [known[i] for i in members], set(new), gone, shown,
                [c for c in refused if {i for i, _ in c.cited} & set(new)],
            ))
        logger.info("Put %d notes into %d groups", len(waiting), len(found))
        return found

    async def _group(
        self, members: list[Note], new: set[str], gone: dict[str, list[str]],
        statements: list[Note], refused: list[Claim],
    ) -> Group:
        """Describe a group for the model, oldest note first."""
        members = sorted(members, key=lambda n: (n.created_at, n.id))
        number = {note.id: n for n, note in enumerate(members, start=1)}
        against: dict[str, list[int]] = {}
        for a, b in await self._db.get_conflicts(list(number)):
            against.setdefault(a, []).append(number[b])
        described = await self._describe(members, gone)
        shown = []
        talks: dict[str, int] = {}
        for note in members:
            entry = {"n": number[note.id], "new": note.id in new, **described[note.id]}
            if note.id not in new:
                # The model would quote from it what belongs to a note of another group.
                entry.pop("passage", None)
            if note.session_id is not None:
                entry["talk"] = talks.setdefault(note.session_id, len(talks) + 1)
            if note.id in against:
                entry["conflicts_with"] = sorted(set(against[note.id]))
            shown.append(entry)
        return Group(
            notes={number[n.id]: n for n in members}, new=new, shown=shown,
            statements={f"S{i}": s for i, s in enumerate(statements, start=1)},
            refused=[{"content": c.content, "why": c.refused or ""} for c in refused],
        )

    async def _describe(self, notes: list[Note], gone: dict[str, list[str]]) -> dict[str, dict]:
        """Return each note as both prompts show it, with the answer it got."""
        described = {}
        for result in await add_sources(self._db, [unscored(n) for n in notes]):
            note, fields = result.note, dict(note_fields(result))
            if note.source_message_id is not None:
                message = await self._db.get_message(note.source_message_id)
                if "passage" in fields:
                    fields["passage"] = await self._passage(note, message)
                if reply := await self._db.get_reply(message):
                    fields["assistant_replied"] = shorten(reply.content, STATEMENT_REPLY_CHARS)
            if gone.get(note.id):
                fields["gone"] = gone[note.id]
            described[note.id] = fields
        return described

    async def _passage(self, note: Note, message: Message) -> str:
        """Return a note's passage without words that were corrected or replaced since.

        Nothing is changed but what the model is shown. It would conclude the same again.
        """
        others = [
            n for n in await self._db.get_notes_from_message(message.id)
            if n.id != note.id and n.source_start is not None
        ]
        replaced = await self._db.get_replacements([n.id for n in others])
        text = message.content[note.passage_start:note.passage_end]
        own = (note.source_start - note.passage_start, note.source_end - note.passage_start)
        # From the end, so that the places further left stay right.
        for other in sorted(others, key=lambda n: n.source_start, reverse=True):
            is_outdated = other.is_invalidated and other.invalidated_by is not None or (
                other.id in replaced and replaced[other.id].is_whole
            )
            start = max(other.source_start, note.passage_start) - note.passage_start
            end = min(other.source_end, note.passage_end) - note.passage_start
            if is_outdated and start < end and (end <= own[0] or own[1] <= start):
                text = f"{text[:start]}{_OUTDATED_MARK}{text[end:]}"
        return hide_forgotten(text)

    def passed_over(self, group: Group, reply: dict | None) -> list[dict]:
        """Return the new notes, as shown, that a reply draws nothing from."""
        claims = read_statements(reply, group)
        if claims is None:
            return []
        used = {note_id for claim in claims for note_id, _ in claim.cited}
        return [
            entry for entry in group.shown
            if entry["new"] and group.notes[entry["n"]].id not in used
        ]

    # ── What the model wrote ────────────────────────────────────────

    async def check(self, peer_id: str, groups: list[Group], replies: list[dict | None]) -> list[Claim]:
        """Return everything the replies claim, with its evidence or why it was refused.

        Two groups can reach the same statement in the same words. Their evidence is put
        together then. One that exists already only gets more evidence.
        """
        claims: list[Claim] = []
        for group, reply in zip(groups, replies):
            offered = {note.id: note for note in group.notes.values()}
            for claim in read_statements(reply, group) or []:
                await self._checker.check(claim, peer_id, offered)
                claims.append(claim)

        existing = {wording(s.content): s for s in await self._db.get_statements(peer_id)}
        corrected = {wording(s.content): at for s, at in
                     await self._db.get_corrected_statements(peer_id)}
        first: dict[str, Claim] = {}
        pooled = []
        for claim in claims:
            words = wording(claim.content)
            if claim.refused is None and claim.adds_to is None:
                if words in corrected and not _is_newer(claim, corrected[words]):
                    claim.refused = USER_CORRECTED
                elif words in first:
                    have = {e.note.id for e in first[words].evidence}
                    first[words].evidence += [e for e in claim.evidence if e.note.id not in have]
                    continue
                elif words in existing:
                    claim.adds_to, claim.replaces = existing[words], None
                else:
                    first[words] = claim
            pooled.append(claim)
        for claim in pooled:
            if claim.refused is not None:
                logger.debug("Refused %r: %s", claim.content, claim.refused)
        # The widest first: one that says less can then be added to it.
        return sorted(pooled, key=lambda c: (len(c.evidence), len(c.content)), reverse=True)

    async def questions(self, peer_id: str, claims: list[Claim]) -> list[dict]:
        """Return what the second call sees of each claim: its words, quotes and rivals.

        It never sees why the first model wrote it, nor the other notes. Similar
        statements are picked by likeness, and the model says whether one is the same.
        """
        for claim in claims:
            claim.similar = {}
        statements = await self._db.get_statements(peer_id)
        resting = await self._db.get_evidence([s.id for s in statements])
        statements = [s for s in statements if not _is_outgrown(s, resting.get(s.id, []))]
        statements += [s for s, _ in await self._db.get_corrected_statements(peer_id)]
        fresh = [c for c in claims if c.adds_to is None]
        rivals: list[Note | Claim] = [*statements, *fresh]
        labels = [
            *(f"S{n}" for n in range(1, len(statements) + 1)),
            *(f"C{n}" for n in range(1, len(fresh) + 1)),
        ]
        vectors = await asyncio.to_thread(self._vectors_of, statements, fresh)
        place = {id(rival): n for n, rival in enumerate(rivals)}

        notes = {e.note.id: e.note for c in claims for e in c.evidence}
        gone = {
            i: [p.quote for p in r.parts if p.quote]
            for i, r in (await self._db.get_replacements(list(notes))).items()
        }
        described = await self._describe(list(notes.values()), gone)
        items = []
        for claim in claims:
            newest = sorted(claim.evidence, key=lambda e: e.note.created_at, reverse=True)
            quotes = []
            for evidence in reversed(newest[:VERIFY_QUOTES_SHOWN]):
                quote = dict(described[evidence.note.id])
                replied = quote.get("assistant_replied", "")
                if evidence.disputed_by and evidence.disputed_by not in replied:
                    quote["assistant_replied"] = f"{replied}\n{evidence.disputed_by}".strip()
                quotes.append(quote)
            item: dict = {"kind": claim.kind, "statement": claim.content, "quotes": quotes}
            if claim.replaces is not None:
                item["replaces"] = claim.replaces.content
            if claim.adds_to is None:
                me = place[id(claim)]
                # Only what comes before it, so that two claims never point at each other.
                likeness = vectors[:me] @ vectors[me]
                for n in np.argsort(-likeness, kind="stable")[:VERIFY_SIMILAR_SHOWN]:
                    rival = rivals[n]
                    is_replaced = (
                        claim.replaces is not None and isinstance(rival, Note)
                        and rival.id == claim.replaces.id
                    )
                    if likeness[n] >= STATEMENT_NEIGHBOR_SIMILARITY and not is_replaced:
                        claim.similar[labels[n]] = rival
                if claim.similar:
                    item["similar"] = [
                        {"id": label, "statement": rival.content}
                        for label, rival in claim.similar.items()
                    ]
            items.append(item)
        return items

    def _vectors_of(self, statements: list[Note], claims: list[Claim]) -> np.ndarray:
        """Return the vectors of statements and then of claims. Synchronous."""
        known = note_vectors(statements, self._embedder, self._zvec)
        new = self._embedder.embed_documents([c.content for c in claims]) if claims else []
        return np.array([*(known[s.id] for s in statements), *new])

    # ── Storing ─────────────────────────────────────────────────────

    async def process_statements(
        self, peer_id: str, claims: list[Claim], verdicts: list[dict | None]
    ) -> StatementCounts:
        """Store what the second call let through, and say in `refused` why the rest is not.

        Args:
            peer_id: Whose statements they are.
            claims: The claims asked about, in that order.
            verdicts: One per claim, None where the call gave no answer.
        """
        counts = StatementCounts()
        corrected = {s.id: at for s, at in await self._db.get_corrected_statements(peer_id)}
        for claim, verdict in zip(claims, verdicts, strict=True):
            if verdict is None:
                claim.refused = "the check gave no answer"
                counts.unanswered |= {e.note.id for e in claim.evidence}
                continue
            claim.refused = accept(claim, verdict)
            target = claim.adds_to or self._same_as(claim, verdict)
            if claim.refused is None and target is not None and target.id in corrected:
                if _is_newer(claim, corrected[target.id]):
                    target = None  # the user said it again after correcting it
                else:
                    claim.refused = USER_CORRECTED
            if claim.refused is None:
                try:
                    section, limit = card_section(claim, verdict), limit_kind(claim, verdict)
                    if target is not None:
                        claim.stored = await self._add_evidence(target, claim, section, limit)
                    else:
                        claim.stored = await self._create(
                            peer_id, claim, section, limit,
                            retires=verdict.get("keeps") is True,
                        )
                except _Outdated:
                    claim.refused = "a note behind it changed meanwhile"
                    counts.unanswered |= {e.note.id for e in claim.evidence}
                    continue
                except Exception:
                    logger.warning("Could not store a statement", exc_info=True)
                    claim.refused = "it could not be stored"
                    counts.unanswered |= {e.note.id for e in claim.evidence}
                    continue
                counts.stored += target is None
            if claim.refused is not None:
                counts.refused += 1
                logger.debug("Refused %r: %s", claim.content, claim.refused)
        logger.info("Statements: %d stored, %d refused", counts.stored, counts.refused)
        return counts

    @staticmethod
    def _same_as(claim: Claim, verdict: dict) -> Note | None:
        """Return the statement that already says this, if the model names one.

        An earlier claim that was refused itself is none. Neither is one with other
        numbers, whatever the model says. One that leaves numbers out says less, not else.
        """
        rival = claim.similar.get(str(verdict.get("same_as")))
        if rival is None:
            return None
        ours, theirs = numbers(claim.content), numbers(rival.content)
        if not (ours <= theirs or theirs <= ours):
            return None
        return rival.stored if isinstance(rival, Claim) else rival

    async def _still_stands(self, claim: Claim) -> None:
        """Make sure that no evidence fell while the second call ran. Batches take hours.

        Raises:
            _Outdated: If a note was corrected or its words were replaced, or if the user
                had something forgotten.
        """
        if self._db.erasures != self._erasures:
            raise _Outdated
        ids = [e.note.id for e in claim.evidence]
        fresh = await self._db.get_notes_by_ids(ids)
        replaced = await self._db.get_replacements(ids)
        for evidence in claim.evidence:
            note = fresh.get(evidence.note.id)
            if note is None or note.is_invalidated or note.reading != evidence.note.reading:
                raise _Outdated
            if note.id in replaced:
                gone = words_gone(note, [p.quote for p in replaced[note.id].parts])
                if (
                    replaced[note.id].is_whole or gone is None
                    or evidence_quote(note.content, evidence.quote, gone) is None
                ):
                    raise _Outdated

    async def _create(
        self, peer_id: str, claim: Claim, section: str | None, limit: str | None,
        retires: bool,
    ) -> Note:
        """Store a new statement with its evidence, or neither."""
        old = claim.replaces
        tags = [limit] if limit else []
        async with self._db.transaction():
            await self._still_stands(claim)
            if old is not None and old.card_section in PROFILE_LIMIT_SECTIONS and retires:
                # A limit does not lose its place by growing.
                section, tags = old.card_section, tags or old.tags
            is_pattern = claim.kind == STATEMENT_PATTERN
            note, = await self._writer.store(peer_id, [NewNote(
                content=claim.content,
                context_description=claim.when,
                keywords=claim.keywords,
                tags=tags,
                note_type=NOTE_TYPE_INFERENCE,
                statement_kind=claim.kind,
                card_section=section,
                provenance=PROVENANCE_INFERRED,
                trust=TRUST_AGENT,
                durability=DURABILITY_CONTEXTUAL if is_pattern else DURABILITY_PERMANENT,
                emotional_weight=max(e.note.emotional_weight for e in claim.evidence),
                confidence=DEFAULT_CONFIDENCE_INFERENCE,
                is_buffered=False,
            )], created_at=max(e.note.created_at for e in claim.evidence))
            await self._link(note, claim.evidence)
            if old is not None and retires:
                await self._db.update_note(old.id, is_invalidated=True)
            await self._retire_outgrown(note, section, claim.evidence)
        await self._writer.index([note])
        return note

    async def _add_evidence(
        self, target: Note, claim: Claim, section: str | None, limit: str | None
    ) -> Note:
        """Let an existing statement rest on more."""
        async with self._db.transaction():
            await self._still_stands(claim)
            live = await self._db.get_note(target.id)
            if live is None or live.is_invalidated:
                raise _Outdated
            await self._link(live, claim.evidence)
            if section in PROFILE_LIMIT_SECTIONS and live.card_section not in PROFILE_LIMIT_SECTIONS:
                await self._db.update_note(live.id, card_section=section, tags=[limit])
            await self._retire_outgrown(live, section or live.card_section, claim.evidence)
        return target

    async def _retire_outgrown(
        self, new: Note, section: str | None, evidence: list[Evidence]
    ) -> None:
        """Take back "Either prawns or walnuts ..." once a limit says which it was.

        Not before: until then the open one is all that warns of either.
        """
        if section not in PROFILE_LIMIT_SECTIONS:
            return
        settled = [
            e for e in evidence for w in e.note.unclear
            if w.answer is not None and content_words(w.answer) & content_words(new.content)
        ]
        for item in settled:
            for old in await self._db.get_statements_on(item.note.id):
                if old.id != new.id and not old.is_invalidated and _is_outgrown(old, [item]):
                    await self._db.update_note(old.id, is_invalidated=True)
                    logger.info("Statement %s is settled by %s", old.id, new.id)

    async def _link(self, statement: Note, evidence: list[Evidence]) -> None:
        """Tie a statement to its quotes, and date and weigh it by all it rests on."""
        for item in evidence:
            try:
                await self._db.create_link(
                    statement.id, item.note.id, "derived_from", strength=1.0,
                    metadata={"quote": item.quote, "disputed_by": item.disputed_by},
                )
            except sqlite3.IntegrityError:
                logger.debug("Statement %s already rests on %s", statement.id, item.note.id)
        behind = (await self._db.get_evidence([statement.id])).get(statement.id, [])
        occasions = await self._db.count_occasions(
            [e.note.canonical_note_id or e.note.id for e in behind]
        )
        weight = max(e.note.emotional_weight for e in behind)
        await self._db.update_note(
            statement.id,
            created_at=max(e.note.created_at for e in behind),
            evidence_count=len(behind),
            emotional_weight=weight,
            importance=compute_importance(weight, occasions),
        )


class _Outdated(Exception):
    """The evidence for a statement changed before it could be stored."""


# ── Helpers ─────────────────────────────────────────────────────────


def _pack(waiting: list[Note], matrix: np.ndarray, row: dict[str, int]) -> list[list[str]]:
    """Divide the waiting notes, oldest first, so that similar ones come together.

    Those of one conversation go first, as far as they fit: what somebody argues there in
    ten messages is one view. The notes of one message always stay together. They stand in
    each other's passages, and a model quotes what it sees there, which counts only if that
    note is in the request.
    """
    talk = {note.id: note.session_id for note in waiting}
    messages: dict[str, list[str]] = {}
    for note in waiting:
        messages.setdefault(note.source_message_id or note.id, []).append(note.id)
    size = STATEMENT_NEW_NOTES
    left = [ids[i:i + size] for ids in messages.values() for i in range(0, len(ids), size)]
    packed = []
    while left:
        group: list[str] = []
        while seed := next((u for u in left if len(group) + len(u) <= size), None):
            left.remove(seed)
            group += seed
            likeness = {
                unit[0]: float((matrix[[row[i] for i in unit]] @ matrix[[row[i] for i in seed]].T).max())
                for unit in left
            }
            def _is_same_talk(unit: list[str]) -> bool:
                return talk[unit[0]] is not None and talk[unit[0]] == talk[seed[0]]

            for unit in sorted(
                left, key=lambda u: (_is_same_talk(u), likeness[u[0]]), reverse=True
            ):
                if not _is_same_talk(unit) and likeness[unit[0]] < STATEMENT_NEIGHBOR_SIMILARITY:
                    break
                if len(group) + len(unit) <= size:
                    left.remove(unit)
                    group += unit
        packed.append(group)
    return packed


def _is_outgrown(statement: Note, evidence: list[Evidence]) -> bool:
    """Whether a statement still leaves open what the user has settled since."""
    return any(
        w.answer is not None and leaves_open(statement.content, w)
        for e in evidence for w in e.note.unclear
    )


def _is_newer(claim: Claim, corrected_at: str) -> bool:
    """Whether the user said something for a claim after they corrected it."""
    return any(e.note.created_at > corrected_at for e in claim.evidence)


def _text(value: object) -> str | None:
    """Return a model's value if it is text with something in it."""
    return " ".join(value.split()) or None if isinstance(value, str) else None


def _cited(value: object, group: Group) -> list[tuple[str, str]]:
    """Return the notes and quotes of an evidence list. An invented number stays unknown."""
    found = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, dict) and isinstance(item.get("quote"), str):
            try:
                note = group.notes.get(int(item.get("n")))
            except (TypeError, ValueError):
                note = None
            found.append((note.id if note else f"#{item.get('n')}", item["quote"]))
    return found


def read_missed(reply: object, group: Group, asked: list[dict]) -> list[Claim] | None:
    """Return the limits found in notes that were passed over, or None for nonsense.

    Each comes as a refused claim that holds the user's own words, so that the second try
    shows the first model what it left out. That one may still say that there is nothing.
    """
    if not isinstance(reply, dict) or not isinstance(reply.get("notes"), list):
        return None
    numbers_asked, found = {entry["n"] for entry in asked}, {}
    for entry in reply["notes"]:
        if not isinstance(entry, dict) or entry.get("limit") not in LIMIT_KINDS:
            continue
        if entry.get("n") not in numbers_asked:
            continue
        note, why = group.notes[entry["n"]], _text(entry.get("why"))
        found[note.id] = Claim(
            kind=STATEMENT_FACT, content=note.content, limit=entry["limit"],
            cited=[(note.id, note.content)],
            refused=f'no statement was written, but this may be a limit ("{entry["limit"]}")'
                    + (f": {why}" if why else ""),
        )
    return list(found.values())


def read_statements(reply: object, group: Group) -> list[Claim] | None:
    """Return the claims of a reply, or None if it is no answer at all."""
    if not isinstance(reply, dict) or not isinstance(reply.get("statements"), list):
        return None
    claims = []
    for entry in reply["statements"]:
        if not isinstance(entry, dict):
            continue
        keywords = entry.get("keywords")
        kind, limit = str(entry.get("kind")), entry.get("limit")
        if kind in LIMIT_KINDS:  # a model writes "promise" in either place
            kind, limit = STATEMENT_FACT, limit or kind
        claims.append(Claim(
            kind=kind,
            content=_text(entry.get("content")) or "",
            about=_text(entry.get("about")) or "",
            when=(_text(entry.get("when")) or "")[:STATEMENT_WHEN_MAX_CHARS] or None,
            section=_text(entry.get("section")),
            limit=limit if limit in LIMIT_KINDS else None,
            keywords=[k for k in keywords if isinstance(k, str)][:5]
            if isinstance(keywords, list) else [],
            cited=_cited(entry.get("evidence"), group),
            disputed_by=_text(entry.get("disputed_by")),
            replaces=group.statements.get(str(entry.get("replaces"))),
        ))
    supported = reply.get("supported")
    for entry in supported if isinstance(supported, list) else []:
        known = group.statements.get(str(entry.get("id"))) if isinstance(entry, dict) else None
        if known is not None:
            claims.append(Claim(
                kind=known.statement_kind, content=known.content, section=known.card_section,
                cited=_cited(entry.get("evidence"), group), adds_to=known,
            ))
    return claims
