"""The one way a note is stored."""

import asyncio
import logging
from datetime import UTC, datetime

from mnemosyne.config import (
    NOTE_TYPE_INFERENCE,
    NOTE_TYPE_OBSERVATION,
    PROFILE_LIMIT_SECTIONS,
    TRUST_EXTERNAL,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.graph.magma import MAGMAGraph
from mnemosyne.intelligence.linker import Linker
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.models import Message, NewNote, Note, UnclearWord
from mnemosyne.utils.clear import is_pointer
from mnemosyne.utils.quotes import passage_around
from mnemosyne.utils.text import any_of, split_sentences
from mnemosyne.utils.timestamps import to_timestamp
from mnemosyne.utils.unclear import (
    bare_word,
    clean_answer,
    fill_in,
    leaves_open,
    names_rejected,
    places_of,
)
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import when_vector_id
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)


class NoteWriter:
    """Stores notes, then gives them vectors, links, ColBERT tokens and entities.

    SQLite comes first and must succeed. Each later step is best-effort, because
    the notes are already safe and can be indexed again.
    """

    def __init__(
        self,
        db: SQLiteStore,
        embedder: Embedder,
        zvec: ZvecStore,
        linker: Linker | None = None,
        colbert_reranker: ColBERTReranker | None = None,
        magma_graph: MAGMAGraph | None = None,
    ) -> None:
        """Initialize with the stores. Steps whose helper is missing are left out."""
        self._db = db
        self._embedder = embedder
        self._zvec = zvec
        self._linker = linker
        self._reranker = colbert_reranker
        self._graph = magma_graph

    async def save(
        self,
        peer_id: str,
        items: list[NewNote],
        *,
        session_id: str | None = None,
        source_message_id: str | None = None,
        created_at: str | None = None,
    ) -> list[Note]:
        """Store notes and index them. Returns them as stored.

        Raises:
            ValueError: As store() does. Nothing is stored then.
        """
        notes = await self.store(
            peer_id, items, session_id=session_id,
            source_message_id=source_message_id, created_at=created_at,
        )
        await self.index(notes)
        stored = await self._db.get_notes_by_ids([note.id for note in notes])
        return [stored.get(note.id, note) for note in notes]

    async def store(
        self,
        peer_id: str,
        items: list[NewNote],
        *,
        session_id: str | None = None,
        source_message_id: str | None = None,
        created_at: str | None = None,
    ) -> list[Note]:
        """Store all notes or none. Call index() with them afterwards.

        May run inside a caller's transaction, which index() may not. Notes from a
        message take its session, time and trust, and an observation keeps the
        passage around its words, unless the caller chose a narrower one.

        Raises:
            ValueError: If a note, its passage, its context or its event words are
                not exactly what the messages say, or if the words are external,
                which never become a note.
        """
        if source_message_id is not None:
            message = await self._db.get_message(source_message_id)
            if message is None:
                raise ValueError(f"Unknown source message {source_message_id!r}")
            session_id = session_id or message.session_id
            created_at = created_at or message.created_at
            items = [
                _with_passage(item, message).model_copy(update={"trust": message.trust})
                for item in items
            ]
            await self._check_context(peer_id, items)
        elif any(item.source_start is not None for item in items):
            raise ValueError("A source span needs a source message")
        if any(item.trust == TRUST_EXTERNAL for item in items):
            raise ValueError("External text does not become a note")
        return await self._db.create_notes(
            peer_id, items, session_id=session_id,
            source_message_id=source_message_id, created_at=created_at,
        )

    # ── What a word means ───────────────────────────────────────────

    async def settle(
        self, peer_id: str, note_id: str, word: str, answer: str,
        place: int | None = None, by: str = "agent",
    ) -> Note:
        """Store what the user says a word of a note means. See MemoryAPI.settle_word().

        The user's words stay as they are. The clear version now says what was meant, and
        everything that came of another reading is undone. An open limit that named all
        the meanings ("Either prawns or walnuts ...") stays until the Dreamer has a better
        one, because it is still true and a missing limit can hurt.

        Raises:
            ValueError: If the note, the word or the answer cannot be settled, with what to
                do instead.
        """
        async with self._db.transaction():
            note = await self._db.get_note(note_id)
            if note is None or note.peer_id != peer_id:
                raise ValueError(f"There is no memory {note_id!r} of this person")
            await self._refuse_if_settled_elsewhere(note)
            entry = _entry_for(note, word, place)
            answer, is_meaning = clean_answer(entry, answer)
            if answer == entry.answer:
                return note
            settled = entry.model_copy(update={
                "answer": answer, "settled_by": by,
                "settled_at": to_timestamp(datetime.now(UTC)),
            })
            words = [settled if w is entry else w for w in note.unclear]
            if entry not in note.unclear:
                words.append(settled)
            keep = []
            if is_meaning:
                keep = [
                    s.id for s in await self._db.get_statements_on(note.id)
                    if s.card_section in PROFILE_LIMIT_SECTIONS and leaves_open(s.content, settled)
                ][:1]
            line = "".join(
                part for a, b in split_sentences(note.context_description or "")
                if not names_rejected(part := note.context_description[a:b], words)
            )
            await self._db.settle_note(
                note.id, keep,
                unclear=words, clear_text=fill_in(note.content, words),
                keywords=[k for k in note.keywords if not names_rejected(k, words)],
                context_description=line.strip() or None,
            )
        note = await self._db.get_note(note_id)
        await self.index([note])
        logger.info("Settled a word of note %s", note_id)
        return await self._db.get_note(note_id) or note

    async def _refuse_if_settled_elsewhere(self, note: Note) -> None:
        """Say which note to settle instead of one that is outdated or a conclusion.

        Raises:
            ValueError: If this is such a note.
        """
        if note.is_invalidated:
            instead = (
                f"; memory {note.invalidated_by!r} replaced it" if note.invalidated_by else ""
            )
            raise ValueError(f"Memory {note.id!r} was corrected or withdrawn{instead}")
        if note.note_type == NOTE_TYPE_INFERENCE:
            behind = (await self._db.get_evidence([note.id])).get(note.id, [])
            ids = [e.note.id for e in behind if e.note.unclear] or [e.note.id for e in behind]
            raise ValueError(
                f"Memory {note.id!r} is a conclusion. Settle the word in what the user said: "
                f"{', '.join(ids) or 'nothing is left of it'}"
            )

    async def _check_context(self, peer_id: str, items: list[NewNote]) -> None:
        """Refuse a context quote or an outcome that is not in the message it names."""
        needed = [
            (message_id, quote) for item in items for message_id, quote in (
                (item.context_message_id, item.context_quote),
                (item.outcome_message_id, item.outcome_quote),
            ) if quote is not None
        ]
        messages = await self._db.get_messages_by_ids(list({i for i, _ in needed if i}))
        for message_id, quote in needed:
            message = messages.get(message_id)
            if message is None or message.peer_id != peer_id or quote not in message.content:
                raise ValueError("A context quote or an outcome is not in the message it names")
        if any(
            messages[i.outcome_message_id].role == "user" for i in items if i.outcome_quote is not None
        ):
            raise ValueError("An outcome has to be the assistant's words")

    async def index(self, notes: list[Note]) -> bool:
        """Do everything that follows storing. Returns whether the vectors are stored.

        Safe to repeat: it adds what is missing and duplicates nothing. Works from the
        notes as they are stored now: one may have been forgotten or changed meanwhile.
        """
        async with self._db.vector_lock:
            stored = await self._db.get_notes_by_ids([note.id for note in notes])
            notes = [n for n in stored.values() if not n.is_invalidated]
            if not notes:
                return True
            vectors = await self._store_vectors(notes)
            if self._linker is not None:
                for note in notes:
                    if note.id in vectors:
                        await self._linker.generate_links(note, vectors[note.id])
            await store_note_tokens(self._db, self._reranker, notes)
            await self._store_entities(notes)
        return bool(vectors)

    async def _store_vectors(self, notes: list[Note]) -> dict[str, list[float]]:
        """Store the vectors that Zvec lacks. Returns the text vectors, or {} on failure."""
        texts = {note.id: note.search_text for note in notes}
        texts |= {
            when_vector_id(note.id): note.context_description
            for note in notes if (note.context_description or "").strip()
        }

        def _run() -> dict[str, list[float]]:
            """Embed and store in one thread."""
            vectors = dict(self._zvec.fetch(list(texts)))
            # Without a zvec_id a stored vector can be from before a word was settled.
            unsure = {note.id for note in notes if note.zvec_id is None}
            unsure |= {when_vector_id(note_id) for note_id in unsure}
            for key in self._zvec.fetch(list(unsure - texts.keys())):
                self._zvec.delete(key)
            missing = [key for key in texts if key not in vectors or key in unsure]
            if missing:
                embedded = self._embedder.embed_documents([texts[key] for key in missing])
                new = list(zip(missing, embedded, strict=True))
                self._zvec.insert_batch(new)
                vectors.update(new)
            return vectors

        try:
            vectors = await asyncio.to_thread(_run)
            async with self._db.transaction():
                for note in notes:
                    if note.zvec_id is None:
                        await self._db.update_note(note.id, zvec_id=note.id)
            return vectors
        except Exception:
            logger.warning(
                "Storing vectors failed for %d notes; keyword search still finds them",
                len(notes), exc_info=True,
            )
            return {}

    async def _store_entities(self, notes: list[Note]) -> None:
        """Add each note to the entity graph, once."""
        if self._graph is None:
            return
        try:
            done = await self._db.get_note_ids_with_entities([note.id for note in notes])
            for note in notes:
                entities = self._graph.extract_entities(note.search_text)
                if entities and note.id not in done:
                    async with self._db.transaction():
                        await self._graph.add_note_entities(note, entities)
        except Exception:
            logger.warning("Entity extraction failed for %d notes", len(notes))


def _entry_for(note: Note, word: str, place: int | None) -> UnclearWord:
    """Return the entry of a word in a note, or a new one for a word nobody flagged.

    "She called again" is not flagged, because nothing that was said tells who. The user
    can say it all the same.

    Raises:
        ValueError: If the note has no such word to settle, or several and no `place`.
    """
    stem = bare_word(word)
    found = [w for w in note.unclear if w.word.casefold() == stem]
    if place is not None:
        found = [w for w in found if place in w.places]
    if len(found) == 1:
        return found[0]
    if found:
        each = "; ".join(f"place {w.places[0]}: {any_of([m.text for m in w.meanings])}" for w in found)
        raise ValueError(f"{word!r} means different things in this memory. Say which place: {each}")
    known = ", ".join(repr(w.shown) for w in note.unclear)
    places = [start for start, _ in places_of(note.content, word)]
    if place is not None:
        places = [p for p in places if p == place]
    if not places or not is_pointer(stem):
        raise ValueError(
            f"{word!r} is no word of this memory that can be settled"
            + (f". Its unclear words are: {known}" if known else "")
        )
    if note.clear_text is not None and not note.unclear:
        raise ValueError(
            f"This memory is already understood as {note.clear_text!r}. If that is wrong, correct it"
        )
    first = places[0]
    return UnclearWord(word=note.content[first:first + len(stem)], places=places)


def _with_passage(item: NewNote, message: Message) -> NewNote:
    """Check that an observation is its span of the message, and give it its passage.

    A quote that is the whole message is its own passage and gets none.

    Raises:
        ValueError: If any of the words are not exactly the message's.
    """
    if item.note_type != NOTE_TYPE_OBSERVATION:
        return item
    text, start, end = message.content, item.source_start, item.source_end
    if (
        start is None or end is None or not 0 <= start < end
        or text[start:end] != item.content
    ):
        raise ValueError(f"A note is not in the exact words of message {message.id}")
    if item.event_quote is not None and item.event_quote not in text:
        raise ValueError(f"The words for an event are not in message {message.id}")
    if (start, end) == (0, len(text)):
        return item.model_copy(update={"passage_start": None, "passage_end": None})
    left, right = item.passage_start, item.passage_end
    if left is None or right is None:
        left, right = passage_around(text, start, end)
    elif not 0 <= left <= start < end <= right <= len(text):
        raise ValueError(f"A passage does not surround its note in message {message.id}")
    return item.model_copy(update={"passage_start": left, "passage_end": right})
