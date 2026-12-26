"""The one way a note is stored."""

import asyncio
import logging

from mnemosyne.config import NOTE_TYPE_OBSERVATION, TRUST_EXTERNAL
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.graph.magma import MAGMAGraph
from mnemosyne.intelligence.linker import Linker
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.models import Message, NewNote, Note
from mnemosyne.utils.quotes import passage_around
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
        self._index_lock = asyncio.Lock()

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

    async def _check_context(self, peer_id: str, items: list[NewNote]) -> None:
        """Refuse a context quote that is not in the message it names."""
        needed = [item for item in items if item.context_quote is not None]
        messages = await self._db.get_messages_by_ids(
            list({item.context_message_id for item in needed if item.context_message_id})
        )
        for item in needed:
            message = messages.get(item.context_message_id)
            if (
                message is None or message.peer_id != peer_id
                or item.context_quote not in message.content
            ):
                raise ValueError("A context quote is not in the message it names")

    async def index(self, notes: list[Note]) -> bool:
        """Do everything that follows storing. Returns whether the vectors are stored.

        Safe to repeat: it adds what is missing and duplicates nothing.
        """
        notes = [note for note in notes if not note.is_invalidated]
        if not notes:
            return True
        async with self._index_lock:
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
            missing = [key for key in texts if key not in vectors]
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
