"""Storing ColBERT token embeddings for notes.

NoteWriter calls this for every note. One without tokens cannot be scored by the
reranker, so the retriever encodes it when it first comes up.
"""

import asyncio
import logging

from mnemosyne.config import COLBERT_TOKEN_DIM
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.models import Note

logger = logging.getLogger(__name__)

_BYTES_PER_TOKEN = 4 * COLBERT_TOKEN_DIM  # float32


async def store_note_tokens(
    db: SQLiteStore, reranker: ColBERTReranker | None, notes: list[Note]
) -> bool:
    """Encode notes and store their ColBERT tokens. Returns whether it succeeded.

    The text and the "when it matters" line are encoded separately, each with the
    model's own start and end marks, and stored one after the other.

    Best-effort: a missing or failing model is logged and never raised, since
    the notes themselves are already stored. The retriever encodes whatever is
    still missing when it next ranks the note.
    """
    if reranker is None or not notes:
        return False
    try:
        parts = [(note.id, note.search_text) for note in notes] + [
            (note.id, note.context_description)
            for note in notes if (note.context_description or "").strip()
        ]
        blobs = await asyncio.to_thread(
            reranker.encode_documents, [text for _, text in parts]
        )
        tokens: dict[str, bytes] = {}
        for (note_id, _), blob in zip(parts, blobs, strict=True):
            tokens[note_id] = tokens.get(note_id, b"") + blob
        async with db.transaction():
            # Not for a note that was forgotten or changed while the model ran.
            now = await db.get_notes_by_ids(list(tokens))
            same = {n.id for n in notes if n.id in now and now[n.id].search_text == n.search_text}
            for note_id, blob in tokens.items():
                if note_id not in same:
                    continue
                await db.store_colbert_tokens(note_id, blob, len(blob) // _BYTES_PER_TOKEN)
        return True
    except Exception:
        logger.warning("ColBERT token computation failed for %d notes", len(notes))
        return False
