"""Storing ColBERT token embeddings for notes.

Every code path that writes a note goes through :func:`store_note_tokens`. A
note without tokens cannot be scored by the reranker.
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

    Best-effort: a missing or failing model is logged and never raised, since
    the notes themselves are already stored. The retriever encodes whatever is
    still missing when it next ranks the note.
    """
    if reranker is None or not notes:
        return False
    try:
        blobs = await asyncio.to_thread(
            reranker.encode_documents, [note.content for note in notes]
        )
        for note, blob in zip(notes, blobs, strict=True):
            await db.store_colbert_tokens(note.id, blob, len(blob) // _BYTES_PER_TOKEN)
        return True
    except Exception:
        logger.warning("ColBERT token computation failed for %d notes", len(notes))
        return False
