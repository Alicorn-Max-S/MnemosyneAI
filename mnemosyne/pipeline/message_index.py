"""Search index over raw messages, so that nothing the Extractor skips is lost."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from mnemosyne.config import MESSAGE_CHUNK_CHARS
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Message, TaskItem
from mnemosyne.utils.text import hide_forgotten, is_forgotten, split_sentences

if TYPE_CHECKING:  # the importer reads this module, and Zvec belongs to the app's process
    from mnemosyne.vectors.embedder import Embedder
    from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)


def chunk_spans(text: str, max_chars: int = MESSAGE_CHUNK_CHARS) -> list[tuple[int, int]]:
    """Cut a text into pieces of whole sentences that together cover all of it.

    Only a sentence that is itself too long, such as a pasted log, is cut, between
    words if it has any.
    """
    pieces: list[tuple[int, int]] = []
    for start, end in split_sentences(text):
        while end - start > max_chars:
            cut = max(text.rfind(space, start + 1, start + max_chars) for space in " \t") + 1
            if cut <= start + 1:
                cut = start + max_chars
            pieces.append((start, cut))
            start = cut
        pieces.append((start, end))

    chunks: list[tuple[int, int]] = []
    for start, end in pieces:
        if chunks and end - chunks[-1][0] <= max_chars:
            chunks[-1] = (chunks[-1][0], end)
        else:
            chunks.append((start, end))
    return chunks


def chunk_id(message_id: str, number: int) -> str:
    """Return the ID of a message's n-th chunk, in SQLite and in Zvec."""
    return f"{message_id}:{number}"


async def handle_index_message(
    task: TaskItem, db: SQLiteStore, embedder: Embedder, zvec_messages: ZvecStore
) -> None:
    """Store the chunks of a user message and their vectors. Needs no LLM.

    Safe to repeat. A message that is gone, or that an agent wrote, is skipped, and so
    is a piece of which everything was forgotten.
    """
    async with db.vector_lock:
        message = await db.get_message(task.payload["message_id"])
        if message is not None and message.role == "user":
            await _index(message, db, embedder, zvec_messages)


async def _index(
    message: Message, db: SQLiteStore, embedder: Embedder, zvec_messages: ZvecStore
) -> None:
    """Store the chunks of one message and their vectors."""
    chunks = [
        (chunk_id(message.id, n), start, end)
        for n, (start, end) in enumerate(chunk_spans(message.content))
        if not is_forgotten(message.content[start:end])
    ]
    if not chunks:
        return
    vectors = await asyncio.to_thread(
        embedder.embed_documents,
        [hide_forgotten(message.content[start:end]) for _, start, end in chunks],
    )
    await db.save_message_chunks(message, chunks)
    await asyncio.to_thread(
        zvec_messages.insert_batch, [(c[0], v) for c, v in zip(chunks, vectors)]
    )
    logger.info("Indexed message %s in %d chunks", message.id, len(chunks))
