"""Reading note vectors: the stored ones of known notes, and the nearest notes."""

import asyncio
from collections.abc import Callable

from mnemosyne.config import WHEN_VECTOR_SUFFIX
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Note
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore


def note_vectors(
    notes: list[Note], embedder: Embedder, zvec: ZvecStore | None = None
) -> dict[str, list[float]]:
    """Return the text vector of each note by ID.

    Reads them from Zvec and embeds only the notes it does not hold: 30 vectors
    take about 2 ms to fetch and 600 ms to embed on two cores. Synchronous.
    """
    ids = [note.id for note in notes]
    stored = zvec.fetch(ids) if zvec is not None and ids else {}
    vectors = {note_id: stored[note_id] for note_id in ids if note_id in stored}
    missing = [note for note in notes if note.id not in vectors]
    if missing:
        embedded = embedder.embed_documents([note.search_text for note in missing])
        vectors.update((note.id, vector) for note, vector in zip(missing, embedded))
    return vectors


def when_vector_id(note_id: str) -> str:
    """Return the ID of a note's second vector, for its "when it matters" line."""
    return f"{note_id}{WHEN_VECTOR_SUFFIX}"


async def search_live_notes(
    db: SQLiteStore,
    zvec: ZvecStore,
    query_embedding: list[float],
    peer_id: str,
    limit: int,
    text_only: bool = False,
    keep: Callable[[Note], bool] = lambda note: True,
    min_score: float = -1.0,
) -> list[tuple[Note, float]]:
    """Return the peer's nearest notes that are not invalidated, best first.

    A note counts with the better of its two vectors. With `text_only` just its
    text counts, which is how notes are compared with each other: two unrelated
    notes that matter in the same situation have lines that look alike. `keep`
    rules out further notes, and none below `min_score` is returned.

    Zvec knows neither peers nor corrections, so notes that cannot be shown take
    places in its answer. It is asked for more until `limit` are left or it has
    nothing further to give.
    """
    top_k, seen = limit * 2, 0
    while True:
        hits = await asyncio.to_thread(zvec.search, query_embedding, top_k)
        scores: dict[str, float] = {}
        for hit in hits:
            note_id = hit["id"].removesuffix(WHEN_VECTOR_SUFFIX)
            if not (text_only and note_id != hit["id"]):
                scores.setdefault(note_id, hit["score"])  # best first
        notes = await db.get_notes_by_ids(list(scores))
        found = [
            (note, score)
            for note_id, score in scores.items()
            if (note := notes.get(note_id)) is not None
            and note.peer_id == peer_id
            and not note.is_invalidated
            and score >= min_score
            and keep(note)
        ][:limit]
        if hits and hits[-1]["score"] < min_score:
            return found
        if len(found) == limit or len(hits) < top_k or len(hits) <= seen:
            return found
        seen, top_k = len(hits), top_k * 4
