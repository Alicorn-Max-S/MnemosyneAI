"""Reading note vectors: the stored ones of known notes, and the nearest notes."""

import asyncio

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
        embedded = embedder.embed_documents([note.content for note in missing])
        vectors.update((note.id, vector) for note, vector in zip(missing, embedded))
    return vectors


async def search_live_notes(
    db: SQLiteStore,
    zvec: ZvecStore,
    query_embedding: list[float],
    peer_id: str,
    limit: int,
) -> list[tuple[Note, float]]:
    """Return the peer's nearest notes that are not invalidated, best first.

    Zvec knows neither peers nor corrections, so notes that cannot be shown take
    places in its answer. It is asked for more until `limit` are left or it has
    nothing further to give.
    """
    top_k, seen = limit, 0
    found: list[tuple[Note, float]] = []
    while True:
        hits = await asyncio.to_thread(zvec.search, query_embedding, top_k)
        if len(hits) <= seen:
            return found
        notes = await db.get_notes_by_ids([hit["id"] for hit in hits])
        live = [
            (note, hit["score"])
            for hit in hits
            if (note := notes.get(hit["id"])) is not None
            and note.peer_id == peer_id
            and not note.is_invalidated
        ]
        found = live[:limit]
        if len(found) == limit or len(hits) < top_k:
            return found
        seen, top_k = len(hits), top_k * 4
