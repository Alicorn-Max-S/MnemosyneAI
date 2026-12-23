"""Handlers: task-type callbacks wired into the Worker."""

import asyncio
import logging
import time

from mnemosyne.config import (
    DEFAULT_EMOTIONAL_WEIGHT,
    DURABILITY_CONTEXTUAL,
    DURABILITY_EPHEMERAL,
    DURABILITY_PERMANENT,
    PROVENANCE_ORGANIC,
    PROVENANCE_WEIGHTS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.models import TaskItem
from mnemosyne.pipeline.deriver import Deriver
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

_DURABILITIES = frozenset(
    {DURABILITY_PERMANENT, DURABILITY_CONTEXTUAL, DURABILITY_EPHEMERAL}
)


def _clean_metadata(note: dict) -> dict:
    """Coerce LLM-written note metadata to storable values, defaulting bad ones.

    Not every provider enforces a reply schema, and one mistyped field must not
    fail the write halfway through a message's notes.
    """
    try:
        weight = min(max(float(note.get("emotional_weight")), 0.0), 1.0)
    except (TypeError, ValueError):
        weight = DEFAULT_EMOTIONAL_WEIGHT
    if weight != weight:  # NaN
        weight = DEFAULT_EMOTIONAL_WEIGHT

    def _strings(value: object) -> list[str]:
        """Return the string items of a list, or an empty list for anything else."""
        return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []

    provenance = note.get("provenance")
    durability = note.get("durability")
    context = note.get("context_description")
    return {
        "provenance": provenance
        if isinstance(provenance, str) and provenance in PROVENANCE_WEIGHTS
        else PROVENANCE_ORGANIC,
        "durability": durability
        if isinstance(durability, str) and durability in _DURABILITIES
        else DURABILITY_CONTEXTUAL,
        "emotional_weight": weight,
        "keywords": _strings(note.get("keywords")),
        "tags": _strings(note.get("tags")),
        "context_description": context if isinstance(context, str) else None,
    }


async def handle_derive(
    task: TaskItem,
    db: SQLiteStore,
    deriver: Deriver,
    embedder: Embedder,
    zvec: ZvecStore,
    linker=None,
    colbert_reranker=None,
    magma_graph=None,
) -> None:
    """Extract, score, embed, and persist notes from a user message.

    Reads message data from task.payload, runs the Deriver extract/score
    pipeline, embeds each scored note, and writes to SQLite + Zvec.
    If a linker is provided, generates semantic links for each new note.
    If colbert_reranker is provided, pre-computes token embeddings for ColBERT.
    If magma_graph is provided, extracts entities for the MAGMA graph.

    Raises:
        DeriverError: If extraction or scoring fails. Nothing has been stored at
            that point, so the worker can safely retry the task.
    """
    payload = task.payload
    message_id = payload["message_id"]
    session_id = payload["session_id"]
    peer_id = payload["peer_id"]
    content = payload["content"]
    preceding_turns = payload["preceding_turns"]

    t0 = time.monotonic()

    # Extract atomic facts
    notes = await deriver.extract(content, preceding_turns)
    t_extract = time.monotonic()
    if not notes:
        logger.info(
            "Task %s: extraction returned 0 notes (%.3fs)",
            task.id, t_extract - t0,
        )
        return

    # Score extracted notes
    scored_notes = await deriver.score(notes)
    t_score = time.monotonic()

    # Batch-embed all texts at once (faster per-text than individual calls)
    texts = [note["text"] for note in scored_notes]
    embeddings = await asyncio.to_thread(embedder.embed_documents, texts)

    # Create notes in SQLite and collect Zvec items
    zvec_items: list[tuple[str, list[float]]] = []
    note_objs: list[tuple] = []
    created = 0
    for note, embedding in zip(scored_notes, embeddings):
        metadata = _clean_metadata(note)
        note_obj = await db.create_note(
            peer_id,
            content=note["text"],
            session_id=session_id,
            source_message_id=message_id,
            note_type="observation",
            importance=compute_importance(metadata["emotional_weight"]),
            is_buffered=True,
            **metadata,
        )
        zvec_items.append((note_obj.id, embedding))
        note_objs.append((note_obj, embedding))
        created += 1

    # Batch insert to Zvec (single HNSW optimize instead of per-note)
    if zvec_items:
        try:
            await asyncio.to_thread(zvec.insert_batch, zvec_items)
            for note_id, _ in zvec_items:
                await db.update_note(note_id, zvec_id=note_id)
        except Exception:
            logger.warning(
                "Zvec batch insert failed for %d notes, skipping vector index",
                len(zvec_items),
            )

    # Generate semantic links for each new note
    if linker is not None:
        for note_obj, embedding in note_objs:
            try:
                await linker.generate_links(note_obj, embedding)
            except Exception:
                logger.warning("Link generation failed for note %s", note_obj.id)

    # Pre-compute ColBERT token embeddings
    await store_note_tokens(db, colbert_reranker, [note_obj for note_obj, _ in note_objs])

    # Extract entities for MAGMA graph
    if magma_graph is not None:
        for note_obj, _ in note_objs:
            try:
                entities = magma_graph.extract_entities(note_obj.content)
                if entities:
                    await magma_graph.add_note_entities(note_obj, entities)
            except Exception:
                logger.warning("Entity extraction failed for note %s", note_obj.id)

    t_persist = time.monotonic()
    logger.info(
        "Task %s: created %d notes (extract=%.3fs, score=%.3fs, persist=%.3fs)",
        task.id, created,
        t_extract - t0, t_score - t_extract, t_persist - t_score,
    )
