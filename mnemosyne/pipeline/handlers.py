"""Handlers: task-type callbacks wired into the Worker."""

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
from mnemosyne.models import Message, NewNote, Note, TaskItem
from mnemosyne.pipeline.deriver import Deriver, SplitDeriver, VerbatimDeriver
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.text import find_exact, wording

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


def _new_note(scored: dict, message: Message) -> NewNote:
    """Turn a scored note into one to store, with its place in the message if exact."""
    metadata = _clean_metadata(scored)
    start, end = find_exact(message.content, scored["text"]) or (None, None)
    return NewNote(
        content=scored["text"],
        source_start=start,
        source_end=end,
        importance=compute_importance(metadata["emotional_weight"]),
        **metadata,
    )


def _may_redo(existing: list[Note], earlier_ids: set[str]) -> bool:
    """Whether a message may be extracted again without undoing the user's changes.

    An earlier note that was corrected or deleted says that something in the
    message is wrong, but not which words. So the message keeps its other notes.
    """
    live = {note.id for note in existing if not note.is_invalidated}
    return earlier_ids <= live


async def handle_derive(
    task: TaskItem,
    db: SQLiteStore,
    deriver: Deriver | SplitDeriver | VerbatimDeriver,
    note_writer: NoteWriter,
) -> None:
    """Extract and score notes from a user message, then store and index them.

    Both LLM calls come first, and a message's notes are stored together, so a
    note that is there proves that an earlier attempt got that far. Then only
    the indexing is finished.

    A task with `earlier_note_ids` extracts a message again. Those are the notes
    it had when the task was queued. Ones in the exact words stay, and the others
    are invalidated in the transaction that stores their replacements.

    Raises:
        DeriverError: If extraction or scoring fails. Nothing has been stored at
            that point, so the worker can safely retry the task.
    """
    message_id = task.payload["message_id"]
    earlier_ids = set(task.payload.get("earlier_note_ids", ()))

    existing = await db.get_notes_from_message(message_id)
    saved = [note for note in existing if note.id not in earlier_ids]
    if saved:
        logger.info("Task %s: message already has notes, finishing their index", task.id)
        await note_writer.index(saved)
        return
    if not _may_redo(existing, earlier_ids):
        logger.info("Task %s: an earlier note was corrected, message left as it is", task.id)
        return

    t0 = time.monotonic()
    extracted = await deriver.extract(
        task.payload["content"], task.payload["preceding_turns"]
    )
    t_extract = time.monotonic()
    scored = await deriver.score(extracted) if extracted else []
    t_score = time.monotonic()

    notes: list[Note] = []
    async with db.transaction():
        message = await db.get_message(message_id)
        if message is None:
            raise ValueError(f"Message {message_id} does not exist")
        items = [_new_note(note, message) for note in scored]
        if earlier_ids:
            # The user may have corrected or deleted one during the LLM calls.
            existing = await db.get_notes_from_message(message_id)
            if not _may_redo(existing, earlier_ids):
                logger.info("Task %s: an earlier note was corrected meanwhile", task.id)
                return
            kept = {wording(n.content) for n in existing if n.source_start is not None}
            items = [item for item in items if wording(item.content) not in kept]
            await db.replace_rewritten(
                [note.id for note in existing if note.source_start is None]
            )
        if items:
            notes = await note_writer.store(
                task.payload["peer_id"], items,
                session_id=task.payload["session_id"], source_message_id=message_id,
            )
    await note_writer.index(notes)

    logger.info(
        "Task %s: created %d notes (extract=%.3fs, score=%.3fs, persist=%.3fs)",
        task.id, len(notes),
        t_extract - t0, t_score - t_extract, time.monotonic() - t_score,
    )


async def handle_index_notes(
    task: TaskItem, db: SQLiteStore, note_writer: NoteWriter
) -> None:
    """Give stored notes the vectors, tokens, links and entities they lack.

    Raises:
        RuntimeError: If their vectors could not be stored, so that it is retried.
    """
    notes = await db.get_notes_by_ids(task.payload["note_ids"])
    if not await note_writer.index(list(notes.values())):
        raise RuntimeError("Storing note vectors failed")
