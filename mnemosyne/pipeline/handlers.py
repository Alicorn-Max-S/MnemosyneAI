"""Handlers: task-type callbacks wired into the Worker."""

import logging
import time
from datetime import UTC, datetime, timedelta

from mnemosyne.config import (
    DEFAULT_EMOTIONAL_WEIGHT,
    DREAM_SKIP_EPHEMERAL_DAYS,
    DREAM_SKIP_EPHEMERAL_MAX_WEIGHT,
    DURABILITY_CONTEXTUAL,
    DURABILITY_EPHEMERAL,
    DURABILITY_PERMANENT,
    PROVENANCE_AGENT_PROMPTED,
    PROVENANCE_ORGANIC,
    PROVENANCE_USER_CONFIRMED,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Message, NewNote, Note, TaskItem
from mnemosyne.pipeline.deriver import Deriver, SplitDeriver, VerbatimDeriver
from mnemosyne.pipeline.extraction import Excerpt, Source, Turn
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.dates import event_in_words, local_time
from mnemosyne.utils.quotes import is_correction, widen_quote
from mnemosyne.utils.text import title_line, wording
from mnemosyne.utils.timestamps import to_timestamp

logger = logging.getLogger(__name__)

_DURABILITIES = frozenset(
    {DURABILITY_PERMANENT, DURABILITY_CONTEXTUAL, DURABILITY_EPHEMERAL}
)


def _clean_labels(note: dict) -> dict:
    """Coerce the Scorer's labels to storable values, defaulting bad ones.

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
    when = note.get("when")
    return {
        "provenance": PROVENANCE_AGENT_PROMPTED
        if provenance == PROVENANCE_AGENT_PROMPTED else PROVENANCE_ORGANIC,
        "durability": durability
        if isinstance(durability, str) and durability in _DURABILITIES
        else DURABILITY_CONTEXTUAL,
        "emotional_weight": weight,
        "keywords": _strings(note.get("keywords")),
        "tags": _strings(note.get("tags")),
        "context_description": when.strip() or None if isinstance(when, str) else None,
    }


def _new_note(source: Source, excerpt: Excerpt, labels: dict) -> NewNote:
    """Turn a part of a message and its labels into a note to store."""
    fields = _clean_labels(labels)
    answers = excerpt.context_message_id in {
        turn.message_id for turn in source.turns if turn.role == "assistant"
    }
    if not answers or is_correction(source.text, excerpt.start, excerpt.end):
        fields["provenance"] = PROVENANCE_ORGANIC  # nobody put it in their mouth
    if excerpt.is_confirmation:
        fields["provenance"] = PROVENANCE_USER_CONFIRMED
    event = excerpt.event
    if event is not None:
        # So that a question about that day finds a note that only says "Monday".
        date = event_in_words(event.start, event.end)
        line = fields["context_description"]
        fields["context_description"] = f"{line.rstrip('.')}. {date}" if line else date
        fields |= {
            "event_start": event.start, "event_end": event.end, "event_quote": event.quote,
        }
    # Over long before anybody asks. It is found and compared like any other note, but
    # nothing is concluded from it. merge() brings it back if it is said again. What
    # weighed on the user waits all the same: it may tell of a limit.
    now = datetime.now(UTC)
    has_faded = (
        fields["durability"] == DURABILITY_EPHEMERAL
        and fields["emotional_weight"] < DREAM_SKIP_EPHEMERAL_MAX_WEIGHT
        and source.sent_at < now - timedelta(days=DREAM_SKIP_EPHEMERAL_DAYS)
    )
    # So that a question about either thing finds it, also by its words.
    fields["keywords"] = list(dict.fromkeys(
        [*fields["keywords"], *(m.text for word in excerpt.unclear for m in word.meanings)]
    ))
    return NewNote(
        content=source.text[excerpt.start:excerpt.end],
        source_start=excerpt.start,
        source_end=excerpt.end,
        passage_start=excerpt.passage[0],
        passage_end=excerpt.passage[1],
        context_message_id=excerpt.context_message_id,
        context_quote=excerpt.context_quote,
        outcome_message_id=excerpt.outcome_message_id,
        outcome_quote=excerpt.outcome_quote,
        clear_text=excerpt.clear,
        unclear=list(excerpt.unclear),
        importance=compute_importance(fields["emotional_weight"]),
        dreamed_at=to_timestamp(now) if has_faded else None,
        **fields,
    )


async def _read_source(db: SQLiteStore, task: TaskItem, message: Message) -> Source:
    """Gather what is needed to understand a message.

    Everything is read from the stored messages, since the payload holds long
    ones cut. A turn that is gone by now is left out. The reply is there for an imported
    message. For a live one it mostly comes later, and nobody waits for it.
    """
    reply = await db.get_reply(message)
    titles = await db.get_titles([message.session_id])
    earlier = await db.get_messages_by_ids(
        [turn["id"] for turn in task.payload["preceding_turns"]]
    )
    return Source(
        message_id=message.id,
        title=title_line(titles.get(message.session_id)),
        reply=reply and Turn(reply.id, reply.role, reply.content),
        text=message.content,
        sent_at=local_time(
            message.created_at,
            task.payload.get("timezone") or message.metadata.get("timezone"),
        ),
        turns=tuple(
            Turn(turn["id"], turn["role"], earlier[turn["id"]].content)
            for turn in task.payload["preceding_turns"] if turn["id"] in earlier
        ),
    )


def _may_redo(existing: list[Note], earlier_ids: set[str]) -> bool:
    """Whether a message may be extracted again without undoing the user's changes.

    An earlier note that was corrected or deleted says that something in the
    message is wrong, but not which words. So the message keeps its other notes.
    """
    live = {note.id for note in existing if not note.is_invalidated}
    return earlier_ids <= live


def _is_outdated(note: Note, text: str) -> bool:
    """Whether an earlier note holds a model's words, or too few of the user's."""
    if note.source_start is None:
        return True
    start, end = widen_quote(text, note.source_start, note.source_end)
    return start < note.source_start or note.source_end < end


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
    it had when the task was queued. Ones in the exact words stay. Those in a
    model's words, or whose words mislead without the rest of the sentence, are
    invalidated in the transaction that stores their replacements.

    Raises:
        ValueError: If the message does not exist.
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

    message = await db.get_message(message_id)
    if message is None:
        raise ValueError(f"Message {message_id} does not exist")
    source = await _read_source(db, task, message)

    t0 = time.monotonic()
    extraction = await deriver.extract(source)
    excerpts = extraction.excerpts
    t_extract = time.monotonic()
    labels = await deriver.score(source, excerpts) if excerpts else []
    t_score = time.monotonic()
    items = [_new_note(source, e, given) for e, given in zip(excerpts, labels, strict=True)]

    notes: list[Note] = []
    async with db.transaction():
        # The user may have forgotten what the models just read.
        message = await db.get_message(message_id)
        if message is None or await _read_source(db, task, message) != source:
            raise RuntimeError("The message or what came before it changed meanwhile")
        if earlier_ids:
            # The user may have corrected or deleted one during the LLM calls.
            existing = await db.get_notes_from_message(message_id)
            if not _may_redo(existing, earlier_ids):
                logger.info("Task %s: an earlier note was corrected meanwhile", task.id)
                return
            outdated = [note for note in existing if _is_outdated(note, message.content)]
            kept = [note for note in existing if note not in outdated]
            items = [item for item in items if not any(
                wording(item.content) == wording(note.content)
                or note.source_start <= item.source_start and item.source_end <= note.source_end
                for note in kept
            )]
            await db.replace_rewritten([note.id for note in outdated])
        if items:
            notes = await note_writer.store(
                task.payload["peer_id"], items,
                session_id=task.payload["session_id"], source_message_id=message_id,
            )
    await note_writer.index(notes)

    logger.info(
        "Task %s: created %d notes, left out %d as vague and %d as refused (extract=%.3fs, score=%.3fs, persist=%.3fs)",
        task.id, len(notes), extraction.dropped_vague, extraction.dropped_refused,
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
