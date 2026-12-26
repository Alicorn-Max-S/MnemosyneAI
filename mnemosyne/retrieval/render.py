"""How a note is shown: to a model as one dated line, to the user as a card."""

from mnemosyne.config import NOTE_TYPE_INFERENCE
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Message, Note, RetrievalResult
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.text import wording


def _day(note: Note, message: Message | None) -> str:
    """Return the date a note was said, where the user was if that is known."""
    zone = message.metadata.get("timezone") if message else None
    return local_time(note.created_at, zone).date().isoformat()


async def add_sources(db: SQLiteStore, results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Give results their date and passage, read from the stored messages."""
    notes = [r.note for r in results]
    messages = await db.get_messages_by_ids(list(
        ({n.source_message_id for n in notes} | {n.context_message_id for n in notes}) - {None}
    ))
    corrected: dict[str, list[Note]] = {}
    if any(n.passage_start is not None for n in notes):
        for old in await db.get_corrected_notes(notes[0].peer_id):
            if old.source_message_id in messages and old.source_start is not None:
                corrected.setdefault(old.source_message_id, []).append(old)
    replacements = await db.get_notes_by_ids(
        [old.invalidated_by for olds in corrected.values() for old in olds]
    )

    complete: list[RetrievalResult] = []
    for result in results:
        note, message = result.note, messages.get(result.note.source_message_id)
        context = messages.get(note.context_message_id)
        fields: dict[str, str | None] = {
            "said_on": _day(note, message), "context_role": context and context.role,
        }
        if message is not None and note.passage_start is not None:
            fields["passage"] = message.content[note.passage_start:note.passage_end]
            fields["passage_corrected_on"] = max((
                _day(replacements[old.invalidated_by], None)
                for old in corrected.get(message.id, ())
                if old.source_start < note.passage_end and note.passage_start < old.source_end
                and old.invalidated_by in replacements
            ), default=None)
        complete.append(result.model_copy(update=fields))
    return complete


def describe(result: RetrievalResult) -> dict[str, str | None]:
    """Return what belongs next to a note's own words, None where there is nothing.

    The "when it matters" line is not among it: a model wrote that, for search.
    """
    note = result.note
    # Also next to a clear version: only the passage shows if a wrong word was filled in.
    said_more = result.passage and wording(result.passage) != wording(note.content)
    event = None
    if note.event_start and note.event_quote:
        until = f" to {note.event_end}" if note.event_end else ""
        event = f"{note.event_quote} = {note.event_start}{until}"
    is_pasted = note.context_message_id is not None and (
        note.context_message_id == note.source_message_id
    )
    is_own = result.context_role == "user"
    return {
        "said_on": result.said_on or _day(note, None),
        "event": event,
        "meaning": note.clear_text,
        "passage": result.passage if said_more else None,
        "passage_corrected_on": result.passage_corrected_on if said_more else None,
        "answering": None if is_pasted or is_own else note.context_quote,
        "about": note.context_quote if is_own and not is_pasted else None,
        "about_pasted": note.context_quote if is_pasted else None,
    }


def render_note(result: RetrievalResult) -> str:
    """Return a note for a model, dated, with the user's words in quotation marks."""
    note, parts = result.note, describe(result)
    if note.note_type == NOTE_TYPE_INFERENCE:
        return f"{note.content} (concluded on {parts['said_on']})"
    line = f'{parts["said_on"]}, {note.trust}: "{note.content}"'
    if parts["meaning"]:
        line += f" (meaning: {parts['meaning']})"
    if parts["event"]:
        line += f" ({parts['event']})"
    if parts["answering"]:
        line += f' (answering: "{parts["answering"]}")'
    if parts["about"]:
        line += f' (about what the user said before: "{parts["about"]}")'
    if parts["about_pasted"]:
        line += f' (about text the user pasted: "{parts["about_pasted"]}")'
    if parts["passage"]:
        line += f' (passage: "{parts["passage"]}")'
    if parts["passage_corrected_on"]:
        line += f" (part of the passage was corrected on {parts['passage_corrected_on']})"
    return line
