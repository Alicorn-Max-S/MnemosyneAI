"""How a note is shown: to a model as one dated line, to the user as a card."""

import re

from mnemosyne.config import EVIDENCE_SHOWN, NOTE_TYPE_INFERENCE, TRUST_EXTERNAL
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import (
    Message,
    MessageResult,
    Note,
    OpenQuestion,
    RetrievalResult,
    UnclearWord,
)
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.text import any_of, hide_forgotten, title_line, wording

# For the system prompt of an agent that reads these lines and can call settle_word.
UNCLEAR_GUIDANCE = (
    'A memory marked "unclear" holds a word that could mean more than one thing, and nobody '
    "knows which. Never choose a meaning yourself, and say that it is open if you mention it. "
    "Only if your answer depends on it, ask the user which one they mean, in one short "
    "question, and record their answer with settle_word. Never ask just to tidy up."
)


def _day(note: Note, message: Message | None) -> str:
    """Return the date a note was said, where the user was if that is known."""
    zone = message.metadata.get("timezone") if message else None
    return local_time(note.created_at, zone).date().isoformat()


def unscored(note: Note, source: str = "note") -> RetrievalResult:
    """Wrap a note that no search has scored, to show it like the others."""
    return RetrievalResult(
        note=note, score=0.0, rrf_score=0.0, decay_strength=1.0, provenance_weight=1.0,
        fatigue_factor=1.0, inference_discount=1.0, source=source,
    )


async def days_of(db: SQLiteStore, notes: list[Note]) -> dict[str, str]:
    """Return the day each note was said, where the user was if that is known."""
    messages = await db.get_messages_by_ids(
        list({n.source_message_id for n in notes if n.source_message_id})
    )
    return {n.id: _day(n, messages.get(n.source_message_id)) for n in notes}


_LINE_BREAK = re.compile(r"\s*[\n\r\v\f\x85\u2028\u2029]\s*")


async def _outdated_in(
    db: SQLiteStore, peer_id: str, message_ids: set[str]
) -> list[tuple[Note, Note]]:
    """Return the notes from these messages that a later one replaced, each with that one."""
    old = [
        n for n in await db.get_superseded_notes(peer_id)
        if n.source_message_id in message_ids and n.source_start is not None
    ]
    replacements = await db.get_replacements([n.id for n in old])
    return [
        (n, (replacements[n.id].ended_by or replacements[n.id].parts[-1].note)) for n in old
    ]


async def add_sources(db: SQLiteStore, results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Give results their date, passage and title, read from where they are stored."""
    notes = [r.note for r in results]
    titles = await db.get_titles({n.session_id for n in notes if n.session_id})
    messages = await db.get_messages_by_ids(list(
        ({n.source_message_id for n in notes} | {n.context_message_id for n in notes}) - {None}
    ))
    corrected: dict[str, list[Note]] = {}
    outdated: list[tuple[Note, Note]] = []
    unclear: dict[str, list[Note]] = {}
    if any(n.passage_start is not None for n in notes):
        for old in await db.get_corrected_notes(notes[0].peer_id):
            if old.source_message_id in messages and old.source_start is not None:
                corrected.setdefault(old.source_message_id, []).append(old)
        outdated = await _outdated_in(db, notes[0].peer_id, set(messages))
        for other in await db.get_unclear_notes(
            {n.source_message_id for n in notes if n.passage_start is not None}
        ):
            unclear.setdefault(other.source_message_id, []).append(other)
    replaced_on = await days_of(db, [new for _, new in outdated])
    replacements = await db.get_notes_by_ids(
        [old.invalidated_by for olds in corrected.values() for old in olds]
    )

    complete: list[RetrievalResult] = []
    for result in results:
        note, message = result.note, messages.get(result.note.source_message_id)
        context = messages.get(note.context_message_id)
        fields: dict[str, object] = {
            "said_on": _day(note, message), "context_role": context and context.role,
            # Of the words' own conversation. A correction was typed somewhere else.
            "title": title_line(titles.get(note.session_id)) if message is not None else None,
        }
        if message is not None and note.passage_start is not None:
            fields["passage"] = hide_forgotten(
                message.content[note.passage_start:note.passage_end]
            )
            fields["passage_corrected_on"] = max((
                _day(replacements[old.invalidated_by], None)
                for old in corrected.get(message.id, ())
                if old.source_start < note.passage_end and note.passage_start < old.source_end
                and old.invalidated_by in replacements
            ), default=None)
            # The note itself and what it replaced are marked on their own.
            fields["passage_replaced_on"] = max((
                replaced_on[new.id] for old, new in outdated
                if old.source_message_id == message.id and note.id not in (old.id, new.id)
                and old.source_start < note.passage_end and note.passage_start < old.source_end
            ), default=None)
            fields["passage_unclear"] = [
                question
                for other in unclear.get(message.id, ()) if other.id != note.id
                for word, question in zip(other.open_words, other.questions)
                if any(
                    note.passage_start <= at < note.passage_end
                    and not note.source_start <= at < note.source_end
                    for at in (other.source_start + place for place in word.places)
                )
            ]
        complete.append(result.model_copy(update=fields))
    return complete


def describe(result: RetrievalResult) -> dict[str, object]:
    """Return what belongs next to a note's own words, None where there is nothing.

    The "when it matters" line is not among it: a model wrote that, for search.
    """
    note = result.note
    # Also next to a clear version: only the passage shows if a wrong word was filled in.
    said_more = result.passage and wording(result.passage) != wording(note.content)
    is_pasted = note.context_message_id is not None and (
        note.context_message_id == note.source_message_id
    )
    is_own = result.context_role == "user"
    return {
        "said_on": result.said_on or _day(note, None),
        "event": _event(note),
        "meaning": note.clear_text,
        "unclear": [w.model_dump() for w in note.unclear],
        "passage_unclear": [q.model_dump() for q in result.passage_unclear] if said_more else [],
        "passage": result.passage if said_more else None,
        "passage_corrected_on": result.passage_corrected_on if said_more else None,
        "passage_replaced_on": result.passage_replaced_on if said_more else None,
        "replaced_on": result.replaced_on,
        "replaced_parts": result.replaced_parts,
        "conflict_days": result.conflict_days,
        "answering": None if is_pasted or is_own else note.context_quote,
        "about": note.context_quote if is_own and not is_pasted else None,
        "about_pasted": note.context_quote if is_pasted else None,
        # Its bold print is no part of what it says.
        "outcome": note.outcome_quote and note.outcome_quote.replace("**", ""),
        "title": result.title,
        "evidence": [
            {
                "note_id": e.note.id, "words": e.note.content, "meaning": e.note.clear_text,
                "said_on": e.said_on, "event": _event(e.note), "disputed_by": e.disputed_by,
                "replaced_parts": e.replaced_parts,
                "unclear": [w.model_dump() for w in e.note.unclear],
            }
            for e in result.evidence
        ],
        "said_otherwise": result.said_otherwise,
    }


def _could_be(questions: list[OpenQuestion]) -> str:
    """Return what open words could mean: "it" could be the car or the bike."""
    return "; ".join(f'"{q.word}" could be {any_of(q.meanings)}' for q in questions)


def _settled(words: list[UnclearWord]) -> list[str]:
    """Return what the user said some words mean, and when."""
    return [
        f'the user said on {local_time(w.settled_at).date().isoformat()} that "{w.shown}" is {w.answer}'
        for w in words if w.answer is not None
    ]


def _event(note: Note) -> str | None:
    """Return the real date of something a note mentions, next to its words for it."""
    if not note.event_start or not note.event_quote:
        return None
    until = f" to {note.event_end}" if note.event_end else ""
    return f"{note.event_quote} = {note.event_start}{until}"


def note_fields(result: RetrievalResult) -> dict[str, str]:
    """Return a note as the Dreamer's prompts describe it.

    Without the title and the outcome: a model wrote both, and nothing is to be concluded
    from them.
    """
    parts = describe(result)
    fields = {
        "on": parts["said_on"],
        "words": result.note.content,
        "meaning": parts["meaning"],
        "unclear": _could_be([*result.note.questions, *result.passage_unclear]),
        "when": parts["event"],
        "answering": parts["answering"],
        "about": parts["about"] or parts["about_pasted"],
        "passage": parts["passage"],
    }
    return {name: value for name, value in fields.items() if value}


def render_note(result: RetrievalResult) -> str:
    """Return a note for a model on one line, dated, with the user's words in quotation marks."""
    return _LINE_BREAK.sub(" ", _render(result))


def _render(result: RetrievalResult) -> str:
    """Return the line of a note, with the line breaks of the texts in it."""
    note, parts = result.note, describe(result)
    if parts["evidence"]:
        return _render_statement(result, parts)
    if note.note_type == NOTE_TYPE_INFERENCE:
        return f"{note.content} (concluded on {parts['said_on']})" + _marks(parts)
    line = f'{parts["said_on"]}, {note.trust}: "{note.content}"'
    if note.open_words:
        line += f" (unclear: {_could_be(note.questions)})"
    if parts["meaning"]:
        line += f" (meaning: {parts['meaning']})"
    line += "".join(f" ({said})" for said in _settled(note.unclear))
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
        if result.passage_unclear:
            line += f" (unclear in the passage: {_could_be(result.passage_unclear)})"
    if parts["outcome"]:
        line += f' (the assistant answered: "{parts["outcome"]}")'
    if parts["title"]:
        line += f' (title of the conversation: "{parts["title"]}")'
    if parts["passage_corrected_on"]:
        line += f" (part of the passage was corrected on {parts['passage_corrected_on']})"
    if parts["passage_replaced_on"]:
        line += f" (part of the passage was replaced on {parts['passage_replaced_on']})"
    return line + _marks(parts)


def _render_statement(result: RetrievalResult, parts: dict[str, object]) -> str:
    """Return a statement with the user's words it rests on, and those against it."""
    line = result.note.content
    for item, evidence in zip(result.evidence[:EVIDENCE_SHOWN], parts["evidence"]):
        line += f' (from {evidence["said_on"]}: "{evidence["words"]}"'
        if item.note.open_words:
            line += f", unclear: {_could_be(item.note.questions)}"
        if evidence["meaning"]:
            line += f", meaning: {evidence['meaning']}"
        line += "".join(f", {said}" for said in _settled(item.note.unclear))
        if evidence["event"]:
            line += f", {evidence['event']}"
        for part in evidence["replaced_parts"]:
            line += f', of which "{part["quote"]}" was replaced on {part["on"]}'
        if evidence["disputed_by"]:
            line += f', which the assistant disputed: "{evidence["disputed_by"]}"'
        line += ")"
    for other in parts["said_otherwise"]:
        line += f' But on {other["on"]} the user said: "{other["quote"]}"'
    return line + _marks(parts)


def _marks(parts: dict[str, object]) -> str:
    """Return whether a note still holds, for the end of its line."""
    marks = [f' ("{p["quote"]}" was replaced on {p["on"]})' for p in parts["replaced_parts"]]
    if parts["replaced_on"]:
        marks.append(f" (replaced on {parts['replaced_on']})")
    marks += [f" (conflicts with a note from {day})" for day in parts["conflict_days"]]
    return "".join(marks)


def render_message(result: MessageResult, is_follow_up: bool = False) -> str:
    """Return a found message for a model, below whatever corrects it, a line each.

    `is_follow_up` marks one that is shown because it may correct the next.
    """
    lines = []
    if result.followed_by is not None:
        lines.append(render_message(result.followed_by, is_follow_up=True))
    part = "part of " if result.is_partly_changed else ""
    verb = "corrects" if result.change == "corrected" else "replaces"
    for note in result.replaced_by:
        lines.append(f'{_day(note, None)}, {note.trust}, {verb} {part}the message below: "{note.content}"'
                     + (f" (meaning: {note.clear_text})" if note.clear_text else "")
                     + (f" (unclear: {_could_be(note.questions)})" if note.open_words else ""))
    day = result.said_on or local_time(result.created_at).date().isoformat()
    kind = ", text the user pasted" if result.trust == TRUST_EXTERNAL else ""
    if is_follow_up:
        kind += ", said afterwards and may correct the one below"
    line = f'{day}, message{kind}: "{result.excerpt}"'
    if result.is_excerpt:
        line += " (part of a longer message)"
    if result.unclear:
        line += f" (unclear: {_could_be(result.unclear)})"
    if result.change:
        line += f" ({'part of it was ' if part else ''}{result.change} on {result.changed_on})"
    return "\n".join([*lines, line])
