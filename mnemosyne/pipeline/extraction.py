"""Turns what the Extractor points at into spans of the message. No LLM here.

The model only ever names words. Code finds them in the stored text, decides how
much around them is needed, and stores those characters.
"""

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime

from mnemosyne.config import (
    MESSAGE_CHUNK_CHARS,
    OUTCOME_QUOTE_MAX_CHARS,
    FORGOTTEN_CHAR,
    CONTEXT_QUOTE_MAX_CHARS,
    EXTRACT_MAX_CHARS,
    SHORT_REPLY_MAX_WORDS,
)
from mnemosyne.models import UnclearWord
from mnemosyne.pipeline.message_index import chunk_spans
from mnemosyne.utils.clear import (
    A_GUESS,
    NUMBER_MISSING,
    WORD_MISSING,
    changed_meaning,
    clear_problem,
    content_words,
    rivals_of,
)
from mnemosyne.utils.dates import event_problem
from mnemosyne.utils.quotes import (
    Span,
    find_quote,
    find_quotes,
    passage_around,
    takes_back,
    trim,
    to_joints,
    widen_quote,
)
from mnemosyne.utils.text import head_and_tail, split_sentences, wording
from mnemosyne.utils.unclear import is_told, places_of, read_unclear

logger = logging.getLogger(__name__)

# Fenced blocks and quoted lines were not typed by the user, whatever a model says. What
# the user had forgotten is no text at all.
_MARKED_AS_PASTED = re.compile(
    rf"{FORGOTTEN_CHAR}+|" r"^```.*?(?:^```[^\n]*$|\Z)|^[ \t]*>(?!:)[^\n]*", re.M | re.S
)


@dataclass(frozen=True)
class Turn:
    """An earlier message of the conversation."""

    message_id: str
    role: str
    content: str


@dataclass(frozen=True)
class Source:
    """A stored message and what is needed to understand it."""

    text: str
    sent_at: datetime  # in the sender's timezone
    turns: tuple[Turn, ...] = ()
    message_id: str = ""
    # Hints, which may come or go without the message meaning anything else.
    title: str | None = field(default=None, compare=False)
    reply: Turn | None = field(default=None, compare=False)  # what the assistant answered

    @property
    def shown(self) -> list[Span]:
        """The parts of the message that the models see."""
        return head_and_tail(self.text, EXTRACT_MAX_CHARS)


@dataclass(frozen=True)
class Event:
    """When something happens, and the user's words for it."""

    start: str
    end: str | None
    quote: str


@dataclass(frozen=True)
class Excerpt:
    """A part of the message that becomes a note."""

    start: int
    end: int
    passage: Span
    event: Event | None = None
    context_message_id: str | None = None
    context_quote: str | None = None
    is_confirmation: bool = False
    clear: str | None = None  # the quote with what it points at filled in
    quoted: tuple[tuple[Span, str | None], ...] = ()  # what the model named, and made clear
    unclear: tuple[UnclearWord, ...] = ()
    outcome_message_id: str | None = None
    outcome_quote: str | None = None  # what came of a request, in the assistant's words
    is_request: bool = False  # for something the user is building, buying or setting up
    is_alone: bool = True  # whether the model says that a stranger knows what it is about
    is_refused: bool = False  # whether code refused its clear version


@dataclass
class Extraction:
    """What one message yielded, and how much of it went wrong on the way."""

    excerpts: list[Excerpt] = field(default_factory=list)
    failed_quotes: int = 0  # not found at first
    fell_back: bool = False  # the whole message was stored as well
    dropped_events: list[str] = field(default_factory=list)  # the reasons
    dropped_as_pasted: int = 0
    dropped_vague: int = 0  # nobody could tell what they are about
    dropped_refused: int = 0  # nor these, whose clear version was refused
    # Those refused for no reason that is certain, each with its clear version.
    proposals: list[Excerpt] = field(default_factory=list)
    dropped_outcomes: int = 0  # not in the reply
    dropped_clear: list[str] = field(default_factory=list)  # the reasons
    contradicted: int = 0  # the model named several meanings and chose one all the same


@dataclass(frozen=True)
class Point:
    """A word that a model says points at something, and all that it could be."""

    near: str  # the words it stands in
    word: str
    names: tuple[str, ...]


@dataclass
class Reply:
    """The Extractor's answer so far: its notes and pasted blocks, by number."""

    notes: dict[int, dict] = field(default_factory=dict)
    pasted: dict[int, dict] = field(default_factory=dict)
    points: list["Point"] = field(default_factory=list)


# ── Pasted text ─────────────────────────────────────────────────────


def _text(entry: dict, key: str) -> str:
    """Return a text field of a reply, or "" when it is missing or no text."""
    value = entry.get(key)
    return value if isinstance(value, str) else ""


def find_pasted(text: str, blocks: dict[int, dict]) -> tuple[list[Span], list[int]]:
    """Locate the blocks a model named by their first and last words.

    Returns their spans and the numbers of those not found. Where the words occur
    more than once the larger block is taken, but not past the start of the next.
    """
    starts: dict[int, Span] = {}
    missing: list[int] = []
    after = 0
    for n, block in blocks.items():
        places = find_quotes(text, _text(block, "first"))
        place = next((p for p in places if p[0] >= after), None) or next(iter(places), None)
        if place is None:
            missing.append(n)
        else:
            starts[n] = place
            after = place[1]
    spans: list[Span] = []
    for n, (start, first_end) in starts.items():
        limit = min((s for s, _ in starts.values() if s > start), default=len(text))
        ends = [
            end for _, end in find_quotes(text, _text(blocks[n], "last"))
            if first_end <= end <= limit
        ]
        if ends:
            spans.append((start, max(ends)))
        else:
            missing.append(n)
    return spans, missing


def all_pasted(text: str, spans: list[Span]) -> list[Span]:
    """Add the blocks that are marked as quoted, and join those that touch."""
    joined: list[Span] = []
    for start, end in sorted(spans + [m.span() for m in _MARKED_AS_PASTED.finditer(text)]):
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


def keep_out(text: str, span: Span, core: Span, pasted: list[Span]) -> Span:
    """Cut a span back where it runs into pasted text on either side of its core."""
    start = max([span[0], *(b for _, b in pasted if b <= core[0])])
    end = min([span[1], *(a for a, _ in pasted if a >= core[1])])
    return trim(text, start, end)


# ── One quote ───────────────────────────────────────────────────────


def _date(value: object) -> object:
    """Return a date as the model gave it, or as text when it is a bare year."""
    return str(value) if isinstance(value, int) else value


def _read_event(text: str, span: Span, raw: object, dropped: list[str]) -> Event | None:
    """Return the event of a quote, or None if there is none or it cannot be right."""
    if not isinstance(raw, dict) or not (_text(raw, "quote") and raw.get("start")):
        return None
    places = find_quotes(text, _text(raw, "quote"))
    if not places:
        dropped.append("words not in the message")
        return None
    inside = [p for p in places if span[0] <= p[0] and p[1] <= span[1]]
    start, end = (inside or places)[0]
    since, until = _date(raw["start"]), _date(raw.get("end") or None)
    problem = event_problem(since, until, text[start:end])
    # "Monday. Actually no, Tuesday": Monday is what was taken back.
    if problem is None and inside and any(
        a + span[0] >= end and takes_back(text[span[0] + a:span[0] + b])
        for a, b in split_sentences(text[span[0]:span[1]])
    ):
        problem = "taken back"
    if problem is not None:
        dropped.append(problem)
        return None
    return Event(since, None if until == since else until, text[start:end])


def _end_of(text: str) -> str:
    """Return the end of a text, cut between words to fit a context quote."""
    text = text.strip()
    if len(text) <= CONTEXT_QUOTE_MAX_CHARS:
        return text
    tail = text[-CONTEXT_QUOTE_MAX_CHARS - 1:]
    _, _, words = tail.partition(" ")
    return (words or tail[1:]).strip()


def _last_answer(source: Source) -> dict[str, str]:
    """Return the end of what a short reply replies to, as fields of an Excerpt."""
    if not source.turns or len(source.text.split()) > SHORT_REPLY_MAX_WORDS:
        return {}
    last = source.turns[-1]
    if last.role != "assistant" or not last.content.strip():
        return {}
    return {"context_message_id": last.message_id, "context_quote": _end_of(last.content)}


def _read_context(source: Source, raw: object, pasted: list[Span]) -> dict[str, str]:
    """Return the words a quote points at, as fields of an Excerpt.

    They are from an earlier turn, or from text pasted into the message itself.
    """
    if not isinstance(raw, dict) or not _text(raw, "quote"):
        return {}
    number = raw.get("turn")
    if number == "pasted":
        for start, end in find_quotes(source.text, _text(raw, "quote")):
            if any(a <= start and end <= b for a, b in pasted):
                return {
                    "context_message_id": source.message_id,
                    "context_quote": _end_of(source.text[start:end]),
                }
        return {}
    if isinstance(number, int) and 1 <= number <= len(source.turns):
        turn = source.turns[number - 1]
        span = find_quote(turn.content, _text(raw, "quote"))
        if span is not None:
            return {
                "context_message_id": turn.message_id,
                "context_quote": _end_of(turn.content[slice(*span)]),
            }
    return _last_answer(source)


# ── The whole message ───────────────────────────────────────────────


def _merge(text: str, excerpts: list[Excerpt]) -> list[Excerpt]:
    """Make one excerpt of those that lie in another, or that say the same again.

    So are two with only a space between them, as in "I'm in Rome" and "for work", and the
    sentences of one request, because "it has to fit a small flat" says nothing by itself.

    When the merged ones name different dates, none of them can be trusted.
    """
    groups: list[list[Excerpt]] = []
    for excerpt in sorted(excerpts, key=lambda e: (e.start, -e.end)):
        words = wording(text[excerpt.start:excerpt.end])
        for group in groups:
            outer = group[0]
            gap = text[outer.end:excerpt.start]
            if gap and not gap.strip(" ") and text[outer.end - 1] not in ".!?…" or (
                outer.is_request and excerpt.is_request and outer.end <= excerpt.start
                and not gap.strip() and excerpt.end - outer.start <= MESSAGE_CHUNK_CHARS
            ):
                group[0] = replace(
                    outer, end=excerpt.end,
                    passage=(outer.passage[0], max(outer.passage[1], excerpt.passage[1])),
                )
                group.append(excerpt)
                break
            if excerpt.end <= outer.end or (
                words and words == wording(text[outer.start:outer.end])
            ):
                group.append(excerpt)
                break
        else:
            groups.append([excerpt])

    merged: list[Excerpt] = []
    for group in groups:
        events = [e.event for e in group if e.event is not None]
        agreed = len({(e.start, e.end) for e in events}) == 1
        context = next((e for e in group if e.context_quote), group[0])
        outcome = next((e for e in group if e.outcome_quote), group[0])
        merged.append(replace(
            group[0],
            event=events[0] if agreed else None,
            context_message_id=context.context_message_id,
            context_quote=context.context_quote,
            outcome_message_id=outcome.outcome_message_id,
            outcome_quote=outcome.outcome_quote,
            is_alone=any(e.is_alone for e in group),
            is_confirmation=any(e.is_confirmation for e in group),
            quoted=tuple(part for e in group for part in e.quoted),
        ))
    return merged


def _propose_clear(text: str, excerpt: Excerpt) -> str | None:
    """Return the clear version the model gave for a note, or None if it gave none.

    A note made of several quotes gets their clear versions one after the other.
    Another model could take this step over: whatever it returns is checked next.
    """
    parts: dict[str, str | None] = {}
    for (start, end), clear in sorted(excerpt.quoted, key=lambda q: (q[0][0], -q[0][1])):
        words = f" {wording(text[start:end])} "
        if not any(words in f" {wording(other)} " for other in parts):
            parts[text[start:end]] = clear
    if not any(parts.values()):
        return None
    # A bare "correct" next to a full sentence says nothing more.
    return ". ".join(
        (c or quote).strip().rstrip(".") for quote, c in parts.items() if c or content_words(quote)
    )


def _fill_quotes(text: str, excerpt: Excerpt) -> str:
    """Return a note with only its quotes made clear, and the words around them kept.

    Of "correct, for eleven years now" a model may quote and fill in just "correct".
    """
    filled, end = "", excerpt.start
    for (start, stop), clear in sorted(excerpt.quoted, key=lambda q: (q[0][0], -q[0][1])):
        if start >= end:
            filled += text[end:start] + (clear or text[start:stop]).strip().rstrip(".")
            end = stop
    return (filled + text[end:excerpt.end]).strip()


def read_points(reply: dict) -> list[Point]:
    """Return the words a reply says point at something, each with what it could be."""
    raw, found = reply.get("points"), []
    for entry in raw if isinstance(raw, list) else []:
        names = entry.get("could_be") if isinstance(entry, dict) else None
        if isinstance(names, dict) and _text(entry, "word"):
            fitting = tuple(name for name, fits in names.items() if fits is not False)
            found.append(Point(_text(entry, "in"), _text(entry, "word"), fitting))
    return found


def _place_points(text: str, points: list[Point]) -> dict[int, tuple[str, ...]]:
    """Return what each word could be by where it stands in the message.

    A point whose surrounding words are not in the message counts if its word stands
    there only once.
    """
    placed: dict[int, tuple[str, ...]] = {}
    for point in points:
        near = find_quotes(text, point.near) or [(0, len(text))]
        places = [
            start for a, b in near for start, _ in places_of(text, point.word) if a <= start < b
        ]
        if point.near and near == [(0, len(text))] and len(places) != 1:
            continue
        for place in places[:1] if len(near) == 1 else places:
            if place in placed and len(places_of(text[slice(*near[0])], point.word)) > 1:
                place = next((p for p in places if p not in placed), place)
            placed.setdefault(place, point.names)
    return placed


def _make_clear(
    source: Source, excerpt: Excerpt, pasted: list[Span],
    points: dict[int, tuple[str, ...]], result: Extraction,
) -> Excerpt:
    """Give an excerpt its clear version, or the words that could mean several things.

    Never both. Where the model names several meanings and fills one in all the same,
    it contradicts itself, and the word stays open. So does one that a clear version
    decided without weighing it, although code sees a rival.
    """
    text = source.text
    said = text[excerpt.start:excerpt.end]
    earlier = [turn.content for turn in source.turns]
    before = text[:excerpt.end]
    sources = [
        (source.message_id, text),
        *((turn.message_id, turn.content) for turn in reversed(source.turns)),
        *((source.message_id, text[start:end]) for start, end in pasted),
    ]
    clear = _propose_clear(text, excerpt)
    if clear is not None and wording(clear) == wording(said):
        clear = None
    own = {at - excerpt.start: names for at, names in points.items() if excerpt.start <= at < excerpt.end}
    unclear = [
        word for word in read_unclear(said, own, sources, excerpt.start)
        if not is_told(text, excerpt.start + word.places[0], excerpt.end, word.meanings)
    ]
    if unclear:
        result.contradicted += clear is not None
        return replace(excerpt, unclear=tuple(unclear))
    if clear is None:
        return excerpt
    problem = clear_problem(clear, said, [*earlier, text], before=[*earlier, before])
    if problem in (NUMBER_MISSING, WORD_MISSING):
        whole = _fill_quotes(text, excerpt)
        if clear_problem(whole, said, [*earlier, text], before=[*earlier, before]) is None:
            clear, problem = whole, None
    if problem is None:
        return replace(excerpt, clear=clear)
    result.dropped_clear.append(problem)
    if problem == A_GUESS:
        word, names = rivals_of(clear, said, [*earlier, before])
        places = [start for start, _ in places_of(said, word)]
        # "Rust then. I'll use it for my game", when only the assistant spoke of Go.
        named = [name for name in names if content_words(name) <= content_words(before)]
        # A model that weighed them and left one had a reason that code cannot see.
        if places and not own.keys() & set(places) and len(named) != 1:
            unclear = read_unclear(said, {places[0]: tuple(names)}, sources, excerpt.start)
    if not unclear and changed_meaning(clear, said) is None:
        result.proposals.append(replace(excerpt, clear=clear))
    return replace(excerpt, unclear=tuple(unclear), is_refused=True)


def accept(result: Extraction, right: list[Excerpt]) -> None:
    """Take up the proposals that a second look found right."""
    known = {(e.start, e.end): e for e in result.excerpts}
    for excerpt in right:
        result.dropped_refused -= (excerpt.start, excerpt.end) not in known
        known[excerpt.start, excerpt.end] = excerpt
    result.excerpts = sorted(known.values(), key=lambda e: (e.start, e.end))


def _without(spans: list[Span], pasted: list[Span]) -> list[Span]:
    """Return what is left of some spans outside the pasted blocks."""
    for block_start, block_end in pasted:
        spans = [
            part
            for start, end in spans
            for part in ((start, min(end, block_start)), (max(start, block_end), end))
            if part[0] < part[1]
        ]
    return spans


def _whole_message(source: Source, pasted: list[Span]) -> list[Excerpt]:
    """Return everything the user typed, in pieces of whole sentences."""
    pieces: list[Excerpt] = []
    for left, right in _without(source.shown, pasted):
        for start, end in chunk_spans(source.text[left:right]):
            start, end = trim(source.text, left + start, left + end)
            if re.search(r"\w", source.text[start:end]):
                pieces.append(Excerpt(start, end, (start, end), **_last_answer(source)))
    return pieces


def _read_outcome(source: Source, note: dict, result: Extraction) -> dict[str, str]:
    """Return the words of the reply that say what came of a request, as fields of an Excerpt."""
    raw = _text(note, "outcome")
    if not raw.strip() or note.get("request") is not True:
        return {}
    span = source.reply and find_quote(source.reply.content, raw)
    if not span or span[1] - span[0] > OUTCOME_QUOTE_MAX_CHARS:
        result.dropped_outcomes += 1
        return {}
    return {
        "outcome_message_id": source.reply.message_id,
        "outcome_quote": source.reply.content[slice(*span)],
    }


def build(source: Source, reply: Reply, failed: bool) -> Extraction:
    """Turn a checked reply into the excerpts to store.

    `failed` says that a quote could not be found even when asked again. Then
    all that the user typed is stored as well, unless a pasted block could not be
    found either: pasted text must not become a note, and raw message search
    finds the message in any case.
    """
    text, result = source.text, Extraction()
    named, missing = find_pasted(text, reply.pasted)
    pasted = all_pasted(text, named)

    excerpts: list[Excerpt] = []
    for note in reply.notes.values():
        places = find_quotes(text, _text(note, "quote"))
        typed = [p for p in places if not any(a < p[1] and p[0] < b for a, b in pasted)]
        result.dropped_as_pasted += bool(places) and not typed
        for place in typed:
            span = keep_out(text, to_joints(text, *widen_quote(text, *place)), place, pasted)
            excerpts.append(Excerpt(
                *span,
                passage=keep_out(text, passage_around(text, *span), span, pasted),
                event=_read_event(text, span, note.get("event"), result.dropped_events),
                is_confirmation=note.get("is_confirmation") is True,
                quoted=((place, _text(note, "clear").strip() or None),),
                is_alone=note.get("alone") is not False,
                is_request=note.get("request") is True,
                **_read_context(source, note.get("context"), pasted),
                **_read_outcome(source, note, result),
            ))
    points = _place_points(text, reply.points)
    result.excerpts = [
        _make_clear(source, e, pasted, points, result) for e in _merge(text, excerpts)
    ]

    # What it points at has to be filled in or open between things that are known. A short
    # answer says it with what it answers. Otherwise nobody can tell later what it was about.
    is_answer = len(text.split()) <= SHORT_REPLY_MAX_WORDS
    kept = [
        e for e in result.excerpts
        if e.is_alone or e.clear or e.unclear or is_answer and e.context_quote
    ]
    gone = [e for e in result.excerpts if e not in kept]
    result.dropped_refused = sum(e.is_refused for e in gone)
    result.dropped_vague = len(gone) - result.dropped_refused
    result.excerpts = kept

    if failed and not missing:
        known = {wording(text[e.start:e.end]) for e in result.excerpts}
        result.excerpts += [
            piece for piece in _whole_message(source, pasted)
            if wording(text[piece.start:piece.end]) not in known
        ]
        result.fell_back = True
    elif failed:
        logger.warning("A quote and a pasted block were not found, keeping only the other quotes")
    return result
