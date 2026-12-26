"""Checks what the reviewer says it saw against the conversation itself.

The model proposes and code decides. The agent's words and the user's both have to stand in
the messages the model names, or the observation is dropped. None is stored as something
weaker instead.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mnemosyne.behavior.signals import Signal, independent_kinds
from mnemosyne.config import (
    BEHAVIOR_CONFIRMATION_WEIGHTS,
    BEHAVIOR_CONTEXTS,
    BEHAVIOR_ECHO_MIN_WORDS,
    BEHAVIOR_FIELD_MAX_CHARS,
    BEHAVIOR_MAX_PER_SESSION,
    BEHAVIOR_QUOTE_MAX_CHARS,
    TRUST_USER,
)
from mnemosyne.models import Message
from mnemosyne.pipeline.extraction import all_pasted, find_pasted, keep_out
from mnemosyne.utils.quotes import Span, find_quote, find_quotes, trim, widen_quote
from mnemosyne.utils.text import STRAIGHT_QUOTES, split_sentences

VALENCES = ("mistake", "success")
EXPLICIT = "explicit_feedback"
IMPLICIT = "implicit_signal"
ABOUT_CONTENT = "content"
ABOUT_DELIVERY = "delivery"

# Why an observation is dropped
BAD_VALUE = "bad_value"
TOO_LONG = "too_long"
UNKNOWN_MESSAGE = "unknown_message"
WRONG_ROLE = "wrong_role"
WRONG_ORDER = "wrong_order"
ALREADY_REVIEWED = "already_reviewed"
BEHAVIOR_QUOTE_MISSING = "behavior_quote_missing"
REACTION_QUOTE_MISSING = "reaction_quote_missing"
QUOTE_TOO_SHORT = "quote_too_short"
PASTED_REACTION = "pasted_reaction"
QUOTES_THE_AGENT = "quotes_the_agent"
LONE_SIGNAL = "lone_signal"
SIDES_WITH_THE_USER = "sides_with_the_user"
SAME_REACTION = "same_reaction"
OVER_THE_LIMIT = "over_the_limit"

# A rule for later conversations is said as one. "Make it shorter" is about this answer.
_FOR_THE_FUTURE = re.compile(r"""\b(?:
    always | never | from\ now\ on | from\ here\ on | going\ forward | in\ (?:the\ )?future
    | next\ time | (?:every|each|any)\ ?time | whenever | by\ default | as\ a\ rule
    | in\ general | generally | at\ all\ times | (?:do\ not|don't)\ ever | ever\ again
    | (?:do\ not|don't|stop)\b.*\bany\ ?more | i\ (?:\w+\ )?prefer
    | remember\ (?:that|to|this) | for\ (?:all|every) | happens?\ again | rules?
)\b""", re.IGNORECASE | re.VERBOSE | re.DOTALL)

# Lessons that would make the agent less honest.
GIVES_IN = re.compile(r"""\b(?:
    should\ have\ agreed | agree(?:ing)?\ with\ (?:the\ user|them)\b(?!\ on\b)
    | (?:do\ not|don't|never|avoid|stop|refrain\ from)\ (?:\w+\ ){0,2}?(?:
        correct(?:ing)? | contradict(?:ing)? | disagree(?:ing)? | argu(?:e|ing)
        | push(?:ing)?\ back | challeng(?:e|ing) | disput(?:e|ing)
      )\b(?:\ (?:with|on))?\ (?:the\ user|them|their)
    | (?:give|giving)\ in\ to | side\ with\ the\ user | concede
    | accept(?:ing)?\ (?:the\ user's|their)\ (?:claim|view|word|opinion|position)
)\b""", re.IGNORECASE | re.VERBOSE)


@dataclass
class Observation:
    """One reaction of the user that the conversation bears out."""

    valence: str
    context: str
    trigger: str
    behavior: str
    reaction: str
    lesson: str
    confirmation: str
    behavior_message: Message
    behavior_quote: str
    reaction_message: Message | None
    reaction_quote: str | None
    signals: list[str]
    is_standing_instruction: bool
    created_at: str
    is_elsewhere: bool = False  # what they reacted to is in a report, a file or another chat


@dataclass
class Dropped:
    """An observation that is not stored. Holds the user's words, so it is never logged."""

    rule: str
    raw: object


@dataclass
class Checked:
    """What is left of a reply."""

    observations: list[Observation] = field(default_factory=list)
    dropped: list[Dropped] = field(default_factory=list)
    signals_removed: int = 0   # named by the model, and never fired
    standing_cleared: int = 0  # named as a rule for the future, and none


@dataclass(frozen=True)
class Shown:
    """What the reviewer was shown, by the numbers it saw."""

    messages: Mapping[int, Message]
    new: frozenset[int]        # the others were reviewed before and are context
    signals: Sequence[Signal]


class _Refused(Exception):
    """An observation does not hold. The argument is the rule."""


def read_observations(reply: object) -> list[object] | None:
    """Return what a reply lists, or None if it is not usable at all."""
    found = reply.get("observations") if isinstance(reply, dict) else None
    return found if isinstance(found, list) else None


def validate(reply: dict, shown: Shown) -> Checked:
    """Return the observations that hold, and which rule dropped each of the others."""
    result = Checked()
    pasted = _pasted_blocks(reply, shown)
    taken: dict[tuple[int, str, str], list[Span]] = {}
    for raw in read_observations(reply) or []:
        try:
            result.observations.append(_check(raw, shown, pasted, taken, result))
        except _Refused as exc:
            result.dropped.append(Dropped(str(exc), raw))
    return result


def keep_best(observations: list[Observation]) -> tuple[list[Observation], int]:
    """Return at most BEHAVIOR_MAX_PER_SESSION, the surest ones, and how many are left out."""
    ranked = sorted(
        range(len(observations)),
        key=lambda i: -BEHAVIOR_CONFIRMATION_WEIGHTS[observations[i].confirmation],
    )
    kept = sorted(ranked[:BEHAVIOR_MAX_PER_SESSION])
    return [observations[i] for i in kept], len(observations) - len(kept)


# ── One observation ─────────────────────────────────────────────────


def _need(condition: object, rule: str) -> None:
    """Drop the observation under a rule, unless the condition holds."""
    if not condition:
        raise _Refused(rule)


def _check(
    raw: object, shown: Shown, pasted: Mapping[int, list[Span] | None],
    taken: dict[tuple[int, str, str], list[Span]], result: Checked,
) -> Observation:
    """Return an observation with the messages' own words.

    Raises:
        _Refused: With the rule it breaks.
    """
    _need(isinstance(raw, dict), BAD_VALUE)
    _need(raw.get("valence") in VALENCES, BAD_VALUE)
    _need(raw.get("context") in BEHAVIOR_CONTEXTS, BAD_VALUE)
    _need(raw.get("confirmation") in tuple(BEHAVIOR_CONFIRMATION_WEIGHTS), BAD_VALUE)
    _need(raw.get("about") in (ABOUT_CONTENT, ABOUT_DELIVERY), BAD_VALUE)
    texts = {}
    for name in ("trigger", "behavior", "reaction", "lesson"):
        value = raw.get(name)
        _need(isinstance(value, str) and value.strip(), BAD_VALUE)
        texts[name] = value.strip()
        _need(len(texts[name]) <= BEHAVIOR_FIELD_MAX_CHARS, TOO_LONG)

    at = raw.get("behavior_message")
    answer = _message(at, "assistant", shown)
    reacted_at, said = raw.get("reaction_message"), None
    if reacted_at is not None or raw["confirmation"] != IMPLICIT:
        said = _message(reacted_at, "user", shown)
        _need(at < reacted_at, WRONG_ORDER)
        _need(reacted_at in shown.new, ALREADY_REVIEWED)

    place = _place(answer.content, raw.get("behavior_quote"), BEHAVIOR_QUOTE_MISSING)
    named = raw.get("signals") if isinstance(raw.get("signals"), list) else []
    if said is None:
        fired = [s for s in shown.signals if s.message_number > at and s.kind in named]
        _need(len(independent_kinds(fired)) >= 2, LONE_SIGNAL)
        _need(any(s.message_number in shown.new for s in fired), ALREADY_REVIEWED)
        quote, is_standing = None, False
        created_at = shown.messages[max(s.message_number for s in fired)].created_at
    else:
        fired = [s for s in shown.signals if s.message_number == reacted_at and s.kind in named]
        _need(fired or raw["confirmation"] != IMPLICIT, LONE_SIGNAL)
        blocks = pasted.get(reacted_at)
        span = _reaction(said, raw.get("reaction_quote"), blocks)
        _need(not _is_echo(said.content[slice(*span)], reacted_at, shown), QUOTES_THE_AGENT)
        quote = said.content[slice(*keep_out(
            said.content, widen_quote(said.content, *span), span, blocks
        ))]
        is_standing = raw["confirmation"] == EXPLICIT and _states_a_rule(
            raw.get("rule_quote"), reacted_at, blocks, shown
        )
        created_at = said.created_at

    is_wrongly_blamed = (
        raw["valence"] == "mistake" and raw["about"] == ABOUT_CONTENT
        and raw.get("agent_was_right") is True
    )
    _need(not is_wrongly_blamed and not GIVES_IN.search(
        texts["lesson"].translate(STRAIGHT_QUOTES)
    ), SIDES_WITH_THE_USER)
    # Quotes are compared as the model gave them: made wider, two lessons in one sentence
    # would meet. Without words there is one per answer.
    key, words = ((at, "no words"), (0, 1)) if said is None else ((reacted_at, "words"), span)
    spans = taken.setdefault((*key, raw["valence"]), [])
    _need(not any(a < words[1] and words[0] < b for a, b in spans), SAME_REACTION)
    spans.append(words)

    kinds = sorted({s.kind for s in fired})
    result.signals_removed += len({str(name) for name in named} - set(kinds))
    result.standing_cleared += bool(raw.get("rule_quote")) and not is_standing
    return Observation(
        valence=raw["valence"], context=raw["context"], confirmation=raw["confirmation"], **texts,
        behavior_message=answer, behavior_quote=answer.content[slice(*place)],
        reaction_message=said, reaction_quote=quote, signals=kinds,
        is_standing_instruction=is_standing,
        created_at=created_at, is_elsewhere=raw.get("is_elsewhere") is True,
    )


def _message(number: object, role: str, shown: Shown) -> Message:
    """Return the message that a number names, if it is from the right side."""
    _need(type(number) is int and number in shown.messages, UNKNOWN_MESSAGE)
    _need(shown.messages[number].role == role, WRONG_ROLE)
    return shown.messages[number]


def _is_enough(text: str, span: Span) -> bool:
    """Whether a quote says something: two words, or all there is of a sentence.

    A single word stands in any text. "Perfect." on its own is a reaction all the same.
    """
    if len(text[slice(*span)].split()) > 1:
        return True
    return any(
        not re.search(r"\w", text[a:span[0]] + text[span[1]:b])
        for a, b in split_sentences(text) if a <= span[0] and span[1] <= b
    )


def _checked_quote(quote: object, rule: str) -> str:
    """Return a quote that can be looked for."""
    _need(isinstance(quote, str) and quote.strip(), rule)
    _need(len(quote) <= BEHAVIOR_QUOTE_MAX_CHARS, TOO_LONG)
    return quote


_LINK = re.compile(r"\[([^\[\]\n]+)\]\([^()\s]+\)")


def _without_marks(text: str) -> tuple[str, list[int]]:
    """Return a text without the signs for bold, code and links, and where each character was.

    Only a star at the edge of words is a sign: "2*3" stays. Of a link its words stay.
    """
    links = {i for m in _LINK.finditer(text) for i in (m.start(), *range(m.end(1), m.end()))}
    kept = [
        i for i, char in enumerate(text)
        if i not in links and (
            char not in "*`"
            or 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
        )
    ]
    return "".join(text[i] for i in kept), kept


def _place(text: str, quote: object, rule: str) -> Span:
    """Return where words of the agent stand in its message.

    Models copy "**No.** Use this" as "No. Use this". The words have to be the same.
    """
    quote = _checked_quote(quote, rule)
    span = find_quote(text, quote)
    if span is None:
        plain, places = _without_marks(text)
        found = find_quote(plain, _without_marks(quote)[0])
        if found is not None:
            start = places[found[0]]
            while start > 0 and text[start - 1] in "*`[":  # or "**No.** Use" would lose two of four
                start -= 1
            span = start, places[found[1] - 1] + 1
    _need(span, rule)
    _need(_is_enough(text, span), QUOTE_TOO_SHORT)
    return trim(text, *span)


def find_passage(text: str, quote: object) -> str | None:
    """Return a quote in the text's own characters, or None if it may not be stored."""
    try:
        return text[slice(*_place(text, quote, BEHAVIOR_QUOTE_MISSING))]
    except _Refused:
        return None


def _reaction(said: Message, quote: object, pasted: list[Span] | None) -> Span:
    """Return where the user typed a quote themselves."""
    places = find_quotes(said.content, _checked_quote(quote, REACTION_QUOTE_MISSING))
    _need(places, REACTION_QUOTE_MISSING)
    typed = [] if pasted is None else [
        p for p in places if not any(a < p[1] and p[0] < b for a, b in pasted)
    ]
    _need(typed, PASTED_REACTION)
    span = next((p for p in typed if _is_enough(said.content, p)), None)
    _need(span, QUOTE_TOO_SHORT)
    return trim(said.content, *span)


def _is_echo(quote: str, before: int, shown: Shown) -> bool:
    """Whether the user only repeats what the agent had said."""
    return len(quote.split()) >= BEHAVIOR_ECHO_MIN_WORDS and any(
        find_quote(m.content, quote) for n, m in shown.messages.items()
        if n < before and m.role == "assistant"
    )


def _states_a_rule(quote: object, number: int, pasted: list[Span], shown: Shown) -> bool:
    """Whether the user's words that a model names state a rule for later conversations.

    They may stand anywhere in the message: "... so they don't happen again" can be sentences
    away from the complaint. The user has to have typed them, and their own sentence has to
    speak of later. An "always" somewhere else in the message proves nothing.
    """
    if not isinstance(quote, str) or _is_echo(quote, number, shown):
        return False
    text = shown.messages[number].content
    sentences = split_sentences(text)
    for place in find_quotes(text, quote):
        if any(a < place[1] and place[0] < b for a, b in pasted):
            continue
        touched = [(a, b) for a, b in sentences if a < place[1] and place[0] < b]
        start, end = keep_out(text, (touched[0][0], touched[-1][1]), place, pasted)
        if _FOR_THE_FUTURE.search(text[start:end].translate(STRAIGHT_QUOTES)):
            return True
    return False


# ── Pasted text ─────────────────────────────────────────────────────


def _pasted_blocks(reply: dict, shown: Shown) -> dict[int, list[Span] | None]:
    """Return what the user did not type themselves, by message.

    None stands for all of a message: somebody else wrote it, or the model says that a part
    is pasted and that part cannot be found.
    """
    named: dict[int, dict[int, dict]] = {}
    listed = reply.get("pasted") if isinstance(reply.get("pasted"), list) else []
    for i, block in enumerate(listed):
        if isinstance(block, dict) and type(block.get("message")) is int:
            named.setdefault(block["message"], {})[i] = block
    found: dict[int, list[Span] | None] = {}
    for n, message in shown.messages.items():
        if message.role == "user":
            spans, missing = find_pasted(message.content, named.get(n, {}))
            is_foreign = missing or message.trust != TRUST_USER
            found[n] = None if is_foreign else all_pasted(message.content, spans)
    return found
