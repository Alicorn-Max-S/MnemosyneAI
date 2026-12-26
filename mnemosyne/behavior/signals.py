"""Signs of a reaction that are not in the words: timing, repetition, starting over.

Pure functions, without a model. Each sign can mean nothing: a long gap can be lunch. So
they are hints for the reviewer, and validate.py limits what they can support.

Messages are numbered from 1, in the order of the conversation. Vectors come from the
caller, by the same numbers. A message without one is passed over.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from mnemosyne.config import (
    SIGNAL_GAP_BASELINE_MULTIPLE,
    SIGNAL_GAP_DEFAULT_BASELINE,
    SIGNAL_GAP_MAX_SECONDS,
    SIGNAL_GAP_MIN_GAPS,
    SIGNAL_GAP_MIN_SECONDS,
    SIGNAL_REPEAT_LOOKBACK,
    SIGNAL_REPEAT_MIN_WORDS,
    SIGNAL_REPEAT_SIMILARITY,
    SIGNAL_RESTART_SECONDS,
    SIGNAL_RESTART_SIMILARITY,
)
from mnemosyne.models import Message

LONG_GAP = "long_gap"
REPEATED_REQUEST = "repeated_request"
QUICK_RESTART = "quick_restart"
UNRESOLVED_END = "unresolved_end"

Vector = Sequence[float]


@dataclass(frozen=True)
class Signal:
    """Something that may show how the user took an answer."""

    kind: str
    message_number: int  # the user message it fired on
    detail: str          # for the reviewer; never holds words of a message
    caused_by: frozenset[str] = frozenset()  # kinds without which it would not have fired


@dataclass(frozen=True)
class NextSession:
    """The conversation that the user began after this one."""

    started_at: str
    vector: Vector | None  # of its first user message


def in_words(seconds: float) -> str:
    """Return a length of time as people say it: "40 s", "12 min", "3 h", "2 days"."""
    if seconds < 90:
        return f"{round(seconds)} s"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min"
    if seconds < 36 * 3600:
        return f"{round(seconds / 3600)} h"
    return f"{round(seconds / 86400)} days"


def seconds_between(earlier: str, later: str) -> float:
    """Return the seconds from one stored timestamp to another."""
    return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds()


def _likeness(a: Vector, b: Vector) -> float:
    """Return the cosine of two vectors of length 1."""
    return float(np.dot(a, b))


def _user_numbers(messages: Sequence[Message]) -> list[int]:
    """Return the numbers of the user's messages."""
    return [n for n, m in enumerate(messages, start=1) if m.role == "user"]


def long_gaps(messages: Sequence[Message]) -> list[Signal]:
    """Find replies that took the user far longer than usual in this conversation.

    They may have gone and fixed it themselves. Only the time from an answer to the next
    user message counts.
    """
    gaps = {
        n: seconds_between(before.created_at, message.created_at)
        for n, (before, message) in enumerate(zip(messages, messages[1:]), start=2)
        if before.role == "assistant" and message.role == "user"
    }
    usual = (
        statistics.median(gaps.values()) if len(gaps) >= SIGNAL_GAP_MIN_GAPS
        else SIGNAL_GAP_DEFAULT_BASELINE
    )
    shortest = max(SIGNAL_GAP_MIN_SECONDS, SIGNAL_GAP_BASELINE_MULTIPLE * usual)
    return [
        Signal(LONG_GAP, n, f"the user took {in_words(gap)} to reply")
        for n, gap in gaps.items() if shortest <= gap <= SIGNAL_GAP_MAX_SECONDS
    ]


def repeated_requests(
    messages: Sequence[Message], vectors: Mapping[int, Vector]
) -> list[Signal]:
    """Find user messages that say nearly the same as one shortly before.

    There has to be an answer between the two. Without one the user only sent it again.
    """
    users = _user_numbers(messages)
    found = []
    for i, n in enumerate(users):
        if n not in vectors or len(messages[n - 1].content.split()) < SIGNAL_REPEAT_MIN_WORDS:
            continue
        for earlier in reversed(users[max(i - SIGNAL_REPEAT_LOOKBACK, 0):i]):
            is_answered = any(m.role == "assistant" for m in messages[earlier:n - 1])
            if (
                is_answered and earlier in vectors
                and _likeness(vectors[n], vectors[earlier]) >= SIGNAL_REPEAT_SIMILARITY
            ):
                found.append(Signal(
                    REPEATED_REQUEST, n, f"nearly the same request as message {earlier}"
                ))
                break
    return found


def quick_restart(
    messages: Sequence[Message], vectors: Mapping[int, Vector], following: NextSession | None
) -> list[Signal]:
    """Find out whether the user soon asked much the same in a new conversation.

    Only that it happened is told. The words of the other conversation stay there.
    """
    if following is None or following.vector is None or not messages:
        return []
    gap = seconds_between(messages[-1].created_at, following.started_at)
    if not 0 <= gap <= SIGNAL_RESTART_SECONDS:
        return []
    for n in reversed(_user_numbers(messages)[-SIGNAL_REPEAT_LOOKBACK:]):
        if n in vectors and _likeness(vectors[n], following.vector) >= SIGNAL_RESTART_SIMILARITY:
            return [Signal(
                QUICK_RESTART, n,
                f"{in_words(gap)} after the end the user asked much the same in a new conversation",
            )]
    return []


def unresolved_end(
    messages: Sequence[Message], fired: Sequence[Signal], is_imported: bool
) -> list[Signal]:
    """Find out whether the conversation broke off while something was still open.

    That is right after a user message that a gap or a repetition fired on, or on a user
    message without an answer. An import leaves out replies without text, so there a
    missing answer says nothing.
    """
    users = _user_numbers(messages)
    if not users:
        return []
    last = users[-1]
    causes = frozenset(
        s.kind for s in fired
        if s.message_number == last and s.kind in (LONG_GAP, REPEATED_REQUEST)
    )
    is_unanswered = last == len(messages) and not is_imported
    if not causes and not is_unanswered:
        return []
    detail = "the conversation ends " + (
        "on this message, without an answer" if is_unanswered else "right after this message"
    )
    return [Signal(UNRESOLVED_END, last, detail, causes)]


def find_signals(
    messages: Sequence[Message], vectors: Mapping[int, Vector],
    following: NextSession | None = None, is_imported: bool = False,
) -> list[Signal]:
    """Return every signal of a conversation, in the order of its messages."""
    fired = long_gaps(messages) + repeated_requests(messages, vectors)
    fired += unresolved_end(messages, fired, is_imported)
    fired += quick_restart(messages, vectors, following)
    return sorted(fired, key=lambda s: s.message_number)


def independent_kinds(signals: Sequence[Signal]) -> set[str]:
    """Return the kinds that say something of their own.

    An unresolved end that is only there because of a repeated request is the same fact
    told twice.
    """
    kinds = {s.kind for s in signals}
    for signal in signals:
        if signal.caused_by and not kinds - signal.caused_by - {signal.kind}:
            kinds.discard(signal.kind)
    return kinds
