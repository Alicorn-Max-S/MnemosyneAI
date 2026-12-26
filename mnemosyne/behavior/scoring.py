"""How strong an inference is, and which inferences are core guidelines.

Pure functions over dates and kinds of evidence. Nothing a model says is used as a score.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from mnemosyne.behavior.validate import EXPLICIT, IMPLICIT
from mnemosyne.config import (
    BEHAVIOR_CONFIRMATION_WEIGHTS,
    BEHAVIOR_CONTRADICTION_WEIGHT,
    BEHAVIOR_HALF_LIFE_DAYS,
    BEHAVIOR_STRENGTH_RATE,
    GUIDELINE_ENTER,
    GUIDELINE_EXIT,
    GUIDELINE_HALF_LIFE_DAYS,
    GUIDELINE_MAX,
    GUIDELINE_MIN_CONTEXTS,
    GUIDELINE_MIN_SESSIONS,
    GUIDELINE_STALE_DAYS,
    STANDING_INSTRUCTION_FLOOR,
)
from mnemosyne.models import BehavioralNote

# What an inference lacks to become a guideline
LACKS_STRENGTH = "strength"
LACKS_SESSIONS = "sessions"
LACKS_CONTEXTS = "contexts"
ONLY_SIGNALS = "only signals"


@dataclass(frozen=True)
class Reaction:
    """What a direct note weighs as evidence."""

    session_id: str | None
    confirmation: str
    at: datetime
    context: str | None = None
    is_standing: bool = False

    @classmethod
    def of(cls, note: BehavioralNote) -> "Reaction":
        """Return a direct note as evidence."""
        return cls(
            note.session_id, note.confirmation, datetime.fromisoformat(note.created_at),
            note.context, note.is_standing_instruction,
        )


@dataclass(frozen=True)
class Candidate:
    """An active universal inference with its evidence."""

    id: str
    supports: Sequence[Reaction]
    contradicts: Sequence[Reaction]
    is_guideline: bool


@dataclass(frozen=True)
class Chosen:
    """A guideline. Their order is their rank."""

    id: str
    strength: float
    is_stale: bool


def recency(at: datetime, now: datetime, half_life: float) -> float:
    """Return what is left of a reaction's weight. One from after `now` has all of it."""
    age_days = max((now - at).total_seconds() / 86_400, 0.0)
    return 0.5 ** (age_days / half_life)


def weight(reaction: Reaction, now: datetime, half_life: float = BEHAVIOR_HALF_LIFE_DAYS) -> float:
    """Return how much one reaction says today."""
    return BEHAVIOR_CONFIRMATION_WEIGHTS[reaction.confirmation] * recency(reaction.at, now, half_life)


def _total(reactions: Sequence[Reaction], now: datetime, half_life: float) -> float:
    """Add up the best reaction of each session, so that one bad afternoon makes no rule."""
    best: dict[str | None, float] = {}
    for reaction in reactions:
        best[reaction.session_id] = max(
            best.get(reaction.session_id, 0.0), weight(reaction, now, half_life)
        )
    return sum(best.values())


def _still_stands(supports: Sequence[Reaction], contradicts: Sequence[Reaction]) -> bool:
    """Whether the user stated it as a rule and has not said otherwise since."""
    stated = max((r.at for r in supports if r.is_standing), default=None)
    return stated is not None and not any(
        r.confirmation == EXPLICIT and r.at > stated for r in contradicts
    )


def strength(
    supports: Sequence[Reaction], contradicts: Sequence[Reaction], now: datetime,
    half_life: float = BEHAVIOR_HALF_LIFE_DAYS,
) -> float:
    """Return how sure an inference is, from 0 to 1.

    `half_life` is GUIDELINE_HALF_LIFE_DAYS while the inference is a guideline.
    """
    net = _total(supports, now, half_life) - (
        BEHAVIOR_CONTRADICTION_WEIGHT * _total(contradicts, now, half_life)
    )
    found = 1.0 - math.exp(-BEHAVIOR_STRENGTH_RATE * max(0.0, net))
    return max(found, STANDING_INSTRUCTION_FLOOR) if _still_stands(supports, contradicts) else found


def _support_lacks(supports: Sequence[Reaction]) -> list[str]:
    """Return what the support lacks, however strong it is."""
    missing = []
    if not any(r.is_standing for r in supports):
        if len({r.session_id for r in supports}) < GUIDELINE_MIN_SESSIONS:
            missing.append(LACKS_SESSIONS)
        if len({r.context for r in supports}) < GUIDELINE_MIN_CONTEXTS:
            missing.append(LACKS_CONTEXTS)
    if all(r.confirmation == IMPLICIT for r in supports):
        missing.append(ONLY_SIGNALS)
    return missing


def lacks(
    supports: Sequence[Reaction], contradicts: Sequence[Reaction], now: datetime
) -> list[str]:
    """Return what keeps an inference from becoming a guideline, [] if nothing does."""
    is_weak = strength(supports, contradicts, now) < GUIDELINE_ENTER
    return [LACKS_STRENGTH] * is_weak + _support_lacks(supports)


def must_leave(supports: Sequence[Reaction], contradicts: Sequence[Reaction]) -> bool:
    """Whether the evidence against a guideline outweighs it.

    Measured on the day of the newest contradiction, and not today: a guideline that works
    ends the complaints behind it, so silence says nothing. What came after that day counts
    in full.
    """
    if not contradicts:
        return False
    day = max(r.at for r in contradicts)
    return strength(supports, contradicts, day, GUIDELINE_HALF_LIFE_DAYS) < GUIDELINE_EXIT


def choose(candidates: Sequence[Candidate], now: datetime) -> list[Chosen]:
    """Return the guidelines, the strongest first, GUIDELINE_MAX at most.

    All that qualify are compared at a guideline's half-life, also one that enters now.
    Otherwise its strength and rank would jump in the next cycle without any news.
    """
    found = []
    for item in candidates:
        if item.is_guideline:
            is_out = _support_lacks(item.supports) or must_leave(item.supports, item.contradicts)
        else:
            is_out = lacks(item.supports, item.contradicts, now)
        if not is_out:
            newest = max(r.at for r in item.supports)
            found.append(Chosen(
                item.id,
                strength(item.supports, item.contradicts, now, GUIDELINE_HALF_LIFE_DAYS),
                is_stale=now - newest > timedelta(days=GUIDELINE_STALE_DAYS),
            ))
    return sorted(found, key=lambda c: (-c.strength, c.id))[:GUIDELINE_MAX]
