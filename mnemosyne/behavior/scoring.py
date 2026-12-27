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
    """An active inference with its evidence: a universal one, or one the user confirmed."""

    id: str
    supports: Sequence[Reaction]
    contradicts: Sequence[Reaction]
    is_guideline: bool
    is_confirmed: bool = False


@dataclass(frozen=True)
class Chosen:
    """A guideline. Their order is their rank."""

    id: str
    strength: float
    is_stale: bool


def recency(at: datetime, day: datetime, half_life: float) -> float:
    """Return what is left of a reaction's weight on a day. A later one has all of it."""
    age_days = max((day - at).total_seconds() / 86_400, 0.0)
    return 0.5 ** (age_days / half_life)


def weight(reaction: Reaction, now: datetime) -> float:
    """Return how much one reaction says by itself today. Only search ranks by this."""
    return BEHAVIOR_CONFIRMATION_WEIGHTS[reaction.confirmation] * recency(
        reaction.at, now, BEHAVIOR_HALF_LIFE_DAYS
    )


def _total(reactions: Sequence[Reaction], day: datetime | None = None) -> float:
    """Add up the best reaction of each session, so that one bad afternoon makes no rule.

    In full, or as much as was left of each on a day.
    """
    best: dict[str | None, float] = {}
    for reaction in reactions:
        left = 1.0 if day is None else recency(reaction.at, day, GUIDELINE_HALF_LIFE_DAYS)
        best[reaction.session_id] = max(
            best.get(reaction.session_id, 0.0),
            BEHAVIOR_CONFIRMATION_WEIGHTS[reaction.confirmation] * left,
        )
    return sum(best.values())


def _still_stands(supports: Sequence[Reaction], contradicts: Sequence[Reaction]) -> bool:
    """Whether the user stated it as a rule and has not said otherwise since."""
    stated = max((r.at for r in supports if r.is_standing), default=None)
    return stated is not None and not any(
        r.confirmation == EXPLICIT and r.at > stated for r in contradicts
    )


def is_confirmed(contradicts: Sequence[Reaction], confirmed_at: str | None) -> bool:
    """Whether the user said that an inference always holds, and has set no other rule since.

    A complaint about one answer does not undo that. The user can dismiss it.
    """
    if confirmed_at is None:
        return False
    at = datetime.fromisoformat(confirmed_at)
    return not any(r.is_standing and r.at > at for r in contradicts)


def strength(supports: Sequence[Reaction], contradicts: Sequence[Reaction]) -> float:
    """Return how sure an inference is, from 0 to 1.

    Time alone changes nothing: once an agent does as the user likes, the complaints end,
    so silence is no sign of a changed mind. Age counts only where something speaks against
    the inference, since then the question is which of the two is newer. It counts as much as
    the contradiction does: after an explicit one, support has only what was left of it on
    that day, and a vague one cannot undo a year of clear words. Of several contradictions
    the day that hurts most decides, so that another one never makes an inference stronger.
    """
    full = net = _total(supports)
    for day in {r.at for r in contradicts}:
        against = _total([r for r in contradicts if r.at <= day], day)
        aged = full - (full - _total(supports, day)) * min(against, 1.0)
        net = min(net, aged - BEHAVIOR_CONTRADICTION_WEIGHT * against)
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
    supports: Sequence[Reaction], contradicts: Sequence[Reaction], is_guideline: bool = False,
) -> list[str]:
    """Return what keeps an inference from being a guideline, [] if nothing does.

    One that is a guideline already may be a little weaker, so that none flickers in and out.
    """
    needed = GUIDELINE_EXIT if is_guideline else GUIDELINE_ENTER
    return [LACKS_STRENGTH] * (strength(supports, contradicts) < needed) + _support_lacks(supports)


def choose(candidates: Sequence[Candidate], now: datetime) -> list[Chosen]:
    """Return the guidelines, the strongest first.

    What the user confirmed is always one, as strong as a rule they stated at least. Of the
    others there are GUIDELINE_MAX at most, so that nothing confirmed costs one its place.
    Of two that are equally strong the one with newer support goes first. `now` only
    decides which have had no support for a while.
    """
    found, confirmed = [], set()
    for item in candidates:
        if item.is_confirmed or not lacks(item.supports, item.contradicts, item.is_guideline):
            newest = max((r.at for r in item.supports), default=now)
            is_stale = now - newest > timedelta(days=GUIDELINE_STALE_DAYS)
            sure = strength(item.supports, item.contradicts)
            if item.is_confirmed:
                confirmed.add(item.id)
                sure = max(sure, STANDING_INSTRUCTION_FLOOR)
            found.append((newest, Chosen(item.id, sure, is_stale)))
    # Rounded, or the order of adding up would decide a tie.
    found.sort(key=lambda f: (-round(f[1].strength, 9), -f[0].timestamp(), f[1].id))
    others = [chosen.id for _, chosen in found if chosen.id not in confirmed]
    kept = confirmed.union(others[:GUIDELINE_MAX])
    return [chosen for _, chosen in found if chosen.id in kept]
