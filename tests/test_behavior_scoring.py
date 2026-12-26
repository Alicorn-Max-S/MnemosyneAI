"""How strong an inference is, and which ones become guidelines."""

from datetime import UTC, datetime, timedelta

import pytest

from mnemosyne.behavior.scoring import Candidate, Reaction, choose, lacks, must_leave, strength
from mnemosyne.config import BEHAVIOR_HALF_LIFE_DAYS, GUIDELINE_HALF_LIFE_DAYS

NOW = datetime(2026, 12, 26, tzinfo=UTC)
EXPLICIT, CLEAR, INFERRED, IMPLICIT = (
    "explicit_feedback", "clear_reaction", "inferred_reaction", "implicit_signal",
)


def reactions(
    count: int, confirmation: str = EXPLICIT, days_ago: float = 0, session: str | None = None,
    contexts: tuple[str, ...] = ("coding", "research"), standing: bool = False, name: str = "s",
) -> list[Reaction]:
    """Return reactions, each in a session of its own unless one is given."""
    return [
        Reaction(session or f"{name}{days_ago}{i}", confirmation, NOW - timedelta(days=days_ago),
                 contexts[i % len(contexts)], standing)
        for i in range(count)
    ]


@pytest.mark.parametrize(("supports", "against", "half_life", "expected"), [
    (reactions(1), [], BEHAVIOR_HALF_LIFE_DAYS, 0.393),
    (reactions(1, standing=True), [], BEHAVIOR_HALF_LIFE_DAYS, 0.700),
    (reactions(2), [], BEHAVIOR_HALF_LIFE_DAYS, 0.632),
    (reactions(3), [], BEHAVIOR_HALF_LIFE_DAYS, 0.777),
    (reactions(2, CLEAR), [], BEHAVIOR_HALF_LIFE_DAYS, 0.551),
    (reactions(3, CLEAR), [], BEHAVIOR_HALF_LIFE_DAYS, 0.699),
    (reactions(4, INFERRED), [], BEHAVIOR_HALF_LIFE_DAYS, 0.632),
    (reactions(3, session="one"), [], BEHAVIOR_HALF_LIFE_DAYS, 0.393),
    (reactions(3), reactions(1, name="c"), BEHAVIOR_HALF_LIFE_DAYS, 0.528),
    (reactions(3, days_ago=45), [], BEHAVIOR_HALF_LIFE_DAYS, 0.528),
    (reactions(3, days_ago=90), [], BEHAVIOR_HALF_LIFE_DAYS, 0.313),
    (reactions(3, days_ago=90), [], GUIDELINE_HALF_LIFE_DAYS, 0.654),
])
def test_the_worked_examples_of_the_spec(supports, against, half_life, expected):
    assert strength(supports, against, NOW, half_life) == pytest.approx(expected, abs=0.0005)


def test_one_session_counts_with_its_best_reaction():
    mixed = reactions(1, IMPLICIT, session="one") + reactions(1, CLEAR, session="one")
    assert strength(mixed, [], NOW) == strength(reactions(1, CLEAR), [], NOW)
    assert strength([], [], NOW) == 0.0


@pytest.mark.parametrize(("against", "floor_holds"), [
    (reactions(1, CLEAR, name="c"), True),                 # not said outright
    (reactions(1, EXPLICIT, days_ago=20, name="c"), True),  # before the instruction
    (reactions(1, EXPLICIT, name="c"), False),
])
def test_a_standing_instruction_holds_until_the_user_says_otherwise(against, floor_holds):
    found = strength(reactions(1, days_ago=10, standing=True), against, NOW)
    assert (found == pytest.approx(0.7)) is floor_holds


@pytest.mark.parametrize(("supports", "against", "missing"), [
    (reactions(2), [], []),
    (reactions(1, standing=True), [], []),
    (reactions(2, days_ago=6), [], ["strength"]),
    (reactions(3, contexts=("coding",)), [], ["contexts"]),
    (reactions(1), [], ["strength", "sessions", "contexts"]),
    (reactions(9, IMPLICIT), [], ["only signals"]),
    (reactions(3), reactions(1, name="c"), ["strength"]),
])
def test_what_an_inference_lacks_to_become_a_guideline(supports, against, missing):
    assert lacks(supports, against, NOW) == missing


@pytest.mark.parametrize(("supported_ago", "contradicted_ago", "leaves"), [
    (730, None, False),   # two years of silence
    (740, 730, False),    # contradicted on day 10, and silent since
    (200, 0, True),       # contradicted on day 200
])
def test_a_guideline_leaves_on_contradiction_and_not_on_silence(
    supported_ago, contradicted_ago, leaves
):
    against = [] if contradicted_ago is None else reactions(1, days_ago=contradicted_ago, name="c")
    assert must_leave(reactions(3, days_ago=supported_ago), against) is leaves


def test_support_after_a_contradiction_counts_in_the_same_cycle():
    old, against = reactions(3, days_ago=200), reactions(1, days_ago=5, name="c")
    assert must_leave(old, against)
    assert not must_leave(old + reactions(2, name="new"), against)


def _candidate(name: str, supports: list[Reaction], is_guideline: bool = False, against=()) -> Candidate:
    return Candidate(name, supports, list(against), is_guideline)


def test_the_strongest_ten_and_stronger_ones_push_out_an_old_one():
    old = _candidate("old", reactions(2, days_ago=300), is_guideline=True)
    assert [(c.id, c.is_stale) for c in choose([old], NOW)] == [("old", True)]
    nine = [_candidate(f"n{i}", reactions(3)) for i in range(9)]
    assert [c.id for c in choose([old, *nine], NOW)] == [*(f"n{i}" for i in range(9)), "old"]
    ten = [*nine, _candidate("n9", reactions(3))]
    assert "old" not in [c.id for c in choose([old, *ten], NOW)]


def test_an_active_guideline_that_lost_its_support_goes():
    assert choose([_candidate("a", reactions(1), is_guideline=True)], NOW) == []
