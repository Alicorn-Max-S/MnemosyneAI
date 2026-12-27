"""How strong an inference is, and which ones become guidelines."""

import random
from datetime import UTC, datetime, timedelta

import pytest

from mnemosyne.behavior.scoring import Candidate, Reaction, choose, is_confirmed, lacks, strength
from mnemosyne.config import GUIDELINE_MAX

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


@pytest.mark.parametrize(("supports", "against", "expected"), [
    (reactions(1), [], 0.393),
    (reactions(1, standing=True), [], 0.700),
    (reactions(2), [], 0.632),
    (reactions(3), [], 0.777),
    (reactions(2, CLEAR), [], 0.551),
    (reactions(3, CLEAR), [], 0.699),
    (reactions(4, INFERRED), [], 0.632),
    (reactions(3, session="one"), [], 0.393),
    # Age alone is nothing.
    (reactions(3, days_ago=90), [], 0.777),
    (reactions(2, days_ago=500), [], 0.632),
    # Against a contradiction it counts, as much as the contradiction does.
    (reactions(3), reactions(1, name="c"), 0.528),
    (reactions(3, days_ago=90), reactions(1, name="c"), 0.267),
    (reactions(3, days_ago=490), reactions(1, days_ago=400, name="c"), 0.267),  # and silence since
    (reactions(4, days_ago=90), reactions(1, INFERRED, name="c"), 0.736),
    (reactions(4, days_ago=365), reactions(1, INFERRED, name="c"), 0.581),
    (reactions(4, days_ago=365), reactions(1, IMPLICIT, name="c"), 0.762),
    (reactions(4, days_ago=365), reactions(1, name="c"), 0.0),
    # What the user said since then counts in full.
    (reactions(3, days_ago=1), reactions(1, days_ago=400, name="c"), 0.528),
    (reactions(4, days_ago=1), reactions(1, days_ago=400, name="c"), 0.713),
])
def test_the_worked_examples_of_the_spec(supports, against, expected):
    assert strength(supports, against) == pytest.approx(expected, abs=0.0006)


def test_one_session_counts_with_its_best_reaction():
    mixed = reactions(1, IMPLICIT, session="one") + reactions(1, CLEAR, session="one")
    assert strength(mixed, []) == strength(reactions(1, CLEAR), [])
    assert strength([], []) == 0.0


def test_another_contradiction_never_helps_and_more_support_never_hurts():
    chance = random.Random(1)
    kinds = (EXPLICIT, CLEAR, INFERRED, IMPLICIT)

    def _some(name: str, most: int) -> list[Reaction]:
        return [r for i in range(chance.randint(0, most)) for r in reactions(
            1, chance.choice(kinds), days_ago=chance.randint(0, 900),
            session=f"{name}{chance.randint(0, 5)}")]

    for _ in range(2000):
        supports, against = _some("s", 6), _some("c", 4)
        found = strength(supports, against)
        assert strength(supports, against + _some("c", 2)) <= found + 1e-9
        assert strength(supports + _some("s", 2), against) >= found - 1e-9


@pytest.mark.parametrize(("against", "floor_holds"), [
    (reactions(1, CLEAR, name="c"), True),                 # not said outright
    (reactions(1, EXPLICIT, days_ago=20, name="c"), True),  # before the instruction
    (reactions(1, EXPLICIT, name="c"), False),
])
def test_a_standing_instruction_holds_until_the_user_says_otherwise(against, floor_holds):
    found = strength(reactions(1, days_ago=10, standing=True), against)
    assert (found == pytest.approx(0.7)) is floor_holds


@pytest.mark.parametrize(("supports", "against", "missing"), [
    (reactions(2, days_ago=500), [], []),
    (reactions(1, standing=True), [], []),
    (reactions(2, CLEAR), [], ["strength"]),
    (reactions(3, contexts=("coding",)), [], ["contexts"]),
    (reactions(1), [], ["strength", "sessions", "contexts"]),
    (reactions(9, IMPLICIT), [], ["only signals"]),
    (reactions(3), reactions(1, name="c"), ["strength"]),
])
def test_what_an_inference_lacks_to_become_a_guideline(supports, against, missing):
    assert lacks(supports, against) == missing


@pytest.mark.parametrize(("supports", "against", "leaves"), [
    (reactions(3, days_ago=730), [], False),                                     # silence
    (reactions(3, days_ago=740), reactions(1, days_ago=730, name="c"), False),  # after ten days
    (reactions(3, days_ago=200), reactions(1, name="c"), True),
    (reactions(4, days_ago=365), reactions(1, INFERRED, name="c"), False),       # a vague one
    (reactions(4, days_ago=365), reactions(2, INFERRED, name="c"), True),
    # The contradiction and newer support arrive in the same cycle.
    (reactions(3, days_ago=200) + reactions(2, name="new"), reactions(1, days_ago=5, name="c"), False),
])
def test_a_guideline_leaves_on_contradiction_and_not_on_silence(supports, against, leaves):
    assert bool(lacks(supports, against, is_guideline=True)) is leaves


def _candidate(name: str, supports: list[Reaction], is_guideline: bool = False, against=()) -> Candidate:
    return Candidate(name, supports, list(against), is_guideline)


def test_the_strongest_ten_and_stronger_ones_push_out_a_weaker_one():
    old = _candidate("old", reactions(2, days_ago=300), is_guideline=True)
    assert [(c.id, c.is_stale) for c in choose([old], NOW)] == [("old", True)]
    nine = [_candidate(f"n{i}", reactions(3)) for i in range(9)]
    assert [c.id for c in choose([old, *nine], NOW)] == [*(f"n{i}" for i in range(9)), "old"]
    ten = [*nine, _candidate("n9", reactions(3))]
    assert "old" not in [c.id for c in choose([old, *ten], NOW)]


def test_what_the_user_confirmed_is_always_one_and_takes_no_place():
    strong = [Candidate(f"I{i}", reactions(3 + i), [], False) for i in range(GUIDELINE_MAX + 1)]
    weak = Candidate("weak", reactions(1, contexts=("coding",)), reactions(3, name="c"), False, True)
    bare = Candidate("bare", [], [], False, True)
    chosen = choose([weak, *strong, bare], NOW)
    assert {c.id for c in chosen} == {"weak", "bare", *(f"I{i}" for i in range(1, GUIDELINE_MAX + 1))}
    assert [(c.id, c.strength) for c in chosen[-2:]] == [("bare", 0.7), ("weak", 0.7)]


@pytest.mark.parametrize(("against", "holds"), [
    ([], True),
    (reactions(5, days_ago=1), True),  # a complaint about an answer is no other rule
    (reactions(1, days_ago=1, standing=True), False),
    (reactions(1, days_ago=9, standing=True), True),  # confirmed after that
])
def test_a_confirmation_holds_until_the_user_states_another_rule(against, holds):
    assert is_confirmed(against, (NOW - timedelta(days=5)).isoformat()) is holds
    assert is_confirmed(against, None) is False


def test_of_two_equally_strong_the_newer_goes_first():
    one, two = _candidate("a", reactions(3, days_ago=300)), _candidate("b", reactions(3, days_ago=20))
    assert [(c.id, c.is_stale) for c in choose([one, two], NOW)] == [("b", False), ("a", True)]


def test_an_active_guideline_that_lost_its_support_goes():
    assert choose([_candidate("a", reactions(1), is_guideline=True)], NOW) == []
