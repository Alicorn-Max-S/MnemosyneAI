"""Implicit signals fire exactly at their boundaries, and stay quiet beside them."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from mnemosyne.behavior.signals import (
    NextSession,
    Signal,
    find_signals,
    in_words,
    independent_kinds,
    long_gaps,
    quick_restart,
    repeated_requests,
    unresolved_end,
)
from mnemosyne.models import Message
from mnemosyne.utils.timestamps import to_timestamp

START = datetime(2026, 11, 2, 9, 0)
LONG = "please write the whole thing again"


def talk(*turns: tuple[str, float] | tuple[str, float, str]) -> list[Message]:
    """Build messages from (role, seconds since the last one, text)."""
    at, messages = START, []
    for i, (role, wait, *text) in enumerate(turns):
        at += timedelta(seconds=wait)
        messages.append(Message(
            id=f"m{i + 1}", session_id="s", peer_id="p", role=role,
            content=text[0] if text else LONG, created_at=to_timestamp(at),
        ))
    return messages


def answered(*gaps: float) -> list[Message]:
    """Build a conversation in which the user replies after these gaps."""
    turns = [("user", 0)]
    for gap in gaps:
        turns += [("assistant", 5), ("user", gap)]
    return talk(*turns)


def at_cosine(cosine: float) -> tuple[list[float], list[float]]:
    """Return two unit vectors with this cosine."""
    return [1.0, 0.0], [cosine, float(np.sqrt(1 - cosine**2))]


@pytest.mark.parametrize(("gaps", "fired"), [
    ([1199], []), ([1200], [3]),           # few gaps: 4 x the default of 300
    ([43_200], [3]), ([43_201], []),       # overnight
    ([10, 10, 10, 599], []), ([10, 10, 10, 600], [9]),     # the floor of 600
    ([200, 200, 200, 200, 799], []), ([200, 200, 200, 200, 800], [11]),
    ([400, 400, 400, 1599], []), ([400, 400, 400, 1600], [9]),
])
def test_a_long_gap(gaps, fired):
    assert [s.message_number for s in long_gaps(answered(*gaps))] == fired


def test_only_the_time_after_an_answer_is_a_gap():
    assert long_gaps(talk(("user", 0), ("user", 5000), ("assistant", 5000))) == []
    assert long_gaps([]) == []


@pytest.mark.parametrize(("cosine", "fires"), [(0.8499, False), (0.8501, True)])
def test_a_repeated_request(cosine, fires):
    messages = answered(60)
    first, second = at_cosine(cosine)
    found = repeated_requests(messages, {1: first, 3: second})
    assert [s.message_number for s in found] == ([3] if fires else [])


@pytest.mark.parametrize(("users_between", "fires"), [(2, True), (3, False)])
def test_a_repetition_counts_among_the_last_three(users_between, fires):
    messages = answered(*[60] * (users_between + 1))
    vectors = {2 * i + 1: np.eye(9)[i] for i in range(users_between + 2)}
    vectors[len(messages)] = vectors[1]
    assert bool(repeated_requests(messages, vectors)) == fires


def test_what_is_no_repeated_request():
    same = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [1.0, 0.0]}
    assert repeated_requests(talk(("user", 0), ("user", 9)), same) == []  # sent again
    short = talk(("user", 0, "yes go ahead"), ("assistant", 5), ("user", 9, "yes go ahead"))
    assert repeated_requests(short, same) == []
    assert repeated_requests(answered(9), {}) == []


@pytest.mark.parametrize(("wait", "cosine", "fires"), [
    (1800, 0.76, True), (1801, 0.76, False), (0, 0.76, True), (-1, 0.76, False),
    (60, 0.7499, False), (60, 0.7501, True),
])
def test_a_quick_restart(wait, cosine, fires):
    messages = talk(("user", 0), ("assistant", 5))
    first, other = at_cosine(cosine)
    begins = to_timestamp(START + timedelta(seconds=5 + wait))
    found = quick_restart(messages, {1: first}, NextSession(begins, other))
    assert [s.message_number for s in found] == ([1] if fires else [])
    assert quick_restart(messages, {1: first}, None) == []


def test_a_restart_is_compared_with_the_last_three_user_messages():
    messages = answered(60, 60, 60)
    vectors = {2 * i + 1: np.eye(4)[i] for i in range(4)}
    begins = messages[-1].created_at
    assert quick_restart(messages, vectors, NextSession(begins, vectors[1])) == []
    assert quick_restart(messages, vectors, NextSession(begins, vectors[3]))


def test_an_unresolved_end():
    ends_on_user, ends_on_answer = answered(60), talk(("user", 0), ("assistant", 5))
    assert unresolved_end(ends_on_answer, [], is_imported=False) == []
    assert [s.message_number for s in unresolved_end(ends_on_user, [], False)] == [3]
    assert unresolved_end(ends_on_user, [], is_imported=True) == []  # a reply may be missing

    fired = [Signal("long_gap", 1, "")]
    end, = unresolved_end(ends_on_answer, fired, is_imported=True)
    assert end.caused_by == {"long_gap"}
    assert unresolved_end(ends_on_user, fired, is_imported=True) == []  # not the last one


def test_one_fact_told_twice_is_one():
    gap, again = Signal("long_gap", 3, ""), Signal("repeated_request", 3, "")
    end = Signal("unresolved_end", 3, "", frozenset({"repeated_request"}))
    assert independent_kinds([again, end]) == {"repeated_request"}
    assert independent_kinds([gap, again]) == {"long_gap", "repeated_request"}
    assert independent_kinds([gap, end]) == {"long_gap", "unresolved_end"}
    assert len(independent_kinds([Signal("quick_restart", 3, ""), again, end])) == 3


def test_all_together():
    messages = answered(1300)
    found = find_signals(messages, {1: [1.0], 3: [1.0]}, None, is_imported=True)
    assert [s.kind for s in found] == ["long_gap", "repeated_request", "unresolved_end"]
    assert independent_kinds(found) == {"long_gap", "repeated_request"}
    assert find_signals([], {}) == []


@pytest.mark.parametrize(("seconds", "words"), [
    (40, "40 s"), (720, "12 min"), (10_800, "3 h"), (172_800, "2 days"),
])
def test_lengths_of_time_in_words(seconds, words):
    assert in_words(seconds) == words
