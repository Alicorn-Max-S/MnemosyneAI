"""The second look: a genuine quote that is misread does not become a memory."""

import json

import pytest

from mnemosyne.behavior.recheck import recheck, to_check
from mnemosyne.behavior.validate import Observation
from mnemosyne.models import Message
from tests.fakes import HOLDS

TEXTS = (
    "I want to grow tomatoes on the balcony.", "Good idea. They need sun.",
    "Which pot do I need?", "Take a small one. Five litres are enough for tomatoes.",
    "And how often do I water them?", "Every morning, before it gets hot.",
    "Five litres was far too small, they all died.", "Sorry. Take twenty litres.", "Thanks.",
)
MESSAGES = [
    Message(id=f"m{n}", session_id="s", peer_id="p", role="user" if n % 2 else "assistant",
            content=text, created_at=f"2026-11-02T09:{n:02d}:00.000Z")
    for n, text in enumerate(TEXTS, start=1)
]


def note(answer: int = 4, reaction: int | None = 7, **changes: object) -> Observation:
    """Return an observation of MESSAGES."""
    return Observation(**{
        "valence": "mistake", "context": "personal", "trigger": "User asked which pot to buy",
        "behavior": "Recommended a pot that is too small", "reaction": "User said they died",
        "lesson": "Recommend at least twenty litres for tomatoes", "signals": [],
        "confirmation": "explicit_feedback", "behavior_message": MESSAGES[answer - 1],
        "behavior_quote": "Take a small one", "is_standing_instruction": False,
        "reaction_message": reaction and MESSAGES[reaction - 1],
        "reaction_quote": reaction and "Five litres was far too small", "created_at": MESSAGES[6].created_at,
    } | changes)


def look(item: Observation, **answer: object):
    """Let the second call answer about one note."""
    return recheck({"checks": [HOLDS | {"n": 1} | answer]}, MESSAGES, [item])


def test_it_sees_the_note_and_what_stands_around():
    payload = to_check(MESSAGES, [note()])
    assert [m["n"] for m in payload["messages"]] == [3, 4, 6, 7, 8]
    seen, = payload["notes"]
    assert (seen["agent_message"], seen["user_message"], seen["user_said"]) == (
        4, 7, "Five litres was far too small")
    assert "confirmation" not in json.dumps(payload) and "signals" not in seen
    first = to_check(MESSAGES[:3], [note(2, 3, reaction_quote="Which pot")])
    assert [m["n"] for m in first["messages"]] == [1, 2, 3]


def test_a_note_without_words_is_shown_with_its_signals():
    item = note(4, None, signals=["long_gap", "repeated_request"], confirmation="implicit_signal")
    seen, = to_check(MESSAGES, [item])["notes"]
    assert (seen["user_message"], seen["user_said"]) == (7, None)
    assert seen["signals"] == ["long_gap", "repeated_request"]


@pytest.mark.parametrize(("answer", "rule"), [
    ({"is": "asks"}, "no_reaction"), ({"is": "agrees"}, "no_reaction"),
    ({"is": "clarifies"}, "no_reaction"), ({"is": "praises"}, "no_reaction"), ({"is": None}, "no_reaction"),
    ({"whose": "user"}, "not_the_agents_doing"), ({"whose": "unclear"}, "not_the_agents_doing"),
    ({"shown": False}, "quote_shows_nothing"),
    ({"adds": "that it is always so"}, "lesson_says_more"),
    ({"is_the_point": False}, "misses_the_point"), ({"is_the_point": None}, "misses_the_point"),
    ({"helps_elsewhere": False}, "only_this_case"),
])
def test_what_goes(answer, rule):
    kept, dropped = look(note(), **answer)
    assert kept == [] and [d.rule for d in dropped] == [rule]


@pytest.mark.parametrize("nothing", ["none", "None.", "null", "Nothing", "no", " ", False])
def test_a_word_for_nothing_adds_nothing(nothing):
    assert look(note(), adds=nothing) == ([note()], [])


def test_what_stays_is_unchanged():
    assert look(note()) == ([note()], [])
    assert look(note(), **{"is": "states"}) == ([note()], [])  # how they like it, no complaint
    praise = note(valence="success")
    assert look(praise, **{"is": "states"}) == ([praise], [])
    assert look(praise, **{"is": "praises"}) == ([praise], [])
    assert look(praise)[0] == []


@pytest.mark.parametrize(("quote", "message", "stored"), [
    ("five litres are enough for tomatoes", "m4", "Five litres are enough for tomatoes"),
    ("Every morning, before", "m6", "Every morning, before"),  # of another answer
    ("Take twenty litres", None, None),        # said after the reaction
    ("Five litres was far too small", None, None),  # the user's own words
    ("Six litres are enough", None, None), ("small", None, None), (7, None, None),
])
def test_only_words_of_an_earlier_answer_replace_the_passage(quote, message, stored):
    kept, dropped = look(note(), shown=False, better_quote=quote)
    if stored is None:
        assert [d.rule for d in dropped] == ["quote_shows_nothing"]
    else:
        assert (kept[0].behavior_message.id, kept[0].behavior_quote) == (message, stored)
        assert kept[0].lesson == note().lesson


@pytest.mark.parametrize("reply", [
    None, {}, {"checks": None}, {"checks": ["x"]}, {"checks": [HOLDS]},
    {"checks": [HOLDS | {"n": 1}]}, {"checks": [HOLDS | {"n": "1"}, HOLDS | {"n": 2}]},
])
def test_a_reply_that_leaves_out_a_note_is_none(reply):
    assert recheck(reply, MESSAGES, [note(), note()]) is None
