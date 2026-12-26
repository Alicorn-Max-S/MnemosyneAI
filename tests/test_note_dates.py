"""When a fact happens: worked out by the model, checked by code, kept apart from the words."""

import pytest

from mnemosyne.utils.dates import event_in_words, event_problem, local_time
from tests.test_exact_words import _labels, chat  # noqa: F401


def _event(quote: str, start: object, end: object = None) -> dict:
    return {"notes": [{"n": 1, "quote": "my test is on Monday",
                       "event": {"quote": quote, "start": start, "end": end}}]}


async def test_monday_stays_monday_and_the_date_goes_beside_it(chat):  # noqa: F811
    _, (note,) = await chat.say(
        "my test is on Monday", _event("On monday", "2026-12-28"),
        _labels(1, when="Matters when planning the week"),
    )
    assert note.content == "my test is on Monday"
    assert (note.event_start, note.event_end, note.event_quote) == ("2026-12-28", None, "on Monday")
    assert note.context_description == "Matters when planning the week. 28 December 2026"
    assert note.created_at == "2026-12-25T22:05:00.000Z"


async def test_a_date_makes_a_line_of_its_own(chat):  # noqa: F811
    _, (note,) = await chat.say("my test is on Monday", _event("on Monday", "2026-12-28", "2026-12-28"), _labels(1))
    assert (note.context_description, note.event_end) == ("28 December 2026", None)


@pytest.mark.parametrize(("quote", "start", "end"), [
    ("next Monday", "2026-12-28", None),  # not in the message
    ("on Monday", "2026-12-29", None),  # a Tuesday
    ("on Monday", "Monday", None), ("on Monday", "2026-02-30", None),
    ("on Monday", "2026-12-28", "2026-12-27"), ("on Monday", 20261228, None), ("on Monday", None, None),
])
async def test_a_date_that_cannot_be_right_is_dropped_and_the_quote_kept(chat, quote, start, end):  # noqa: F811
    _, (note,) = await chat.say("my test is on Monday", _event(quote, start, end), _labels(1))
    assert note.content == "my test is on Monday"
    assert (note.event_start, note.event_quote, note.context_description) == (None, None, None)


async def test_a_bare_year(chat):  # noqa: F811
    _, (note,) = await chat.say("my test is on Monday", _event("on Monday", 2026, 2027), _labels(1))
    assert (note.event_start, note.event_end) == ("2026", "2027")


async def test_a_day_that_was_taken_back(chat):  # noqa: F811
    text = "my test is on Monday. Actually no, on Tuesday."
    _, (note,) = await chat.say(text, _event("on Monday", "2026-12-28"), _labels(1))
    assert note.content == text and note.event_start is None
    _, (note,) = await chat.say(text, _event("on Tuesday", "2026-12-29"), _labels(1))
    assert note.event_start == "2026-12-29"


@pytest.mark.parametrize(("message", "setting", "shown"), [
    ("Asia/Tokyo", "Europe/Oslo", "Saturday 26 December 2026, 07:05 (Asia/Tokyo)"),
    (None, "Europe/Oslo", "Friday 25 December 2026, 23:05 (Europe/Oslo)"),
    (None, "Mars/Olympus", "Friday 25 December 2026, 22:05 (UTC)"),
    (None, "", "Friday 25 December 2026, 22:05 (UTC)"),
])
async def test_the_model_is_told_the_senders_time(chat, monkeypatch, message, setting, shown):  # noqa: F811
    monkeypatch.setenv("MNEMOSYNE_TIMEZONE", setting)
    await chat.say("hello", {"notes": []}, timezone=message)
    sent = chat.deriver._client.post.call_args.kwargs["json"]["messages"][-1]["content"]
    assert f"<sent>{shown}</sent>" in sent


@pytest.mark.parametrize(("start", "end", "words", "problem"), [
    ("2026", None, "this year", None), ("2026-12", "2027", "since December", None),
    ("2026-12-28", "2026", "x", None), ("2026-12-28", "2026-11", "x", "ends before it starts"),
    ("2026-13", None, "x", "not a date"), ("26-12-28", None, "x", "not a date"),
    ("2026-12-28", "2027-01-01", "Monday to Friday", None), ("2026-12-25", None, "Fri night", None),
    ("2026-12-25", None, "tues", "wrong weekday"), ("2026-12-25", None, "at the satellite", None),
    ("2026-12", None, "on Monday", None), ("2026-12-25", "2026-12-28", "till Monday", None),
    ("2026-12-25", "2026-12-29", "till Monday", "wrong weekday"),
])
def test_event_checks(start, end, words, problem):
    assert event_problem(start, end, words) == problem


def test_dates_in_words():
    assert event_in_words("2026-12-28", None) == "28 December 2026"
    assert event_in_words("2026-12", "2027") == "December 2026 to 2027"
    assert local_time("2026-12-25T22:05:00.000Z", "America/Los_Angeles").hour == 14
