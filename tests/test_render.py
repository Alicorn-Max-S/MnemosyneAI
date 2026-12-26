"""How notes reach a model and the recall cards: dated, quoted, with what surrounds them."""

import json
from datetime import UTC, datetime

import pytest

from mnemosyne.config import TITLE_MAX_CHARS
from mnemosyne.models import MessageResult, NewNote, Note, RetrievalResult
from mnemosyne.refinement.reflective import _format_reflect_input
from mnemosyne.retrieval.render import add_sources, describe, note_fields, render_note
from mnemosyne.utils.dates import describe_day
from tests.test_note_writer import _System, system  # noqa: F401

_DAY = "2026-06-10T12:00:00.000Z"


def _result(note: Note | None = None, **fields) -> RetrievalResult:
    note = note or Note(**{
        "id": "n", "peer_id": "p", "content": "I hate the gym", "created_at": _DAY,
        "updated_at": _DAY, "context_description": "SECRET LINE", **fields,
    })
    return RetrievalResult(note=note, score=1, rrf_score=1, decay_strength=1, provenance_weight=1,
                           fatigue_factor=1, inference_discount=1, source="fts")


@pytest.mark.parametrize(("fields", "extra", "line"), [
    ({}, {}, '2026-06-10, user: "I hate the gym"'),
    ({"trust": "agent"}, {}, '2026-06-10, agent: "I hate the gym"'),
    ({}, {"passage": "I hate the gym."}, '2026-06-10, user: "I hate the gym"'),
    ({}, {"passage": "I hate the gym. The one on 5th."},
     '2026-06-10, user: "I hate the gym" (passage: "I hate the gym. The one on 5th.")'),
    ({"event_quote": "on Monday", "event_start": "2026-06-15"}, {},
     '2026-06-10, user: "I hate the gym" (on Monday = 2026-06-15)'),
    ({"event_quote": "all week", "event_start": "2026-06-15", "event_end": "2026-06-21"}, {},
     '2026-06-10, user: "I hate the gym" (all week = 2026-06-15 to 2026-06-21)'),
    ({"context_quote": "Gym or pool?"}, {}, '2026-06-10, user: "I hate the gym" (answering: "Gym or pool?")'),
    ({"context_quote": "Cold Showers", "context_message_id": "m", "source_message_id": "m"}, {},
     '2026-06-10, user: "I hate the gym" (about text the user pasted: "Cold Showers")'),
    ({"clear_text": "I hate the gym on 5th"}, {"passage": "I hate the gym. The one on 5th."},
     '2026-06-10, user: "I hate the gym" (meaning: I hate the gym on 5th)'
     ' (passage: "I hate the gym. The one on 5th.")'),
    ({"outcome_quote": "**Try the pool.**"}, {"title": "Getting fit"},
     '2026-06-10, user: "I hate the gym" (the assistant answered: "Try the pool.")'
     ' (title of the conversation: "Getting fit")'),
    ({"content": "I hate:\n- gyms\r\n- pools", "outcome_quote": "Two fit:\n\n1. Yoga"}, {},
     '2026-06-10, user: "I hate: - gyms - pools" (the assistant answered: "Two fit: 1. Yoga")'),
    ({"note_type": "inference"}, {}, "I hate the gym (concluded on 2026-06-10)"),
    ({}, {"replaced_on": "2026-07-01"}, '2026-06-10, user: "I hate the gym" (replaced on 2026-07-01)'),
    ({}, {"replaced_parts": [{"quote": "the gym", "on": "2026-07-01"}]},
     '2026-06-10, user: "I hate the gym" ("the gym" was replaced on 2026-07-01)'),
    ({}, {"conflict_days": ["2026-07-01"]},
     '2026-06-10, user: "I hate the gym" (conflicts with a note from 2026-07-01)'),
])
def test_a_line_per_note(fields, extra, line):
    result = _result(**fields).model_copy(update=extra)
    assert render_note(result) == line


async def test_passage_and_day_come_from_the_message(system: _System):  # noqa: F811
    text = "I hate the gym. My rent is $900. Bye."
    task = await system.say(text, created_at="2026-06-11T03:00:00Z", timezone="America/Los_Angeles")
    gym, rent = await system.writer.save(system.peer_id, [
        NewNote(content=text[a:b], source_start=a, source_end=b) for a, b in ((0, 14), (16, 31))
    ], source_message_id=task.payload["message_id"])
    (shown,) = await add_sources(system.store, [_result(gym)])
    assert shown.said_on == "2026-06-10"  # evening of the day before, where they were
    assert shown.passage == "I hate the gym. My rent is $900."
    assert describe(shown)["passage_corrected_on"] is None

    new = await system.correct(rent.id, "My rent is $950")
    (shown,) = await add_sources(system.store, [_result(gym)])
    assert render_note(shown).endswith(f"(part of the passage was corrected on {new.created_at[:10]})")
    (plain,) = await add_sources(system.store, [_result(new)])
    assert plain.passage is None


async def test_the_title_is_one_short_line_and_not_for_the_dreamer(system: _System):  # noqa: F811
    message_id = (await system.say("I hate the gym")).payload["message_id"]
    note, = await system.writer.save(system.peer_id, [
        NewNote(content="I hate the gym", source_start=0, source_end=14),
    ], source_message_id=message_id)
    for stored, shown in (
        ("Getting\n\n  fit", "Getting fit"), ("long " * 60, "…"), ("", None), (7, None), (None, None),
    ):
        await system.store.connection.execute(
            "UPDATE sessions SET metadata = ? WHERE id = ?",
            (json.dumps({"title": stored}), system.session_id),
        )
        (result,) = await add_sources(system.store, [_result(note)])
        if shown == "…":
            assert result.title.endswith(shown) and len(result.title) <= TITLE_MAX_CHARS
        else:
            assert result.title == shown
        assert (result.title or "\0") not in json.dumps(note_fields(result), ensure_ascii=False)
        line = render_note(result)
        assert line.count("\n") == 0 and ("title of the conversation" in line) == bool(shown)


async def test_words_about_the_users_own_turn_answer_nothing(system: _System):  # noqa: F811
    earlier = await system.say("Our landlord Greta is selling the building")
    asked = await system.store.add_message(
        system.session_id, system.peer_id, "assistant", "Do you know the buyer?"
    )
    text = "she wants us out. no idea"
    message_id = (await system.say(text)).payload["message_id"]
    for turn_id, quote, shown in (
        (earlier.payload["message_id"], "Our landlord Greta", "(about what the user said before: "),
        (asked.id, "Do you know the buyer?", "(answering: "),
    ):
        note, = await system.writer.save(system.peer_id, [NewNote(
            content=text, source_start=0, source_end=len(text),
            context_message_id=turn_id, context_quote=quote,
        )], source_message_id=message_id)
        (result,) = await add_sources(system.store, [_result(note)])
        assert render_note(result).endswith(f'{shown}"{quote}")')


def test_the_reflect_prompt_is_dated_and_shows_the_words_as_said():
    message = MessageResult(message_id="m", created_at=_DAY, trust="external", excerpt="Gym closed", score=1)
    text = _format_reflect_input(
        "Do I like the gym?", {"n": _result()}, ["why"], {"m": message}, ["gym"]
    )
    assert text.startswith(f"Today is {describe_day(datetime.now(UTC).date())}.\nQuestion: Do I")
    assert 'Notes:\n- n: 2026-06-10, user: "I hate the gym"' in text
    assert 'Messages:\n- m: 2026-06-10, message, text the user pasted: "Gym closed"' in text
    assert "Search 1 of 3" in text and "No search is left" not in text
    assert "SECRET LINE" not in text
