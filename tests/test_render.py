"""How notes reach a model and the recall cards: dated, quoted, with what surrounds them."""

from datetime import UTC, datetime

import pytest

from mnemosyne.models import NewNote, Note, RetrievalResult
from mnemosyne.refinement.reflective import _format_reflect_input
from mnemosyne.retrieval.render import add_sources, describe, render_note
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
    ({"note_type": "inference"}, {}, "I hate the gym (concluded on 2026-06-10)"),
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


def test_the_reflect_prompt_is_dated_and_shows_the_words_as_said():
    text = _format_reflect_input("Do I like the gym?", {"n": _result()}, ["why"])
    assert text.startswith(f"Today is {describe_day(datetime.now(UTC).date())}.\nQuestion: Do I")
    assert '- n: 2026-06-10, user: "I hate the gym"' in text
    assert "SECRET LINE" not in text
