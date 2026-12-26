"""What holds now is shown before what it replaced, to a model and on the cards."""

import pytest

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.models import NewNote, Note, RetrievalResult
from mnemosyne.retrieval.render import render_message, render_note, unscored
from mnemosyne.retrieval.replacements import arrange
from tests.test_message_index import _Chat, api, chat  # noqa: F401


async def _note(store, peer_id: str, text: str, day: int, **fields) -> Note:
    return (await store.create_notes(
        peer_id, [NewNote(content=text, is_buffered=False, **fields)],
        created_at=f"2026-01-{day:02d}T12:00:00.000Z",
    ))[0]


def _scored(note: Note, score: float) -> RetrievalResult:
    return unscored(note, "fts").model_copy(update={"score": score})


@pytest.fixture
async def rent(store):
    """Three rents, each replacing the one before."""
    peer = await store.create_peer("me")
    notes = [await _note(store, peer.id, f"rent is ${n}", day)
             for day, n in enumerate((900, 1400, 1500), start=1)]
    for old, new in zip(notes, notes[1:]):
        await store.supersede_note(old.id, new.id, old.content, new.content)
    return peer.id, notes


async def test_the_replacement_is_brought_in_and_goes_first(store, rent):
    peer_id, (first, second, third) = rent
    other = await _note(store, peer_id, "tea is nice", 4)
    found = await arrange(store, [_scored(first, 0.9), _scored(other, 0.8), _scored(second, 0.1)])
    assert [r.note.id for r in found] == [third.id, second.id, first.id, other.id]
    assert (found[0].source, found[0].score, found[0].replaced_by) == ("replacement", 0.9, None)
    # Each is dated by what replaced it first, not by what holds now.
    assert [r.replaced_on for r in found] == [None, "2026-01-03", "2026-01-02", None]
    assert {r.replaced_by for r in found[1:3]} == {third.id}
    assert render_note(found[2]) == '2026-01-01, user: "rent is $900" (replaced on 2026-01-02)'
    # Doing it again changes nothing, and a limit cuts the old and not the new.
    assert await arrange(store, found) == found
    assert [r.note.id for r in await arrange(store, found[2:], 1)] == [third.id]


async def test_a_corrected_replacement_is_followed(store, rent):
    peer_id, (first, _, third) = rent
    fixed = await _note(store, peer_id, "rent is $1550", 9, correction_of=third.id)
    await store.invalidate_note(third.id, invalidated_by=fixed.id)
    found = await arrange(store, [_scored(first, 1)])
    assert [r.note.id for r in found] == [fixed.id, first.id]


async def test_a_merged_copy_is_as_outdated_as_its_canonical(store, rent):
    peer_id, (first, *_) = rent
    copy = await _note(store, peer_id, "Rent is $900!", 1)
    await store.merge_notes(first.id, [copy.id])
    assert (await arrange(store, [_scored(copy, 1)]))[1].replaced_on == "2026-01-02"


async def test_several_parts_are_named_one_by_one(store):
    peer = await store.create_peer("me")
    old = await _note(store, peer.id, "I live in Berlin with Ana and two cats", 1)
    munich = await _note(store, peer.id, "I live in Munich", 2)
    gone = await _note(store, peer.id, "Ana moved out", 3)
    await store.supersede_note(old.id, munich.id, "I live in Berlin")
    await store.supersede_note(old.id, gone.id, "with Ana")
    found = await arrange(store, [_scored(old, 1)])
    assert [r.note.id for r in found] == [gone.id, munich.id, old.id]
    assert render_note(found[2]).endswith(
        '("I live in Berlin" was replaced on 2026-01-02) ("with Ana" was replaced on 2026-01-03)'
    )


async def test_conflicts_are_marked_on_both_until_one_is_replaced(store):
    peer = await store.create_peer("me")
    a = await _note(store, peer.id, "peanuts are fine", 1)
    b = await _note(store, peer.id, "I'm allergic to peanuts", 2)
    await store.create_link(b.id, a.id, "contradicts", metadata={"old_quote": "x"})
    first, second = await arrange(store, [_scored(a, 1), _scored(b, 0.5)])
    assert (first.conflicts_with, second.conflicts_with) == ([b.id], [a.id])
    assert render_note(first).endswith('"peanuts are fine" (conflicts with a note from 2026-01-02)')
    assert (await arrange(store, [_scored(a, 1)]))[0].conflicts_with == []

    c = await _note(store, peer.id, "turns out I can eat peanuts", 3)
    await store.supersede_note(b.id, c.id)
    assert all(not r.conflicts_with for r in await arrange(store, [_scored(a, 1), _scored(b, 1)]))


async def test_expansion_follows_only_links_to_related_notes(store):
    peer = await store.create_peer("me")
    seed, *others = [await _note(store, peer.id, f"note {n}", 1) for n in range(6)]
    kinds = ("semantic", "supports", "contradicts", "supersedes", "derived_from")
    for note, kind in zip(others, kinds, strict=True):
        await store.create_link(seed.id, note.id, kind)
    found = await store.get_linked_notes([seed.id])
    assert {n.content for n in found} == {"note 1", "note 2"}


# ── Through the whole system ────────────────────────────────────────


async def _said(api: MemoryAPI, chat: _Chat, text: str, quote: str | None = None) -> Note:  # noqa: F811
    """Say something and keep a part of it as a note."""
    message_id = await chat.say(text)
    quote = quote or text
    note, = await api._writer.save(chat.peer_id, [NewNote(
        content=quote, source_start=text.index(quote), source_end=text.index(quote) + len(quote),
    )], source_message_id=message_id)
    return note


async def test_retrieval_and_messages_show_the_newer_first(api, chat):  # noqa: F811
    old = await _said(api, chat, "My rent is $900 a month. The flat is cold.", "My rent is $900 a month")
    cold = (await api._writer.save(chat.peer_id, [NewNote(
        content="The flat is cold", source_start=25, source_end=41,
    )], source_message_id=old.source_message_id))[0]
    new = await _said(api, chat, "It went up to $1400")
    await api._sqlite.supersede_note(old.id, new.id, old.content, new.content)

    found = await api.retrieve("rent month", chat.peer_id)
    ids = [r.note.id for r in found]
    assert ids.index(old.id) == ids.index(new.id) + 1
    flat = next(r for r in found if r.note.id == cold.id)
    assert flat.passage_replaced_on == "2026-06-02"
    assert "(part of the passage was replaced on 2026-06-02)" in render_note(flat)

    message = (await api.search_messages("rent month", chat.peer_id))[0]
    assert (message.change, message.changed_on, message.is_partly_changed) == (
        "replaced", "2026-06-02", True,
    )
    assert render_message(message) == (
        '2026-06-02, user, replaces part of the message below: "It went up to $1400"\n'
        '2026-06-01, message: "My rent is $900 a month. The flat is cold."'
        " (part of it was replaced on 2026-06-02)"
    )


async def test_a_guessed_correction_is_said_to_be_one(chat):  # noqa: F811
    await chat.say("The couch cost $1300")
    await chat.say("no, it's $1400")
    message = (await chat.api.search_messages("couch cost", chat.peer_id))[0]
    assert render_message(message) == (
        "2026-06-02, message, said afterwards and may correct the one below: \"no, it's $1400\"\n"
        '2026-06-01, message: "The couch cost $1300"'
    )


async def test_a_joke_and_its_end_in_one_message_need_no_label(api, chat):  # noqa: F811
    text = "I'm never flying again. Just kidding, we booked Tokyo."
    joke = await _said(api, chat, text, "I'm never flying again")
    plan, = await api._writer.save(chat.peer_id, [NewNote(
        content="Just kidding, we booked Tokyo", source_start=24, source_end=53,
    )], source_message_id=joke.source_message_id)
    await api._sqlite.supersede_note(joke.id, plan.id)
    message, = await api.search_messages("flying again Tokyo", chat.peer_id)
    assert message.change is None and message.replaced_by == []


async def test_retrieval_survives_a_failure_to_find_replacements(api, chat, monkeypatch):  # noqa: F811
    await _said(api, chat, "My rent is $900 a month")

    async def _broken(*_: object) -> None:
        raise RuntimeError("down")

    monkeypatch.setattr(api._sqlite, "get_replacements", _broken)
    assert await api.retrieve("rent", chat.peer_id)
