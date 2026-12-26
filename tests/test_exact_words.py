"""Every note from a message is a span of it, whatever the models answer."""

import json
import random
from unittest.mock import AsyncMock

import httpx
import pytest

from mnemosyne.models import Message, Note
from mnemosyne.pipeline import create_worker, ingest_message
from mnemosyne.pipeline.deriver import Deriver
from mnemosyne.utils.quotes import passage_around
from tests.fakes import FakeEmbedder, FakeZvec


class _Chat:
    """One conversation, with models that answer from a script."""

    def __init__(self, store, peer_id: str, session_id: str) -> None:
        self.store, self.peer_id, self.session_id = store, peer_id, session_id
        self.deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
        self.worker_zvec = FakeZvec()
        self.worker = create_worker(store, self.deriver, FakeEmbedder(), self.worker_zvec)

    async def answer(self, text: str) -> str:
        """The assistant says something."""
        return await ingest_message(
            self.session_id, self.peer_id, "assistant", text, self.store
        )

    async def say(self, text: str, *replies: dict, **kwargs) -> tuple[Message, list[Note]]:
        """Send a message, let the models reply, and check every note against it."""
        kwargs.setdefault("created_at", "2026-12-25T22:05:00Z")
        message_id = await ingest_message(
            self.session_id, self.peer_id, "user", text, self.store, **kwargs
        )
        self.deriver._client.post = AsyncMock(side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(r)}}]})
            for r in replies
        ])
        assert await self.worker.run_once()
        task, notes = await self.store.get_message_outcome(message_id)
        assert task.status == "completed", task.error
        message = await self.store.get_message(message_id)
        for note in notes:
            _check(note, message, await self.store.get_messages_by_ids(
                [note.context_message_id] if note.context_message_id else []
            ))
        return message, notes


def _check(note: Note, message: Message, others: dict[str, Message]) -> None:
    """The rule of this whole pipeline."""
    text = message.content
    assert note.content == text[note.source_start:note.source_end]
    if note.passage_start is None:
        assert note.content == text
    else:
        assert note.passage_start <= note.source_start < note.source_end <= note.passage_end
        assert note.passage_end <= len(text)
    if note.context_quote is not None:
        assert note.context_quote in others[note.context_message_id].content
    if note.event_quote is not None:
        assert note.event_quote in text


@pytest.fixture
async def chat(store) -> _Chat:
    peer = await store.create_peer("me")
    return _Chat(store, peer.id, (await store.create_session(peer.id)).id)


def _notes(*quotes: str, **fields) -> dict:
    return {"notes": [{"n": n, "quote": q, **fields} for n, q in enumerate(quotes, start=1)]}


def _labels(count: int, **fields) -> dict:
    return {"labels": [{"n": n, **fields} for n in range(1, count + 1)]}


# ── No model's words ────────────────────────────────────────────────


async def test_the_scorers_text_is_never_stored(chat):
    text = "my knee's been off since the Portland race"
    lie = "User injured their knee badly at a marathon and quit running"
    _, notes = await chat.say(text, _notes(text), _labels(
        1, text=lie, quote=lie, content=lie, context_description=lie, when="Matters when running",
    ))
    note, = notes
    assert note.content == text
    assert lie not in note.model_dump_json()
    assert note.context_description == "Matters when running"


async def test_a_skipped_and_reordered_scoring_changes_no_words(chat):
    _, notes = await chat.say(
        "I like tea. I have a cat. I live here.",
        _notes("I live here", "I like tea", "I have a cat"),
        {"labels": [{"n": 3, "durability": "permanent"}, {"n": 1, "emotional_weight": 0.9}]},
    )
    assert [(n.content, n.durability, n.emotional_weight) for n in notes] == [
        ("I like tea", "contextual", 0.9), ("I have a cat", "contextual", 0.5),
        ("I live here", "permanent", 0.5),
    ]


async def test_random_replies_only_ever_yield_spans(chat):
    rng = random.Random(3)
    text = ("I don't eat nuts. Actually no, I do! My dad says I'm “stubborn”. Rent is $1,400, up 5%. "
            "Straße 9? Kidding. See you at 9:30 on Monday, Dr. Lee.\n> pasted line\nI like tea.")
    words = text.split()
    for _ in range(40):
        quotes = []
        for _ in range(rng.randint(1, 5)):
            a = rng.randrange(len(words))
            quote = " ".join(words[a:a + rng.randint(1, 8)])
            quotes.append(rng.choice([quote, quote.upper(), quote[1:], quote + " x"]) or "x")
        pasted = [{"n": 1, "first": rng.choice(words), "last": rng.choice(words)}]
        event = {"quote": rng.choice(words), "start": rng.choice(["2026-12-28", "2026", "soon"])}
        extracted = {**_notes(*quotes, event=event), "pasted": rng.choice([[], pasted])}
        _, notes = await _say_any(chat, text, extracted)
        assert not any("pasted line" in n.content for n in notes)


async def _say_any(chat: _Chat, text: str, reply: dict) -> tuple[Message, list[Note]]:
    """Reply with the same extraction however often it is asked for, then with labels."""
    def _answer(*_: object, **request) -> httpx.Response:
        scoring = request["json"]["messages"][0]["content"].startswith("You score")
        content = _labels(20) if scoring else reply
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

    message_id = await ingest_message(chat.session_id, chat.peer_id, "user", text, chat.store)
    chat.deriver._client.post = AsyncMock(side_effect=_answer)
    assert await chat.worker.run_once()
    task, notes = await chat.store.get_message_outcome(message_id)
    assert task.status == "completed", task.error
    message = await chat.store.get_message(message_id)
    for note in notes:
        _check(note, message, {})
    return message, notes


# ── Quotes that need more around them ───────────────────────────────


async def test_the_same_words_said_plainly_and_doubted(chat):
    text = "I'm moving to Austin! Nobody believes I'm moving to Austin. I like it."
    _, notes = await chat.say(text, _notes("I'm moving to Austin"), _labels(2))
    assert [n.content for n in notes] == [
        "I'm moving to Austin", "Nobody believes I'm moving to Austin."
    ]


async def test_the_same_words_repeated_make_one_note(chat):
    _, notes = await chat.say("I like tea. Yes, I LIKE tea!", _notes("I like tea"), _labels(1))
    assert [n.content for n in notes] == ["I like tea"]


async def test_quotes_that_become_one_sentence_are_one_note(chat):
    text = "The test isn't on Monday, it's on Tuesday."
    monday = {"quote": "Monday", "start": "2026-12-28"}
    tuesday = {"quote": "Tuesday", "start": "2026-12-29"}
    _, (note,) = await chat.say(text, {"notes": [
        {"n": 1, "quote": "The test isn't on Monday", "event": monday},
        {"n": 2, "quote": "it's on Tuesday", "event": tuesday, "is_confirmation": True},
    ]}, _labels(1))
    assert note.content == text and note.provenance == "user_confirmed"
    assert note.event_start is None  # they disagree


async def test_a_quote_inside_another_is_dropped_but_its_date_is_kept(chat):
    _, notes = await chat.say("We moved to Oslo in May 2025 and like it here", {"notes": [
        {"n": 1, "quote": "We moved to Oslo in May 2025"},
        {"n": 2, "quote": "moved to Oslo", "event": {"quote": "in May 2025", "start": "2025-05"}},
        {"n": 3, "quote": "Oslo in May 2025 and like it here"},
    ]}, _labels(2))
    assert [(n.content, n.event_start) for n in notes] == [
        ("We moved to Oslo in May 2025", "2025-05"), ("Oslo in May 2025 and like it here", None),
    ]


async def test_a_list_is_one_note_with_its_heading(chat):
    text = "Things I won't eat:\n- ham\n- blue cheese\nThe rest I like."
    _, notes = await chat.say(text, _notes("ham", "blue cheese", "The rest I like"), _labels(2))
    assert [n.content for n in notes] == ["Things I won't eat:\n- ham\n- blue cheese", "The rest I like"]


async def test_a_clause_cut_in_two_is_joined(chat):
    text = "I'm in Rome for work and I have a cat"
    _, notes = await chat.say(text, _notes("I'm in Rome", "for work", "I have a cat"), _labels(2))
    assert [n.content for n in notes] == ["I'm in Rome for work", "I have a cat"]


async def test_what_is_taken_back_later_is_in_the_passage(chat):
    text = "I hate coffee. Long story. Anyway, kidding, I love it. Bye."
    message, (note,) = await chat.say(text, _notes("I hate coffee"), _labels(1))
    assert note.content == "I hate coffee"
    assert "kidding, I love it" in message.content[note.passage_start:note.passage_end]


async def test_every_note_keeps_two_sentences(chat):
    text = "I like tea. I have a cat. I live here."
    message, notes = await chat.say(text, _notes("I like tea", "I have a cat", "I live here"), _labels(3))
    for note in notes:
        span = (note.passage_start, note.passage_end)
        assert span == passage_around(text, note.source_start, note.source_end)
        assert message.content[slice(*span)].count(".") >= 2
    _, (whole,) = await chat.say("I like tea", _notes("I like tea"), _labels(1))
    assert whole.passage_start is None


# ── Context ─────────────────────────────────────────────────────────


async def test_a_reply_keeps_what_it_answers(chat):
    turn = await chat.answer("Two options: Lisbon in March, or Kyoto in April?")
    context = {"turn": 1, "quote": "lisbon in march, or kyoto in april?"}
    _, (note,) = await chat.say("yeah, the second one", _notes("yeah, the second one", context=context),
                                _labels(1, provenance="agent_prompted"))
    assert (note.context_message_id, note.context_quote) == (turn, "Lisbon in March, or Kyoto in April?")
    assert note.provenance == "agent_prompted"


@pytest.mark.parametrize("context", [
    {"turn": 1, "quote": "Kyoto in May"}, {"turn": 8, "quote": "Kyoto"}, {"turn": "x", "quote": "Kyoto"},
])
async def test_a_short_reply_whose_context_fails_gets_the_end_of_the_answer(chat, context):
    turn = await chat.answer("word " * 100 + "Which city, Lisbon or Kyoto?")
    _, (note,) = await chat.say("yeah, the second one", _notes("yeah, the second one", context=context), _labels(1))
    assert note.context_message_id == turn
    assert note.context_quote.startswith("word") and note.context_quote.endswith("Kyoto?")
    assert 280 < len(note.context_quote) <= 300


async def test_words_about_pasted_text_say_which(chat):
    await chat.answer("How was the trip?")
    text = "my sister sent me this\n\nWhy Cold Showers Fail\nThey do.\n\nI like tea"
    pasted = [{"n": 1, "first": "Why Cold", "last": "They do."}]
    for words, kept in (("why cold showers fail", "Why Cold Showers Fail"), ("I like tea", None)):
        message, (note,) = await chat.say(text, {**_notes(
            "my sister sent me this", context={"turn": "pasted", "quote": words}
        ), "pasted": pasted}, _labels(1, provenance="agent_prompted"))
        assert note.context_quote == kept
        assert note.context_message_id == (message.id if kept else None)
        assert note.provenance == "organic"


async def test_no_context_is_made_up(chat):
    await chat.answer("How was the trip?")
    _, (note,) = await chat.say("I like tea", _notes("I like tea", context=None), _labels(1))
    assert note.context_quote is None
    long = "I like tea and I have a cat and I live here with my aunt"
    _, (note,) = await chat.say(long, _notes(long, context={"turn": 1, "quote": "nope"}), _labels(1))
    assert note.context_quote is None


# ── Provenance ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("confirms", "label", "stored"), [
    (True, "organic", "user_confirmed"), (False, "user_confirmed", "organic"),
    (False, "inferred", "organic"), ("yes", "agent_prompted", "agent_prompted"),
])
async def test_only_the_extractor_says_what_was_confirmed(chat, confirms, label, stored):
    await chat.answer("What do you drink?")
    context = {"turn": 1, "quote": "What do you drink?"}
    _, (note,) = await chat.say(
        "I like tea", _notes("I like tea", is_confirmation=confirms, context=context), _labels(1, provenance=label)
    )
    assert note.provenance == stored


async def test_nothing_is_prompted_unless_it_answers(chat):
    await chat.answer("How was the trip?")
    _, (note,) = await chat.say("I like tea", _notes("I like tea"), _labels(1, provenance="agent_prompted"))
    assert note.provenance == "organic"


@pytest.mark.parametrize(("text", "stored"), [
    ("no, it's $1,450 now", "organic"), ("$1,200. Actually, $1,450 now", "organic"),
    ("it's $1,450 now", "agent_prompted"),
])
async def test_a_correction_of_the_assistant_is_organic(chat, text, stored):
    await chat.answer("Is your rent $1,200?")
    context = {"turn": 1, "quote": "your rent $1,200"}
    _, (note,) = await chat.say(
        text, _notes("$1,450 now", context=context), _labels(1, provenance="agent_prompted")
    )
    assert note.provenance == stored


async def test_quoted_lines_and_code_are_pasted_whatever_the_model_says(chat):
    text = "Look:\n> I love rain\n```\nI like logs\n```\nI like tea. >:( I like ham"
    _, notes = await chat.say(
        text, _notes("I love rain", "I like logs", "I like tea", "I like ham"), _labels(2)
    )
    assert [n.content for n in notes] == ["I like tea", "I like ham"]


# ── The clear version beside the quote ──────────────────────────────


async def test_a_clear_version_is_kept_beside_the_quote_and_searched(chat):
    text = "The roof leaks. I'm saving for a new one. I like tea."
    _, notes = await chat.say(text, {"notes": [
        {"n": 1, "quote": "The roof leaks", "clear": None},
        {"n": 2, "quote": "I'm saving for a new one", "clear": "I'm saving for a new roof"},
        {"n": 3, "quote": "I like tea", "clear": "The user adores fine tea"},
    ]}, _labels(3))
    assert [(n.content, n.clear_text) for n in notes] == [
        ("The roof leaks", None), ("I'm saving for a new one", "I'm saving for a new roof"),
        ("I like tea", None),
    ]
    found = await chat.store.fts_search_ranked('"saving" AND "roof"', chat.peer_id)
    assert found == [notes[1].id]
    zvec, embedder = chat.worker_zvec, FakeEmbedder()
    assert zvec.fetch([notes[1].id])[notes[1].id] == pytest.approx(
        embedder.embed_document("I'm saving for a new roof")
    )
    assert "I'm saving for a new roof" in chat.deriver._client.post.call_args.kwargs[
        "json"]["messages"][-1]["content"]


async def test_the_clear_version_has_to_fit_what_is_stored(chat):
    """The note became the whole sentence, so "my sister lives" would claim more."""
    text = "My sister Kay called. I don't think she lives in Oslo now"
    _, notes = await chat.say(text, {"notes": [
        {"n": 1, "quote": "she lives in Oslo now", "clear": "my sister Kay lives in Oslo now"},
    ]}, _labels(1))
    assert [(n.content, n.clear_text) for n in notes] == [
        ("I don't think she lives in Oslo now", None)
    ]


async def test_quotes_made_one_note_are_made_clear_together(chat):
    text = "Kay is here. She isn't well, she coughs"
    _, notes = await chat.say(text, {"notes": [
        {"n": 1, "quote": "She isn't well", "clear": "Kay isn't well"},
        {"n": 2, "quote": "she coughs", "clear": "Kay coughs"},
    ]}, _labels(1))
    assert [n.clear_text for n in notes] == ["Kay isn't well. Kay coughs"]
