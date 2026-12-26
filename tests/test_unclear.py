"""Words that could mean more than one thing stay open until the user settles them."""

import pytest

from mnemosyne.models import Meaning, NewNote, Note, UnclearWord
from mnemosyne.pipeline.extraction import Reply, Source, Turn, build, read_points
from mnemosyne.retrieval.evidence import add_evidence
from mnemosyne.retrieval.messages import MessageSearch
from mnemosyne.retrieval.peer_card import build_peer_card, render_peer_card
from mnemosyne.retrieval.render import add_sources, render_message, render_note, unscored
from mnemosyne.utils.clear import clear_problem
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.unclear import decides, fill_in, leaves_open, words_in
from mnemosyne.vectors.notes import when_vector_id
from tests.fakes import FakeZvec
from tests.test_exact_words import _labels, chat  # noqa: F401
from tests.test_statements import _World, statement, world  # noqa: F401

CAR_BIKE = "I sold the car. I kept the bike. It's rusty."


def _word(word: str, *names: str, places: tuple[int, ...] = (0,), **fields) -> UnclearWord:
    return UnclearWord(
        word=word, places=list(places),
        meanings=[Meaning(text=n, message_id="m") for n in names], **fields,
    )


def _read(text: str, quotes: list[dict], *points: dict, turns=()) -> list[tuple]:
    """What the pipeline makes of a reply: each quote, its clear version, its open words."""
    source = Source(text, local_time("2026-12-26T12:00:00Z"), turns=tuple(turns), message_id="m")
    reply = Reply(dict(enumerate(quotes, start=1)), points=read_points({"points": list(points)}))
    return [
        (text[e.start:e.end], e.clear, {w.word: [m.text for m in w.meanings] for w in e.unclear})
        for e in build(source, reply, failed=False).excerpts
    ]


def _point(near: str, word: str, **fits: bool) -> dict:
    return {"in": near, "word": word, "could_be": {k.replace("_", " "): v for k, v in fits.items()}}


# ── Where an open word comes from ───────────────────────────────────


def test_the_car_and_the_bike():
    found = _read(CAR_BIKE, [{"quote": "It's rusty"}], _point("It's rusty", "it", the_car=True, the_bike=True))
    assert found == [("It's rusty", None, {"It": ["the car", "the bike"]})]


def test_a_reply_that_contradicts_itself_stays_open():
    found = _read(
        CAR_BIKE, [{"quote": "It's rusty", "clear": "The bike is rusty"}],
        _point("It's rusty", "it", the_car=True, the_bike=True),
    )
    assert found == [("It's rusty", None, {"It": ["the car", "the bike"]})]


def test_what_somebody_does_is_no_meaning():
    text = "I got the kiln and I can fire it alone. It fails sometimes."
    assert _read(text, [{"quote": "It fails sometimes."}],
                 _point("It fails", "it", fire=True, the_kiln=True))[0][2] == {}
    text = "Grab the rake or the hoe. There must be a shed. There it is."
    assert _read(text, [{"quote": "There must be a shed."}],
                 _point("There must", "there", the_rake=True, the_hoe=True))[0][2] == {}


def test_one_that_fits_is_filled_in():
    found = _read(
        CAR_BIKE, [{"quote": "It's rusty", "clear": "The bike is rusty"}],
        _point("It's rusty", "it", the_car=False, the_bike=True),
    )
    assert found == [("It's rusty", "The bike is rusty", {})]


@pytest.mark.parametrize(("text", "quote", "clear", "word", "meanings"), [
    ("I bought a kayak and a tent. It leaks.", "It leaks", "The kayak leaks", "It", ["a kayak", "a tent"]),
    ("My boss met my dentist. He smiled.", "He smiled.", "My boss smiled", "He", ["My boss", "my dentist"]),
])
def test_code_adds_what_rule_7_drops(text, quote, clear, word, meanings):
    assert _read(text, [{"quote": quote, "clear": clear}]) == [(quote, None, {word: meanings})]


@pytest.mark.parametrize(("text", "quote", "clear", "points"), [
    # The model weighed both and left one: it had a reason, but code still sees a rival.
    ("I bought a jacket and a watch. It ticks.", "It ticks", "The watch ticks",
     [_point("It ticks", "it", a_jacket=False, a_watch=True)]),
    # Where the rival's name ends is unsure.
    ("I bought a kayak and a tent yesterday. It leaks.", "It leaks", "The kayak leaks", []),
])
def test_no_flag_without_certain_rivals(text, quote, clear, points):
    assert _read(text, [{"quote": quote, "clear": clear}], *points) == [(quote, None, {})]


@pytest.mark.parametrize(("text", "quote", "point"), [
    ("The car, the bike. It's raining.", "It's raining", _point("It's raining", "it", the_car=True, the_bike=True)),
    ("the car or the bike. It's rusty, the bike I mean.", "It's rusty",
     _point("It's rusty", "it", the_car=True, the_bike=True)),
    ("Kay and Tom came. They stayed.", "They stayed", _point("They stayed", "they", Kay=True, Tom=True)),
    ("My sister Kay and my brother Tom came. She stayed.", "She stayed",
     _point("She stayed", "she", my_sister_Kay=True, my_brother_Tom=True)),
    ("she called again", "she called again", _point("she called again", "she")),
    ("The car broke. It's rusty.", "It's rusty", _point("It's rusty", "it", the_car=True, the_boat=True)),
    ("A flat in Leith. It's damp.", "It's damp", _point("It's damp", "it", flat=True, A_flat_in_Leith=True)),
    ("It was a nice break after soup.", "It was a nice break", _point("It was", "it", nice_break=True, soup=True)),
    ("a red one, a blue one. The red one fits.", "The red one fits", _point("The red one", "one", a_red=True, a_blue=True)),
], ids=["weather", "explained", "together", "gender", "nobody", "never said", "same thing", "said later", "says which"])
def test_when_in_doubt_no_flag(text, quote, point):
    (_, _, words), = _read(text, [{"quote": quote}], point)
    assert words == {}


def test_the_rest_of_a_short_answer_is_kept():
    turn = Turn("a", "assistant", "You have been a vegetarian since school, is that right?")
    clear = "I have been a vegetarian since school"
    found = _read("correct, for eleven years now", [{"quote": "correct", "clear": clear}], turns=[turn])
    assert found == [("correct, for eleven years now", f"{clear}, for eleven years now", {})]


def test_the_same_word_twice():
    text = "I have the car, the bike, a cat and a dog. it ran off and it rusted"
    quote = [{"quote": "it ran off and it rusted"}]
    pets, wheels = {"a_cat": True, "a_dog": True}, {"the_car": True, "the_bike": True}

    def _words(*points: dict) -> list[tuple]:
        source = Source(text, local_time("2026-12-26T12:00:00Z"), message_id="m")
        reply = Reply(dict(enumerate(quote, 1)), points=read_points({"points": list(points)}))
        (excerpt,) = build(source, reply, failed=False).excerpts
        return [(w.places, [m.text for m in w.meanings]) for w in excerpt.unclear]

    assert _words(_point("it ran off", "it", **pets), _point("it rusted", "it", **wheels)) == [
        ([0], ["a cat", "a dog"]), ([15], ["the car", "the bike"]),
    ]
    # One entry holds for both places when nothing else was said of the second.
    assert _words(_point("it ran off", "it", **pets)) == [([0, 15], ["a cat", "a dog"])]


@pytest.mark.parametrize("points", [None, "x", [1], [{"word": 3}], [{"word": "it", "could_be": ["a"]}]])
def test_malformed_points_do_no_harm(points):
    assert read_points({"points": points}) == []


async def test_through_the_pipeline_to_the_store(chat):  # noqa: F811
    reply = {
        "points": [_point("It's rusty", "it", the_car=True, the_bike=True)],
        "notes": [{"n": 1, "quote": "I kept the bike"}, {"n": 2, "quote": "It's rusty"}],
    }
    message, notes = await chat.say(CAR_BIKE, reply, _labels(2, keywords=["rust"]))
    bike, rusty = notes
    assert rusty.content == "It's rusty" and rusty.clear_text is None
    assert [(m.text, m.message_id) for m in rusty.unclear[0].meanings] == [
        ("the car", message.id), ("the bike", message.id),
    ]
    assert rusty.search_text == "It's rusty (the car or the bike)"
    for thing in ("car", "bike"):
        assert rusty.id in await chat.store.fts_search_ranked(f'"{thing}"', chat.peer_id)
    # The Scorer is told, and never decides.
    sent = chat.deriver._client.post.call_args_list[1].kwargs["json"]["messages"][1]["content"]
    assert '\\"it\\" could be the car or the bike' in sent

    shown = await add_sources(chat.store, [unscored(n) for n in notes])
    assert render_note(shown[1]).startswith(
        '2026-12-25, user: "It\'s rusty" (unclear: "it" could be the car or the bike)'
    )
    assert render_note(shown[1]).count("could be") == 1  # not again for its own passage
    assert '(unclear in the passage: "it" could be the car or the bike)' in render_note(shown[0])
    question, = shown[1].unclear
    assert question.model_dump() == {
        "note_id": rusty.id, "word": "it", "meanings": ["the car", "the bike"],
        "settle_with": {"method": "settle_word", "note_id": rusty.id, "word": "it"},
    }
    assert shown[1].model_dump()["unclear"] == [question.model_dump()]
    assert shown[0].unclear == [question]

    found = await MessageSearch(chat.store, _Embed(), FakeZvec()).search("rusty", chat.peer_id)
    assert found[0].unclear == [question]
    assert render_message(found[0]).endswith('(unclear: "it" could be the car or the bike)')


class _Embed:
    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


# ── Filling an answer in ────────────────────────────────────────────


@pytest.mark.parametrize(("content", "word", "answer", "clear"), [
    ("It's rusty", "It", "the bike", "The bike's rusty"),
    ("is it rusty?", "it", "a tent", "is the tent rusty?"),
    ("its chain broke", "its", "the bike", "the bike's chain broke"),
    ("it'll break", "it", "the bike", "the bike will break"),
    ("I called her", "her", "my aunt Vi", "I called my aunt Vi"),
    ("I told her everything", "her", "my aunt Vi", "I told her (my aunt Vi) everything"),
    ("we stayed there", "there", "Leeds", "we stayed there (Leeds)"),
    ("they're loud", "they", "the neighbours", "they're (the neighbours) loud"),
    ("the other one is mine", "the other one", "your car", "my car is mine"),
    ("that's old", "that", "the bike", "the bike's old"),
    ("that thing is old", "that", "the bike", "that (the bike) thing is old"),
    ("it's gone", "it", "both", "it's (both) gone"),
])
def test_filling_in_changes_only_the_word(content, word, answer, clear):
    entry = _word(word, places=(content.lower().index(word.lower()),), answer=answer)
    assert fill_in(content, [entry]) == clear
    assert fill_in(content, [entry.model_copy(update={"answer": None})]) is None


@pytest.mark.parametrize("content", [
    "I think it's rusty", "it isn't rusty", "it cost $40, maybe 50", "is it rusty?", "if it rains it's no use",
    "Dad says it's fine", "I never liked it", "it might snap by Monday",
])
def test_what_is_filled_in_passes_the_other_rules(content):
    entry = _word("it", places=(content.index("it"),), answer="the bike")
    problem = clear_problem(fill_in(content, [entry]), content, ["I kept the bike.", content], before=[])
    assert problem is None


# ── Settling ────────────────────────────────────────────────────────


async def _rusty(world: _World, **fields) -> Note:  # noqa: F811
    return await world.say(
        "It's rusty", unclear=[_word("It", "the car", "the bike")],
        keywords=["rust", "the car", "the bike"], **fields,
    )


async def test_settling_and_changing_the_answer(world):  # noqa: F811
    note = await _rusty(world, context_description="Matters when driving the car. Matters when repairing things.")
    settled = await world.writer.settle(world.peer_id, note.id, "it", "the bike", by="user")
    assert (settled.content, settled.clear_text) == ("It's rusty", "The bike's rusty")
    entry, = settled.unclear
    assert (entry.answer, entry.settled_by) == ("the bike", "user") and entry.settled_at
    assert settled.open_words == [] and settled.search_text == "The bike's rusty"
    assert settled.keywords == ["rust", "the bike"]
    assert settled.context_description == "Matters when repairing things."
    assert settled.is_buffered and settled.dreamed_at is None and settled.zvec_id == note.id
    day = local_time(entry.settled_at).date().isoformat()
    assert render_note(unscored(settled)) == (
        '2026-03-02, user: "It\'s rusty" (meaning: The bike\'s rusty) '
        f'(the user said on {day} that "it" is the bike)'
    )
    vector = world.embedder.embed_document("The bike's rusty")
    assert world.zvec.fetch([note.id])[note.id] == pytest.approx(vector)

    again = await world.writer.settle(world.peer_id, note.id, "It's", "bike.")
    assert again == settled  # nothing written, not even the time

    changed = await world.writer.settle(world.peer_id, note.id, "it", "the car")
    assert changed.clear_text == "The car's rusty" and changed.unclear[0].settled_by == "agent"
    assert [m.text for m in changed.unclear[0].meanings] == ["the car", "the bike"]
    assert not await world.store.fts_search_ranked('"bike"', world.peer_id)

    own = await world.writer.settle(world.peer_id, note.id, "it", "the user's old scooter")
    assert own.clear_text == "My old scooter's rusty"


async def test_a_line_that_goes_takes_its_vector_along(world):  # noqa: F811
    note = await _rusty(world, context_description="Matters when driving the car.")
    assert when_vector_id(note.id) in world.zvec._vectors
    await world.writer.settle(world.peer_id, note.id, "it", "the bike")
    assert when_vector_id(note.id) not in world.zvec._vectors


async def test_a_crash_before_indexing_leaves_no_old_vector(world, monkeypatch):  # noqa: F811
    note = await _rusty(world)

    async def _dies(notes: list[Note]) -> bool:
        raise RuntimeError("power cut")

    with monkeypatch.context() as patch:
        patch.setattr(world.writer, "index", _dies)
        with pytest.raises(RuntimeError):
            await world.writer.settle(world.peer_id, note.id, "it", "the bike")
    assert await world.store.get_unindexed_note_ids() == [note.id]
    await world.writer.index([await world.store.get_note(note.id)])
    vector = world.embedder.embed_document("The bike's rusty")
    assert world.zvec.fetch([note.id])[note.id] == pytest.approx(vector)


@pytest.mark.parametrize(("change", "message"), [
    ({"note_id": "nope"}, "no memory 'nope'"),
    ({"peer_id": "somebody"}, "no memory"),
    ({"word": "rusty"}, "unclear words are: 'it'"),
    ({"word": "she"}, "unclear words are: 'it'"),
    ({"answer": "  "}, "empty"),
    ({"answer": "that one"}, "does not say what"),
    ({"answer": "x" * 200}, "longer than"),
    ({"place": 7}, "no word of this memory"),
])
async def test_what_cannot_be_settled_says_why(world, change, message):  # noqa: F811
    note = await _rusty(world)
    asked = {"peer_id": world.peer_id, "note_id": note.id, "word": "it", "answer": "the bike"} | change
    with pytest.raises(ValueError, match=message):
        await world.writer.settle(**asked)
    assert await world.store.get_note(note.id) == note


async def test_outdated_notes_and_conclusions_point_to_the_right_one(world):  # noqa: F811
    note = await _rusty(world)
    await world.dream(lambda n, p: [statement("Either the user's car or bike is rusty.", (n["It's rusty"], "It's rusty"))])
    conclusion, = await world.store.get_statements(world.peer_id)
    with pytest.raises(ValueError, match=f"conclusion.*{note.id}"):
        await world.writer.settle(world.peer_id, conclusion.id, "it", "the bike")
    new = await world.feedback.record_correction(world.peer_id, None, note.id, "nothing is rusty")
    with pytest.raises(ValueError, match=new.id):
        await world.writer.settle(world.peer_id, note.id, "it", "the bike")


async def test_one_word_two_meanings_needs_a_place(world):  # noqa: F811
    note = await world.say("it ran off and it rusted", unclear=[
        _word("it", "a cat", "a dog"), _word("it", "the car", "the bike", places=(15,)),
    ])
    assert [q.settle_with["place"] for q in note.questions] == [0, 15]
    with pytest.raises(ValueError, match="place 0: a cat or a dog; place 15: the car or the bike"):
        await world.writer.settle(world.peer_id, note.id, "it", "the bike")
    half = await world.writer.settle(world.peer_id, note.id, "it", "the bike", place=15)
    assert half.clear_text == "it ran off and the bike rusted"
    assert [w.places for w in half.open_words] == [[0]]
    whole = await world.writer.settle(world.peer_id, note.id, "it", "a dog", place=0)
    assert whole.clear_text == "the dog ran off and the bike rusted"


async def test_a_word_nobody_flagged_can_be_settled_too(world):  # noqa: F811
    note = await world.say("she called again")
    assert note.questions == []
    settled = await world.writer.settle(world.peer_id, note.id, "she", "my aunt Vi")
    assert settled.clear_text == "my aunt Vi called again"
    clear = await world.say("it fits", clear_text="the key fits")
    with pytest.raises(ValueError, match="already understood"):
        await world.writer.settle(world.peer_id, clear.id, "it", "the car")


# ── The Dreamer ─────────────────────────────────────────────────────

THROAT = "it made my throat swell"
EITHER = "Either prawns or walnuts make the user's throat swell."


async def _throat(world: _World) -> Note:  # noqa: F811
    return await world.say(THROAT, unclear=[_word("it", "prawns", "walnuts")], emotional_weight=0.9)


def _writes(*contents: str, section: str = "limits", quote: str = THROAT):
    """Write these statements whenever the note is there and new."""
    def _write(n: dict[str, int], payload: dict) -> list[dict]:
        new = {note["n"] for note in payload["notes"] if note["new"]}
        return [statement(c, (n[quote], quote), section=section) for c in contents if n.get(quote) in new]
    return _write


@pytest.mark.parametrize(("content", "stands"), [
    ("The user's bike is rusty.", False),
    ("The user's car is rusty.", False),
    ("The user's car and bike are rusty.", False),
    ("Either the user's car or their bike is rusty.", True),
    ("Something the user owns is rusty.", True),
])
async def test_no_statement_decides(world, content, stands):  # noqa: F811
    await _rusty(world)
    await world.dream(lambda n, p: [statement(content, (n["It's rusty"], "It's rusty"))])
    assert await world.statements() == ([content] if stands else [])
    if world.model.judged:
        assert world.model.judged[0]["quotes"][0]["unclear"] == '"it" could be the car or the bike'


async def test_other_words_of_the_note_still_count(world):  # noqa: F811
    text = "I sold the car and I kept the bike, it is rusty"
    await world.say(text, unclear=[_word("it", "the car", "the bike", places=(36,))])
    await world.dream(lambda n, p: [statement("The user sold their car.", (n[text], "I sold the car"))])
    assert await world.statements() == ["The user sold their car."]


async def test_no_statement_names_what_the_user_ruled_out(world):  # noqa: F811
    note = await _throat(world)
    await world.dream(_writes(EITHER))
    await world.writer.settle(world.peer_id, note.id, "it", "prawns")
    wrong = "The user's throat swelled after prawns and walnuts."
    seen = []

    def _write(n: dict[str, int], payload: dict) -> list[dict]:
        seen.extend(payload.get("refused", ()))
        return _writes("Prawns make the user's throat swell." if seen else wrong)(n, payload)

    await world.dream(_write)
    assert seen == [{"content": wrong, "why": 'the user said that "it" is prawns and nothing else'}]
    assert await world.statements() == ["Prawns make the user's throat swell."]


async def test_a_neighbours_quote_does_not_help_to_decide(world):  # noqa: F811
    session = await world.store.create_session(world.peer_id)
    message = await world.store.add_message(session.id, world.peer_id, "user", CAR_BIKE)
    at = CAR_BIKE.index
    await world.writer.save(world.peer_id, [
        NewNote(content=q, source_start=at(q), source_end=at(q) + len(q), unclear=words)
        for q, words in (("I kept the bike", []), ("It's rusty", [_word("It", "the car", "the bike")]))
    ], source_message_id=message.id)
    await world.dream(lambda n, p: [statement(
        "The user's bike is rusty.", (n["I kept the bike"], "I kept the bike"), (n["It's rusty"], "It's rusty"),
    )])
    assert await world.statements() == [] and world.model.judged == []
    assert "nobody knows" in world.model.written[1]["refused"][0]["why"]


async def test_the_open_line_is_on_the_card(world):  # noqa: F811
    await _throat(world)
    await world.dream(_writes(EITHER, "The user is allergic to prawns."))
    card = render_peer_card(await build_peer_card(world.store, world.peer_id))
    assert card == (
        f'Limits:\n- {EITHER} (from 2026-03-02: "{THROAT}", unclear: "it" could be prawns or walnuts)'
    )
    line, = await add_evidence(world.store, [unscored(s) for s in await world.store.get_statements(world.peer_id)])
    assert line.unclear[0].settle_with["note_id"] == line.evidence[0].note.id


async def test_the_open_limit_stays_until_a_better_one_is_stored(world):  # noqa: F811
    note = await _throat(world)
    await world.dream(_writes(EITHER))
    await world.writer.settle(world.peer_id, note.id, "it", "prawns")
    assert await world.statements() == [EITHER]
    card = render_peer_card(await build_peer_card(world.store, world.peer_id))
    assert 'that "it" is prawns' in card

    # A run that finds nothing, and one whose statement is refused, leave it.
    await world.dream(lambda n, p: {"statements": [], "nothing": [1]})
    assert await world.statements() == [EITHER]
    await world.store._db.execute("UPDATE notes SET dreamed_at = NULL WHERE id = ?", (note.id,))
    await world.dream(_writes("The user is allergic to prawns."), judges=lambda item: {"verdict": "unsupported"})
    assert await world.statements() == [EITHER]

    # Neither the first call nor the second is shown the outgrown line.
    await world.store._db.execute("UPDATE notes SET dreamed_at = NULL WHERE id = ?", (note.id,))
    await world.dream(_writes("The user is allergic to prawns."))
    assert world.model.written[0]["statements"] == [] and "similar" not in world.model.judged[0]
    assert await world.statements() == ["The user is allergic to prawns."]


async def test_changing_the_answer_withdraws_all_of_the_first(world):  # noqa: F811
    note = await _throat(world)
    await world.dream(_writes(EITHER))
    await world.writer.settle(world.peer_id, note.id, "it", "prawns")
    await world.dream(_writes("The user is allergic to prawns."))
    # The open line is true again, and warns until the next run.
    await world.writer.settle(world.peer_id, note.id, "it", "walnuts")
    assert await world.statements() == [EITHER]
    await world.dream(_writes("The user is allergic to walnuts."))
    assert await world.statements() == ["The user is allergic to walnuts."]


async def test_neither_meaning_withdraws_the_open_limit_at_once(world):  # noqa: F811
    note = await _throat(world)
    await world.dream(_writes(EITHER))
    await world.writer.settle(world.peer_id, note.id, "it", "the beer")
    assert await world.statements() == []


async def test_an_open_line_that_is_no_limit_goes_at_once(world):  # noqa: F811
    note = await _rusty(world)
    await world.dream(_writes("Either the user's car or bike is rusty.", section=None, quote="It's rusty"))
    assert len(await world.statements()) == 1
    await world.writer.settle(world.peer_id, note.id, "it", "the bike")
    assert await world.statements() == []


@pytest.mark.parametrize("relation", ["same", "update", "conflict"])
async def test_an_open_note_neither_replaces_contradicts_nor_merges(world, relation, monkeypatch):  # noqa: F811
    monkeypatch.setattr("mnemosyne.dreamer.relations.RELATION_SIMILARITY_FLOOR", 0.1)
    old = await world.say("the bike is not rusty at all", "2026-03-01")
    new = await _rusty(world)
    asked = []
    await world.dream(relates=lambda a, b: asked.append((a, b)) or relation)
    assert asked == [("the bike is not rusty at all", "It's rusty")]
    notes = await world.store.get_notes_by_ids([old.id, new.id])
    assert all(n.canonical_note_id is None for n in notes.values())
    assert not await world.store.get_replacements([old.id, new.id])
    assert not await world.store.get_conflicts([old.id, new.id])

    # Settled, it is compared like any other. The other answer undoes that.
    await world.writer.settle(world.peer_id, new.id, "it", "the bike")
    await world.dream(relates=lambda a, b: "update")
    assert old.id in await world.store.get_replacements([old.id])
    await world.writer.settle(world.peer_id, new.id, "it", "the car")
    assert not await world.store.get_replacements([old.id])
    assert (await world.store.get_note(old.id)).dreamed_at is None


async def test_repeats_with_an_open_word_are_not_merged(world):  # noqa: F811
    first, second = await _rusty(world), await _rusty(world)
    await world.dream()
    assert not any(n.canonical_note_id for n in await world.store.list_notes(world.peer_id))
    for note in (first, second):
        await world.writer.settle(world.peer_id, note.id, "it", "the bike")
    await world.dream()
    counts = sorted(n.evidence_count for n in await world.store.list_notes(world.peer_id))
    assert counts == [1, 2]
    await world.writer.settle(world.peer_id, first.id, "it", "the car")  # the canonical one leaves
    notes = await world.store.list_notes(world.peer_id)
    assert not any(n.canonical_note_id for n in notes) and {n.evidence_count for n in notes} == {1}


async def test_the_rest_of_an_open_note_replaces_as_usual():
    text = "I moved to Rome, she's coming too"
    words = [_word("she", "Kay", "Bea", places=(17,))]
    assert words_in(text, "I moved to Rome", words) == []
    assert words_in(text, "she's coming", words) == words
    assert words_in("It's rusty and old", "old", [_word("It", "the car", "the bike")])


@pytest.mark.parametrize("step", ["relations", "dreamer", "verify"])
async def test_settled_during_a_run_nothing_of_the_old_reading_is_kept(world, step, monkeypatch):  # noqa: F811
    monkeypatch.setattr("mnemosyne.dreamer.relations.RELATION_SIMILARITY_FLOOR", 0.1)
    old = await world.say("the car is fine", "2026-03-01")
    note = await world.say("I drove it, it's rusty", unclear=[_word("it", "the car", "the bike", places=(8, 12))])
    await world.writer.settle(world.peer_id, note.id, "it", "the car")
    submit = world.model.submit_batch

    async def _submit(requests: list[dict], name: str) -> str:
        if name.startswith(step):
            await world.writer.settle(world.peer_id, note.id, "it", "the bike")
        return await submit(requests, name)

    world.model.submit_batch = _submit
    quote = "I drove it, it's rusty"
    await world.dream(
        lambda n, p: [statement("The user's car is rusty.", (n[quote], quote))] if quote in n else [],
        relates=lambda a, b: "update",
    )
    settled = await world.store.get_note(note.id)
    assert settled.unclear[0].answer == "the bike" and settled.dreamed_at is None
    assert not await world.store.get_replacements([old.id])
    if step != "relations":  # after that one, the statement prompt already shows the bike
        assert await world.statements() == []


def test_what_counts_as_deciding():
    word = _word("it", "the red bike", "the red car")
    assert decides("The user's bike is rusty.", word) and not leaves_open("The user's bike is rusty.", word)
    assert leaves_open("The bike or the car is rusty.", word) and not decides("The bike or the car is rusty.", word)
    assert not decides("Something red is rusty.", word)  # both are red: it names neither


# ── How notes without any are read ──────────────────────────────────


def test_a_note_without_open_words_reads_as_before():
    note = Note(id="n", peer_id="p", content="I row", created_at="2026-01-02T00:00:00Z", updated_at="x")
    assert render_note(unscored(note)) == '2026-01-02, user: "I row"'
    assert unscored(note).unclear == [] and note.search_text == "I row"
    assert NewNote(content="x").unclear == []
