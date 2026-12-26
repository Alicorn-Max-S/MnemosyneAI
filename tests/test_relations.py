"""Comparing notes: which pairs are asked about, and what may come of the answers."""

import json

import pytest

from mnemosyne.config import (
    RELATION_MAX_RECENT,
    TRUST_AGENT,
)
from mnemosyne.dreamer.chat_client import Refusal
from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.dreamer.orchestrator import DreamerOrchestrator
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.dreamer.prompts import RELATION_PROMPT
from mnemosyne.dreamer.relations import RelationFinder, read_relations
from mnemosyne.models import NewNote, Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.utils.clear import is_covered
from mnemosyne.utils.order import Place, said_before
from mnemosyne.utils.quotes import says_it_changed
from tests.fakes import FakeEmbedder, FakeZvec


class _Job:
    """A finished batch, with a refusal if the provider stopped it."""

    def __init__(self, refusal: Refusal | None = None) -> None:
        self.refusal = refusal


class _Model:
    """A backend whose relation answers come from a table of (words of a, words of b)."""

    def __init__(self, answers: dict[tuple[str, str], dict | str]) -> None:
        self.answers = answers
        self.asked: list[tuple[str, str]] = []
        self.pairs: list[dict] = []
        self.batches: list[list[dict]] = []
        self.broken: set[str] = set()  # words that make a request fail
        self.refusal: Refusal | None = None

    async def submit_batch(self, requests: list[dict], name: str) -> str:
        self.batches.append(requests)
        return name

    async def poll_until_done(self, name: str) -> _Job:
        return _Job(self.refusal)

    async def get_results(self, job: _Job) -> list[dict | None]:
        return [self._reply(request) for request in self.batches[-1]]

    def _reply(self, request: dict) -> dict | None:
        text = request["contents"][0]["parts"][0]["text"]
        if any(words in text for words in self.broken):
            return None
        if request["config"]["system_instruction"]["parts"][0]["text"] != RELATION_PROMPT:
            return {"links": [], "statements": []}
        entries = []
        for pair in json.loads(text)["pairs"]:
            key = pair["a"]["words"], pair["b"]["words"]
            self.asked.append(key)
            self.pairs.append(pair)
            answer = self.answers.get(key, "separate")
            if isinstance(answer, str):
                answer = {"relation": answer, "quote_a": key[0], "quote_b": key[1]}
            entries.append({"pair": pair["pair"], **answer})
        return {"relations": entries}


class _World:
    """One person's notes, with everything the Dreamer needs around them."""

    def __init__(self, store, peer_id: str, model: _Model) -> None:
        self.store, self.peer_id, self.model = store, peer_id, model
        embedder, zvec = FakeEmbedder(), FakeZvec()
        self.writer = NoteWriter(store, embedder, zvec)
        self.finder = RelationFinder(store, embedder, zvec)
        self.dreamer = DreamerOrchestrator(
            store, embedder, zvec, model, deriver=None, note_writer=self.writer
        )
        self.session_id: str | None = None

    async def say(self, text: str, day: int = 1, *quotes: str, **fields) -> list[Note]:
        """Store a message of the user with a note per quote, by default all of it."""
        if self.session_id is None:
            self.session_id = (await self.store.create_session(self.peer_id)).id
        message = await self.store.add_message(
            self.session_id, self.peer_id, "user", text,
            created_at=f"2026-01-{day:02d}T12:00:00.000Z",
            trust=fields.pop("trust", "user"),
        )
        return await self.writer.save(self.peer_id, [
            NewNote(content=q, source_start=text.index(q), source_end=text.index(q) + len(q),
                    **fields)
            for q in quotes or (text,)
        ], source_message_id=message.id)

    async def note(self, text: str, day: int = 1, **fields) -> Note:
        """Store a note on a day, in no conversation."""
        return (await self.writer.save(
            self.peer_id, [NewNote(content=text, **fields)],
            created_at=f"2026-01-{day:02d}T12:00:00.000Z",
        ))[0]

    async def newest(self, note: Note) -> str | None:
        """Return the words that replaced a note, or None if it holds."""
        found = await self.store.get_replacements([note.id])
        return found[note.id].newest[0].content if note.id in found else None


@pytest.fixture
async def world(store, monkeypatch) -> _World:
    # The stand-in embedder only counts shared words.
    monkeypatch.setattr("mnemosyne.dreamer.relations.RELATION_SIMILARITY_FLOOR", 0.5)
    peer = await store.create_peer("me")
    return _World(store, peer.id, _Model({}))


BERLIN, MUNICH, BACK = "I live in Berlin", "I live in Munich", "I live back in Berlin"
_MOVES = {
    (BERLIN, MUNICH): "update", (MUNICH, BERLIN): "update",
    (MUNICH, BACK): "update", (BERLIN, BACK): "same",
}


# ── Which pairs are asked about ─────────────────────────────────────


async def test_similar_notes_are_paired_once_older_first(world):
    await world.note(MUNICH, day=2)
    await world.note(BERLIN, day=1)
    await world.note("quantum physics lecture", day=3)
    await world.dreamer.run_cycle(world.peer_id)
    assert world.model.asked == [(BERLIN, MUNICH)]
    assert world.model.pairs[0]["a"] == {"on": "2026-01-01", "words": BERLIN}
    assert (await world.dreamer.run_cycle(world.peer_id)).requests_sent == 0


async def test_a_short_correction_meets_what_it_corrects(world):
    await world.say("The couch cost $1300", day=1)
    await world.say("no, it's $1400", day=2)
    world.model.answers = {("The couch cost $1300", "no, it's $1400"): "update"}
    result = await world.dreamer.run_cycle(world.peer_id)
    assert result.superseded == 1
    assert world.model.pairs[0]["b"]["said_before"] == "user: The couch cost $1300"


async def test_only_the_last_few_messages_are_looked_at(world):
    for day, text in enumerate(("alpha", "bravo", "charlie", "delta", "echo"), start=1):
        await world.say(text, day=day)
    await world.dreamer.run_cycle(world.peer_id)
    assert ("bravo", "echo") in world.model.asked
    assert ("alpha", "echo") not in world.model.asked


async def test_the_most_similar_of_a_long_message_are_kept(world):
    words = [f"word{n} thing{n}" for n in range(12)]
    await world.say("My rent is $900. " + ". ".join(words), 1, "My rent is $900", *words)
    await world.store._db.execute("UPDATE notes SET dreamed_at = 'x', is_buffered = 0")
    note, = await world.say("no, my rent is $1400 since the first of May and rising", day=2)
    await DedupProcessor(world.store).run(world.peer_id)
    pairs = await world.finder.find_pairs([await world.store.get_note(note.id)])
    assert len(pairs) == RELATION_MAX_RECENT
    assert "My rent is $900" in [p.older.content for p in pairs]


async def test_a_note_waiting_for_a_later_cycle_is_no_neighbour_yet(world):
    old, new = await world.note(BERLIN, 1), await world.note(MUNICH, 2)
    await DedupProcessor(world.store).run(world.peer_id)
    first = await world.store.get_note(old.id)
    assert await world.finder.find_pairs([first]) == []
    await world.store.mark_notes_dreamed([old.id])
    assert len(await world.finder.find_pairs([await world.store.get_note(new.id)])) == 1


async def test_an_agents_note_is_not_asked_against_an_older_one_of_the_user(world):
    await world.note(BERLIN, 1)
    await world.note(MUNICH, 2, trust=TRUST_AGENT)
    await world.dreamer.run_cycle(world.peer_id)
    assert world.model.asked == []


# ── What comes of the answers ───────────────────────────────────────


async def test_same_merges_and_counts_the_evidence(world):
    a, b = await world.note(BERLIN, 1), await world.note(BACK, 2)
    world.model.answers = {(BERLIN, BACK): "same"}
    assert (await world.dreamer.run_cycle(world.peer_id)).notes_deduped == 1
    assert (await world.store.get_note(b.id)).canonical_note_id == a.id
    assert (await world.store.get_note(a.id)).evidence_count == 2


@pytest.mark.parametrize(("first", "second", "fields"), [
    ("My rent is $900", "My rent is $1400", {}),
    ("I have two cats", "I have three cats", {}),
    ("My test is soon", "My test is very soon", {"event_start": "2026-02-01", "event_quote": "x"}),
])
async def test_same_is_refused_when_code_sees_a_difference(world, first, second, fields):
    await world.note(first, 1)
    await world.note(second, 2, **fields)
    world.model.answers = {(first, second): "same"}
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.notes_deduped, result.superseded) == (0, 0)


@pytest.mark.parametrize(("first", "second", "clear", "merged"), [
    # Said one after the other about the same company. A merge hid the worry.
    ("did mean Acme Auctions", "My aunt is rightly worried about giving them her passport",
     "My aunt is rightly worried about giving Acme Auctions her passport", 0),
    ("I row", "I row every day before work with my sister in Leeds", None, 0),
    ("I don't eat meat", "I'm a vegetarian", None, 0),  # true, and no harm done
    ("I can't stand coriander", "coriander is disgusting to me", None, 1),
    ("I love hiking in the mountains", "Mountain hikes are my favourite thing", None, 1),
    ("I drive a Volvo", "it's a Volvo", "my car is a Volvo", 1),
])
async def test_same_needs_words_that_show_it(world, first, second, clear, merged):
    await world.say(first, 1)
    await world.say(second, 2, clear_text=clear)
    world.model.answers = {(first, second): "same"}
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (first, second) in world.model.asked and result.notes_deduped == merged


async def test_two_notes_said_to_differ_are_not_merged_through_a_third(world):
    texts = "I like red wine", "I like red wine much", "I like red wine less"
    for day, text in enumerate(texts, start=1):
        await world.note(text, day)
    world.model.answers = {(texts[0], texts[1]): "same", (texts[0], texts[2]): "same"}
    assert (await world.dreamer.run_cycle(world.peer_id)).notes_deduped == 1


async def test_a_correction_stands_for_what_it_is_merged_with(world):
    wrong = await world.note("I live in Bonn", 1)
    early = await world.note(BERLIN, 2)
    fixed = await world.note(BACK, 3, correction_of=wrong.id)
    world.model.answers = {(BERLIN, BACK): "same"}
    await world.dreamer.run_cycle(world.peer_id)
    assert (await world.store.get_note(early.id)).canonical_note_id == fixed.id


async def test_the_model_does_not_decide_which_is_newer(world):
    """It is shown the pair in order of time, and only ever says that one replaces the other."""
    new = await world.note(BERLIN, 9)
    old = await world.note(MUNICH, 3)  # imported later, said earlier
    world.model.answers = _MOVES
    await world.dreamer.run_cycle(world.peer_id)
    assert await world.newest(old) == BERLIN
    assert await world.newest(new) is None


async def test_equal_times_without_an_order_are_a_conflict(world):
    a, b = await world.note(BERLIN, 1), await world.note(MUNICH, 1)
    world.model.answers = _MOVES
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.superseded, result.contradictions_found) == (0, 1)
    assert sorted(await world.store.get_conflicts([a.id, b.id])) == sorted([(a.id, b.id), (b.id, a.id)])


async def test_in_one_message_the_later_words_win(world):
    joke, plan = await world.say(
        "I'm never flying again. Lost my bag too. Just kidding, we booked Tokyo for May.", 1,
        "I'm never flying again", "Just kidding, we booked Tokyo for May",
    )
    world.model.answers = {(joke.content, plan.content): "update"}
    await world.dreamer.run_cycle(world.peer_id)
    assert await world.newest(joke) == plan.content
    assert await world.newest(plan) is None


@pytest.mark.parametrize("answer", [
    {"relation": "update", "quote_a": BERLIN, "quote_b": "I moved to Munich"},
    {"relation": "update", "quote_a": None, "quote_b": MUNICH},
    {"relation": "update", "quote_a": "I live in", "quote_b": "I live in"},
    {"relation": "update", "still": True, "quote_a": BERLIN, "quote_b": MUNICH},
    {"relation": "update", "kind": "several", "quote_a": BERLIN, "quote_b": MUNICH},
    {"relation": "replaces", "quote_a": BERLIN, "quote_b": MUNICH},
])
async def test_an_answer_that_does_not_hold_up_changes_nothing(world, answer):
    a, b = await world.note(BERLIN, 1), await world.note(MUNICH, 2)
    world.model.answers = {(BERLIN, MUNICH): answer}
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.superseded, result.contradictions_found, result.notes_deduped) == (0, 0, 0)
    assert await world.store.get_replacements([a.id, b.id]) == {}


async def test_what_cannot_change_is_a_conflict_unless_corrected(world):
    texts = "I was born in Oslo", "I was born in Bergen", "no, I was born in Rome"
    for day, text in enumerate(texts, start=1):
        await world.note(text, day)
    world.model.answers = {
        pair: {"relation": "update", "kind": "fixed", "quote_a": pair[0], "quote_b": pair[1]}
        for pair in ((texts[0], texts[1]), (texts[1], texts[2]))
    }
    result = await world.dreamer.run_cycle(world.peer_id)
    assert result.superseded == 1
    assert result.contradictions_found == 0  # Bergen was corrected first


async def test_a_user_replaces_an_agents_note_and_never_merges_with_it(world):
    agent = await world.note(BERLIN, 1, trust=TRUST_AGENT)
    await world.note(MUNICH, 2)
    await world.note(BACK, 3)
    world.model.answers = {(BERLIN, MUNICH): "update", (BERLIN, BACK): "same"}
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.superseded, result.notes_deduped) == (1, 0)
    assert await world.newest(agent) == MUNICH


# ── Berlin, Munich, Berlin ──────────────────────────────────────────


@pytest.mark.parametrize("cycles", [[3], [1, 1, 1], [1, 2], [2, 1]])
@pytest.mark.parametrize("last", [BERLIN, BACK])
async def test_berlin_munich_berlin(world, cycles, last):
    world.model.answers = _MOVES
    said = iter(enumerate((BERLIN, MUNICH, last), start=1))
    notes = []
    for count in cycles:
        for _ in range(count):
            day, text = next(said)
            notes.append(await world.note(text, day))
        await world.dreamer.run_cycle(world.peer_id)
    berlin, munich, again = notes
    assert await world.newest(again) is None
    found = (await world.store.get_replacements([munich.id]))[munich.id]
    assert [n.id for n in found.newest] == [again.id]  # not the older Berlin

    # And Paris after that replaces both.
    world.model.answers |= {(last, "I live in Paris"): "update"}
    paris = await world.note("I live in Paris", 8)
    await world.dreamer.run_cycle(world.peer_id)
    for note in notes:
        assert await world.newest(note) == paris.content


async def test_a_replaced_note_said_again_stays_a_note_of_its_own(world):
    world.model.answers = _MOVES
    first, _ = await world.note(BERLIN, 1), await world.note(MUNICH, 2)
    await world.dreamer.run_cycle(world.peer_id)
    again = await world.note(BERLIN, 3)
    assert (await DedupProcessor(world.store).run(world.peer_id)).notes_merged == 0
    assert (await world.store.get_note(again.id)).canonical_note_id is None


# ── Only a part of a note was replaced ──────────────────────────────


async def test_the_rest_of_a_partly_replaced_note_still_counts(world):
    both = "I live in Berlin with my sister Ana"
    old = await world.note(both, 1)
    statement, = await world.writer.save(world.peer_id, [
        NewNote(content="The user has a sister", note_type="inference", is_buffered=False)
    ])
    await world.store.create_link(statement.id, old.id, "derived_from")
    await world.note(MUNICH, 2)
    world.model.answers = {
        (both, MUNICH): {"relation": "update", "quote_a": BERLIN, "quote_b": MUNICH},
    }
    await world.dreamer.run_cycle(world.peer_id)
    replaced = (await world.store.get_replacements([old.id]))[old.id]
    assert not replaced.is_whole and replaced.parts[0].quote == BERLIN
    assert (await world.store.get_note(statement.id)).is_invalidated

    # It still meets what is said about the other part.
    gone = "my sister Ana moved out in Berlin"
    await world.note(gone, 3)
    world.model.answers[(both, gone)] = {
        "relation": "update", "quote_a": "with my sister Ana", "quote_b": "moved out",
    }
    await world.dreamer.run_cycle(world.peer_id)
    replaced = (await world.store.get_replacements([old.id]))[old.id]
    assert replaced.is_whole and [p.quote for p in replaced.parts] == [BERLIN, "with my sister Ana"]


async def test_evidence_goes_back_only_while_a_part_of_it_holds(world):
    old, other = await world.note("I live in Berlin with Ana", 1), await world.note("tea is nice", 1)
    new = await world.note(MUNICH, 2)
    for quote, goes_back in ((BERLIN, True), (None, False)):
        statement, = await world.writer.save(world.peer_id, [
            NewNote(content=f"Conclusion {quote}", note_type="inference", is_buffered=False)
        ])
        for note in (old, other):
            await world.store.create_link(statement.id, note.id, "derived_from")
        await world.store.mark_notes_dreamed([old.id, other.id, new.id])
        await world.store._db.execute("DELETE FROM links WHERE link_type = 'supersedes'")
        assert await world.store.supersede_note(old.id, new.id, quote)
        assert ((await world.store.get_note(old.id)).dreamed_at is None) is goes_back
        assert (await world.store.get_note(other.id)).dreamed_at is None


@pytest.mark.parametrize(("text", "parts", "covered"), [
    ("rent is $900 a month", ["rent is $900 a month"], True),
    ("I live in Berlin and we love it", ["I live in Berlin", "love it"], True),
    ("I live in Berlin with my sister Ana", ["I live in Berlin"], False),
    ("So I live in Berlin now.", ["I live in Berlin"], True),
    ("I live in Berlin", ["Munich"], False),
])
def test_is_covered(text, parts, covered):
    assert is_covered(text, parts) is covered


# ── The store ───────────────────────────────────────────────────────


async def test_no_circles(world):
    a, b, c = [await world.note(f"fact {n}", 1) for n in "abc"]
    assert await world.store.supersede_note(a.id, b.id)
    assert await world.store.supersede_note(b.id, c.id)
    assert not await world.store.supersede_note(c.id, a.id)
    assert not await world.store.supersede_note(a.id, a.id)
    assert await world.newest(a) == c.content


async def test_a_correction_takes_over_what_was_replaced_but_not_being_replaced(world):
    berlin, munich, paris = [await world.note(t, d) for d, t in enumerate(
        (BERLIN, MUNICH, "I live in Paris"), start=1)]
    await world.store.supersede_note(berlin.id, munich.id)
    await world.store.supersede_note(munich.id, paris.id)
    fixed = await world.note("I live in Mainz", 9, correction_of=munich.id)
    await world.store.invalidate_note(munich.id, invalidated_by=fixed.id)
    assert await world.newest(berlin) == fixed.content
    assert await world.newest(fixed) is None


async def test_deleting_the_newer_note_brings_the_old_one_back(world):
    old, new = await world.note(BERLIN, 1), await world.note(MUNICH, 2)
    await world.store.supersede_note(old.id, new.id)
    await world.store.mark_notes_dreamed([old.id])
    await world.store.delete_note(new.id)
    assert await world.newest(old) is None
    assert (await world.store.get_note(old.id)).dreamed_at is None


async def test_conflicts_without_checked_quotes_do_not_count(world):
    a, b = await world.note(BERLIN, 1), await world.note(MUNICH, 2)
    await world.store.create_link(a.id, b.id, "contradicts", metadata={"description": "old"})
    assert await world.store.get_conflicts([a.id, b.id]) == []


def test_order_in_time():
    base = Place("2026-01-01", "s", 5, 10, "a")
    assert said_before(base, base._replace(created_at="2026-01-02")) is True
    assert said_before(base, base._replace(start=3)) is False
    assert said_before(base, base._replace(message_number=6, start=0)) is True
    assert said_before(base, base._replace(session_id="other", message_number=6)) is None
    assert said_before(base, base._replace(message_number=0)) is None
    assert said_before(base, base) is None


@pytest.mark.parametrize(("text", "changed"), [
    ("I left the post office", True), ("I used to drive a Skoda", True), ("no, at 5", True),
    ("I drive a Volvo", False), ("I work for the council", False),
])
def test_says_it_changed(text, changed):
    assert says_it_changed(text) is changed


@pytest.mark.parametrize("reply", [None, [], {}, {"relations": "x"}, {"relations": []},
                                   {"relations": [{"pair": "x", "relation": "same"}]}])
def test_a_reply_without_an_answer(reply):
    assert read_relations(reply) is None


async def test_unknown_pair_numbers_are_ignored(world):
    await world.note(BERLIN, 1)
    await world.note(MUNICH, 2)
    await DedupProcessor(world.store).run(world.peer_id)
    pairs = await world.finder.find_pairs(await world.store.get_canonical_notes(world.peer_id))
    counts = await DreamerProcessor(world.store).process_relations(
        [{"relations": [{"pair": n, "relation": "update", "quote_a": BERLIN, "quote_b": MUNICH}
                        for n in (0, 2, 99)]}], pairs
    )
    assert counts.superseded == 0


# ── The cycle ───────────────────────────────────────────────────────


async def test_only_notes_whose_requests_were_answered_are_done(world, monkeypatch):
    monkeypatch.setattr("mnemosyne.dreamer.task_builder.RELATION_PAIRS_PER_REQUEST", 1)
    monkeypatch.setattr("mnemosyne.dreamer.orchestrator.RELATION_PAIRS_PER_REQUEST", 1)
    monkeypatch.setattr("mnemosyne.dreamer.processor.RELATION_PAIRS_PER_REQUEST", 1)
    for day, text in enumerate((BERLIN, MUNICH, "my cat sleeps", "my cat never sleeps"), start=1):
        await world.note(text, day)
    world.model.answers = _MOVES
    relation, world.model.broken = world.model._reply, set()

    def _cats_fail(request: dict) -> dict | None:
        """Fail the comparison of the cats and nothing else."""
        text = request["contents"][0]["parts"][0]["text"]
        return None if '"a"' in text and "cat" in text else relation(request)

    world.model._reply = _cats_fail
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.superseded, result.notes_dreamed, result.notes_waiting) == (1, 2, 2)
    assert result.stopped is None and len(result.failed_note_ids) == 2
    # Left out, they cost nothing more.
    again = await world.dreamer.run_cycle(world.peer_id, skip=result.failed_note_ids)
    assert (again.requests_sent, again.notes_waiting) == (0, 2)


async def test_a_cycle_takes_the_oldest_and_leaves_the_rest(world, monkeypatch):
    monkeypatch.setattr("mnemosyne.dreamer.orchestrator.DREAM_NOTES_PER_CYCLE", 2)
    for day, text in ((3, "gamma"), (1, "alpha"), (2, "beta")):
        await world.note(text, day)
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.notes_dreamed, result.notes_waiting) == (2, 1)
    left, = await world.store.get_canonical_notes(world.peer_id, undreamed_only=True)
    assert left.content == "gamma"


async def test_a_replaced_note_is_not_sent_on(world):
    await world.note(BERLIN, 1, durability="permanent")
    await world.note(MUNICH, 2, durability="permanent")
    world.model.answers = _MOVES
    await world.dreamer.run_cycle(world.peer_id)
    later = json.dumps(world.model.batches[1])
    assert "Munich" in later and "Berlin" not in later


async def test_answers_are_kept_when_the_provider_stops_halfway(world):
    await world.note(BERLIN, 1)
    munich = await world.note(MUNICH, 2)
    world.model.answers = _MOVES
    world.model.refusal = Refusal(402, "inworld", "no credits", unsent=3)
    result = await world.dreamer.run_cycle(world.peer_id)
    assert (result.superseded, result.notes_dreamed, result.stopped_status) == (1, 0, 402)
    assert len(world.model.batches) == 1  # and nothing more was sent
    assert (await world.store.get_note(munich.id)).dreamed_at is None


