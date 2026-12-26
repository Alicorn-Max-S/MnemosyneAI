"""Statements over whole Dreamer cycles: groups, both calls, repeats, growth, corrections."""

import pytest

from mnemosyne.config import STATEMENT_GROUP_NOTES, STATEMENT_NEW_NOTES
from mnemosyne.dreamer.orchestrator import CycleResult, DreamerOrchestrator
from mnemosyne.dreamer.statements import StatementMaker
from mnemosyne.models import Meaning, NewNote, Note, UnclearWord
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement import create_feedback_processor, create_qvalue_tracker
from mnemosyne.retrieval.peer_card import build_peer_card
from tests.fakes import FakeColBERT, FakeDreamer, FakeEmbedder, FakeZvec


def statement(content: str, *evidence: tuple[int, str], **fields: object) -> dict:
    """A statement as the first model writes it."""
    return {
        "kind": "fact", "content": content, "about": "user", "when": "Matters at dinner.",
        "section": None, "keywords": ["food"],
        "evidence": [{"n": n, "quote": quote} for n, quote in evidence], **fields,
    }


class _World:
    """One person's memory, with a Dreamer whose answers the test writes."""

    def __init__(self, store, peer_id: str) -> None:
        self.store, self.peer_id, self.model = store, peer_id, FakeDreamer()
        self.embedder, self.zvec = FakeEmbedder(), FakeZvec()
        self.writer = NoteWriter(
            store, self.embedder, self.zvec, colbert_reranker=FakeColBERT()
        )
        self.dreamer = DreamerOrchestrator(
            store, self.embedder, self.zvec, self.model, None, note_writer=self.writer
        )
        self.feedback = create_feedback_processor(store, create_qvalue_tracker(store), self.writer)

    async def say(self, content: str, day: str = "2026-03-02", **fields: object) -> Note:
        session = await self.store.create_session(self.peer_id)
        note, = await self.writer.save(
            self.peer_id, [NewNote(content=content, **fields)],
            session_id=session.id, created_at=f"{day}T12:00:00Z",
        )
        return note

    async def dream(self, writes=None, judges=None, relates=None) -> CycleResult:
        """Run one cycle. `writes` maps the words of a note to its number."""
        fresh = FakeDreamer(writes, judges, relates)
        self.model.writes, self.model.judges = fresh.writes, fresh.judges
        self.model.relates = fresh.relates
        self.model.written, self.model.judged, self.model.batches = [], [], []
        return await self.dreamer.run_cycle(self.peer_id)

    async def statements(self) -> list[str]:
        return [s.content for s in await self.store.get_statements(self.peer_id)]

    async def quotes(self, content: str) -> set[str]:
        """The quotes that a live statement rests on."""
        found, = [s for s in await self.store.get_statements(self.peer_id) if s.content == content]
        return {e.quote for e in (await self.store.get_evidence([found.id])).get(found.id, [])}


@pytest.fixture
async def world(store) -> _World:
    return _World(store, (await store.create_peer("me")).id)


SHRIMP = "shrimp made my throat close up again"
ALLERGIC = "The user is allergic to shrimp."


def _allergy(n: dict[str, int], payload: dict) -> list[dict]:
    """Write the allergy whenever its note is there and new."""
    new = {note["n"] for note in payload["notes"] if note["new"]}
    return [statement(ALLERGIC, (n[SHRIMP], SHRIMP), limit="body")] if n.get(SHRIMP) in new else []


# ── One cycle ───────────────────────────────────────────────────────


async def test_a_statement_is_stored_with_all_it_needs(world):
    note = await world.say(SHRIMP, emotional_weight=0.9)
    result = await world.dream(_allergy)
    assert (result.statements_found, result.statements_rejected, result.notes_waiting) == (1, 0, 0)
    found, = await world.store.get_statements(world.peer_id)
    assert (found.note_type, found.statement_kind, found.card_section, found.provenance, found.trust) == (
        "inference", "fact", "limits", "inferred", "agent"
    )
    assert found.durability == "permanent" and found.created_at == note.created_at
    assert found.context_description == "Matters at dinner." and found.importance > 0.5
    assert {found.id, f"{found.id}#when"} <= world.zvec._vectors.keys()
    assert await world.store.get_note_ids_with_colbert_tokens([found.id])
    assert await world.quotes(ALLERGIC) == {SHRIMP}
    assert (await world.store.get_note(note.id)).content == SHRIMP


async def test_the_second_call_sees_the_words_and_not_the_reasons(world):
    await world.say(SHRIMP)
    await world.dream(_allergy)
    item, = world.model.judged
    assert item == {"n": 1, "kind": "fact", "statement": ALLERGIC,
                    "quotes": [{"on": "2026-03-02", "words": SHRIMP}]}


async def test_what_the_second_call_refuses_is_not_stored(world):
    await world.say("I went to the gym")
    result = await world.dream(
        lambda n, _: [statement("The user goes to the gym daily.", (1, "I went to the gym"))],
        lambda item: {"meant": False},
    )
    assert (result.statements_found, result.statements_rejected) == (0, 1)
    assert await world.statements() == [] and result.notes_waiting == 0
    assert len(world.model.written) == 1  # no second try for a joke


async def test_a_refused_statement_gets_one_second_try(world):
    await world.say(SHRIMP)
    too_strong = "The user nearly died of shrimp."

    def _writes(n: dict, payload: dict) -> list[dict]:
        text = ALLERGIC if payload.get("refused") else too_strong
        return [statement(text, (n[SHRIMP], SHRIMP), limit="body")]

    result = await world.dream(
        _writes, lambda i: {"adds": "nearly died"} if i["statement"] == too_strong else {}
    )
    first, second = world.model.written
    assert "refused" not in first
    assert second["refused"] == [{"content": too_strong,
                                  "why": "it says more than the quotes: nearly died"}]
    assert (result.statements_found, result.statements_rejected) == (1, 1)
    assert await world.statements() == [ALLERGIC]

    # Not a third time.
    await world.say("and scallops make my throat close up")
    await world.dream(lambda n, p: [statement(too_strong, (1, p["notes"][0]["words"]), limit="body")],
                      lambda i: {"adds": "nearly died"})
    assert len(world.model.written) == 2


@pytest.mark.parametrize("missing", ["statements", "verdict"])
async def test_a_note_waits_until_its_claims_are_judged(world, missing):
    await world.say(SHRIMP)
    if missing == "statements":
        result = await world.dream(lambda n, p: {"something": "else"})
    else:
        result = await world.dream(_allergy, lambda item: None)
    assert result.notes_waiting == 1 and len(result.failed_note_ids) == 1
    assert (await world.dream(_allergy)).statements_found == 1
    assert (await world.dream(_allergy)).requests_sent == 0


async def test_evidence_corrected_while_the_check_ran_counts_no_more(world):
    note = await world.say(SHRIMP)
    maker: StatementMaker = world.dreamer._statements
    questions = maker.questions

    async def _slowly(*args):
        items = await questions(*args)
        await world.store.invalidate_note(note.id)
        return items

    maker.questions = _slowly
    assert (await world.dream(_allergy)).statements_found == 0
    assert await world.statements() == []


async def test_the_assistants_reply_is_shown_and_a_dispute_is_kept(world):
    session = await world.store.create_session(world.peer_id)
    text, reply = "garlic cures every cold", "There is no evidence for that."
    message = await world.store.add_message(session.id, world.peer_id, "user", text)
    await world.store.add_message(session.id, world.peer_id, "assistant", reply)
    await world.writer.save(world.peer_id, [
        NewNote(content=text, source_start=0, source_end=len(text))
    ], source_message_id=message.id)
    await world.dream(lambda n, _: [statement(
        "The user believes that garlic cures every cold.", (1, text),
        disputed_by="no evidence for that",
    )])
    assert world.model.written[0]["notes"][0]["assistant_replied"] == reply
    assert world.model.judged[0]["quotes"][0]["assistant_replied"] == reply
    found, = await world.store.get_statements(world.peer_id)
    evidence, = (await world.store.get_evidence([found.id]))[found.id]
    assert evidence.disputed_by == "no evidence for that"


# ── Groups ──────────────────────────────────────────────────────────


async def test_every_waiting_note_is_new_in_exactly_one_request(world):
    for i in range(45):
        await world.say(f"thing{i} other{i}")
    await world.dream()
    new = [[n["words"] for n in p["notes"] if n["new"]] for p in world.model.written]
    assert sorted(map(len, new)) == [5, 20, 20]
    assert len({w for words in new for w in words}) == 45
    assert all(n["n"] == i for p in world.model.written for i, n in enumerate(p["notes"], 1))

    # Later, a new note brings the known ones that are like it, however old, and no others.
    await world.say("thing7 other7 again", "2026-09-01")
    await world.dream()
    shown = world.model.written[0]["notes"]
    assert [(n["words"], n["new"]) for n in shown] == [
        ("thing7 other7", False), ("thing7 other7 again", True)
    ]


async def test_the_notes_of_one_message_stay_together(world):
    for i in range(30):
        await world.say(f"thing{i} other{i}", "2026-03-01")
    texts = [f"Red{i} fox{i}. Blue{i} sea{i}. Old{i} oak{i}." for i in range(8)]
    session = await world.store.create_session(world.peer_id)
    for text in texts:
        message = await world.store.add_message(session.id, world.peer_id, "user", text)
        parts = [part.strip() + "." for part in text.split(".") if part.strip()]
        await world.writer.save(world.peer_id, [
            NewNote(content=p, source_start=text.index(p), source_end=text.index(p) + len(p))
            for p in parts
        ], source_message_id=message.id)
    await world.dream()
    new = [{n["words"] for n in p["notes"] if n["new"]} for p in world.model.written]
    assert max(map(len, new)) <= STATEMENT_NEW_NOTES and sum(map(len, new)) == 54
    for i in range(8):
        assert sum(f"Red{i} fox{i}." in words for words in new) == 1
        assert any({f"Red{i} fox{i}.", f"Blue{i} sea{i}.", f"Old{i} oak{i}."} <= w for w in new)


async def test_a_group_has_a_limit(world):
    for i in range(STATEMENT_GROUP_NOTES + 5):
        await world.say(f"tea is lovely {i}")
    await world.dream()
    await world.say("tea is lovely")
    await world.dream()
    assert len(world.model.written[0]["notes"]) == STATEMENT_GROUP_NOTES
    assert STATEMENT_NEW_NOTES < STATEMENT_GROUP_NOTES


async def test_what_may_not_be_evidence_is_not_offered(world):
    await world.say("the user drinks tea", trust="agent")
    old = await world.say("I live in Berlin with my sister Ana")
    gone = await world.say("I drive a Volvo")
    new = await world.say("I moved to Munich", "2026-05-01")
    await world.store.supersede_note(old.id, new.id, "I live in Berlin")
    await world.store.supersede_note(gone.id, new.id, "I drive a Volvo")
    await world.dream()
    shown = {n["words"]: n for p in world.model.written for n in p["notes"]}
    assert shown.keys() == {"I live in Berlin with my sister Ana", "I moved to Munich"}
    assert shown["I live in Berlin with my sister Ana"]["gone"] == ["I live in Berlin"]


async def test_notes_in_conflict_are_marked_and_each_keeps_its_statement(world):
    nuts, none = "I'm allergic to nuts", "I'm not allergic to anything"
    await world.say(nuts)
    await world.say(none, "2026-06-10")
    await world.dream(
        lambda n, _: [statement("The user is allergic to nuts.", (n[nuts], nuts), limit="body"),
                      statement("The user says they have no allergies.", (n[none], none))],
        relates=lambda a, b: "conflict",
    )
    shown = {n["words"]: n for n in world.model.written[0]["notes"]}
    assert shown[nuts]["conflicts_with"] == [shown[none]["n"]]
    card = await build_peer_card(world.store, world.peer_id)
    line, = card.sections["limits"]
    assert line.said_otherwise == [{"quote": none, "on": "2026-06-10"}]


# ── The same statement again ────────────────────────────────────────


async def test_two_groups_that_write_the_same_words_share_their_evidence(world):
    for i in range(STATEMENT_NEW_NOTES + 5):
        await world.say(f"thing{i} other{i} no nuts")
    result = await world.dream(lambda n, p: [
        statement("The user eats no nuts.", (1, p["notes"][0]["words"]))
    ])
    assert len(world.model.written) == 2 and len(world.model.judged) == 1
    assert result.statements_found == 1
    assert len(await world.quotes("The user eats no nuts.")) == 2


async def test_same_as_an_earlier_claim_of_the_batch(world):
    a, b = "no nuts for me", "nuts are bad for me"
    await world.say(a)
    await world.say(b, "2026-03-05")
    first, second = "The user eats no nuts.", "The user eats no nuts at all."
    writes = lambda n, _: [statement(first, (n[a], a)), statement(second, (n[b], b))]  # noqa: E731

    def _same(item: dict) -> dict:
        rivals = {s["statement"]: s["id"] for s in item.get("similar", [])}
        return {"same_as": rivals.get(second)}

    assert (await world.dream(writes, _same)).statements_found == 1
    assert await world.quotes(second) == {a, b}  # the one that says more was judged first
    assert "similar" not in world.model.judged[0]


async def test_a_claim_stands_alone_when_the_one_it_repeats_was_refused(world):
    a, b = "no nuts for me", "nuts are bad for me"
    await world.say(a)
    await world.say(b)
    await world.dream(
        lambda n, _: [statement("The user eats no nuts.", (n[a], a)),
                      statement("The user eats no nuts at all.", (n[b], b))],
        lambda i: {"adds": "x"} if "similar" not in i else {"same_as": i["similar"][0]["id"]},
    )
    assert await world.statements() == ["The user eats no nuts."]


async def test_same_as_with_another_number_is_no_repeat(world):
    a, b = "my gym costs 30 a month", "my rent costs 900 a month"
    await world.say(a)
    await world.say(b)
    await world.dream(
        lambda n, _: [statement("The user pays 30 a month.", (n[a], a)),
                      statement("The user pays 900 a month.", (n[b], b))],
        lambda i: {"same_as": i["similar"][0]["id"]} if "similar" in i else {},
    )
    assert len(await world.statements()) == 2


# ── Growing ─────────────────────────────────────────────────────────


async def _allergic(world: _World) -> None:
    await world.say(SHRIMP)
    await world.dream(_allergy)


async def test_more_evidence_months_later(world):
    await _allergic(world)
    again = "shrimp got me again and my throat closed"
    await world.say(again, "2026-09-01")
    supported = lambda n, p: {"statements": [], "supported": [  # noqa: E731
        {"id": p["statements"][0]["id"], "evidence": [{"n": n[again], "quote": again}]}
    ]}
    result = await world.dream(supported, lambda item: {"verdict": "partly"})
    assert result.statements_rejected == 1 and await world.quotes(ALLERGIC) == {SHRIMP}

    note, = [n for n in await world.store.list_notes(world.peer_id) if n.content == again]
    await world.store.update_note(note.id, dreamed_at=None)
    result = await world.dream(supported)
    assert result.statements_found == 0  # no new one
    assert await world.quotes(ALLERGIC) == {SHRIMP, again}
    found, = await world.store.get_statements(world.peer_id)
    assert (found.created_at, found.evidence_count) == (note.created_at, 2)


@pytest.mark.parametrize("keeps", [True, False])
async def test_a_wider_statement_takes_the_place_of_an_older_one(world, keeps):
    await _allergic(world)
    crab = "crab made my throat close up too"
    await world.say(crab, "2026-09-01")
    wider = "The user is allergic to shrimp and crab."
    await world.dream(
        lambda n, p: [statement(wider, (n[crab], crab), replaces=p["statements"][0]["id"])],
        lambda item: {"keeps": keeps},
    )
    item, = world.model.judged
    assert item["replaces"] == ALLERGIC and "similar" not in item
    assert [q["words"] for q in item["quotes"]] == [SHRIMP, crab]
    assert await world.quotes(wider) == {SHRIMP, crab}
    assert await world.statements() == ([wider] if keeps else [wider, ALLERGIC])
    if keeps:  # it was a limit and stays one, although the model forgot to say so
        card = await build_peer_card(world.store, world.peer_id)
        assert [r.note.content for r in card.sections["limits"]] == [wider]


# ── Corrections ─────────────────────────────────────────────────────


async def test_correcting_the_words_takes_the_statement_and_its_card_line_along(world):
    await _allergic(world)
    note, = [n for n in await world.store.list_notes(world.peer_id) if n.content == SHRIMP]
    assert (await build_peer_card(world.store, world.peer_id)).sections
    await world.feedback.record_correction(
        world.peer_id, None, note.id, "that was the wasabi, shrimp is fine"
    )
    assert await world.statements() == []
    assert (await build_peer_card(world.store, world.peer_id)).sections == {}


async def test_a_correction_reaches_what_was_read_beside_the_words(world):
    """A note stands in the passage of its neighbours, and the Dreamer reads that too."""
    text = "Lilies everywhere. My chest got tight. Same as last year. Cake was good."
    session = await world.store.create_session(world.peer_id)
    message = await world.store.add_message(session.id, world.peer_id, "user", text)
    parts = ["Lilies everywhere.", "My chest got tight.", "Same as last year."]
    lilies, _, same = await world.writer.save(world.peer_id, [
        NewNote(content=p, source_start=text.index(p), source_end=text.index(p) + len(p)) for p in parts
    ], source_message_id=message.id)
    chest, year = "The user's chest got tight from lilies.", "The user's chest got tight last year too."
    await world.dream(lambda n, _: [statement(chest, (n[parts[1]], parts[1]), limit="body"),
                                    statement(year, (n[parts[2]], parts[2]))])
    assert len(await world.statements()) == 2
    await world.feedback.record_correction(world.peer_id, None, lilies.id, "it was the incense")
    assert await world.statements() == [year]  # the lilies are not in its passage

    await world.dream()
    shown = {n["words"]: n for n in world.model.written[0]["notes"]}
    assert shown[parts[1]]["passage"] == (
        "[words that no longer hold] My chest got tight. Same as last year."
    )
    assert "Lilies" not in str(world.model.written)
    assert (await world.store.get_message(message.id)).content == text


async def test_a_statement_the_user_corrected_does_not_come_back(world):
    await _allergic(world)
    wrong, = await world.store.get_statements(world.peer_id)
    fixed = await world.feedback.record_correction(
        world.peer_id, None, wrong.id, "I just don't like shrimp"
    )
    assert (fixed.note_type, fixed.trust) == ("observation", "user")  # their own words

    # The correction is compared with the words behind the wrong conclusion.
    asked = []
    await world.dream(relates=lambda a, b: asked.append((a, b)) or "separate")
    assert (SHRIMP, "I just don't like shrimp") in asked

    # In the same words, and then in others.
    note, = [n for n in await world.store.list_notes(world.peer_id) if n.content == SHRIMP]
    await world.store.update_note(note.id, dreamed_at=None)
    await world.dream(_allergy)
    assert world.model.judged == [] and len(world.model.written) == 1
    await world.store.update_note(note.id, dreamed_at=None)
    result = await world.dream(
        lambda n, _: [statement("The user is allergic to shrimp, sadly.", (n[SHRIMP], SHRIMP))],
        lambda item: {"same_as": item["similar"][0]["id"]},
    )
    assert result.statements_found == 0 and await world.statements() == []

    # Unless they say it again.
    again = "ok it IS the shrimp, my throat closed up"
    await world.say(again, "2099-01-01")
    await world.dream(lambda n, _: [statement(ALLERGIC, (n[again], again))])
    assert await world.statements() == [ALLERGIC]


# ── Fewer and better ────────────────────────────────────────────────


@pytest.mark.parametrize(("long_words", "short_words", "wide", "narrow"), [
    ("im not getting rid of the wallpaper app, it keeps my cpu at 12%", "nah the wallpaper app stays",
     "The user is not getting rid of the wallpaper app, which keeps their CPU at 12%.",
     "The user keeps the wallpaper app."),
    ("i still have the rash despite the cream, mostly after washing up, cleaning and cold days",
     "the rash is still there",
     "The user still has a rash despite a cream, mostly after washing up, cleaning and cold days.",
     "The user still has a rash."),
])
@pytest.mark.parametrize("wide_first", [True, False])
async def test_one_that_says_less_is_added_to_the_one_that_says_more(
    world, long_words, short_words, wide, narrow, wide_first
):
    """Also when only one of them has a number, and whichever the model writes first."""
    await world.say(long_words)
    await world.say(short_words, "2026-05-02")
    both = [(wide, long_words), (narrow, short_words)]
    await world.dream(
        lambda n, _: [statement(c, (n[q], q)) for c, q in (both if wide_first else both[::-1]) if q in n],
        lambda item: {"same_as": item["similar"][0]["id"]} if item["statement"] == narrow else {},
    )
    assert await world.statements() == [wide]
    assert await world.quotes(wide) == {long_words, short_words}


async def test_statements_with_different_numbers_are_never_the_same(world):
    first, second = "i pay 40 for the gym", "i pay 55 for the gym"
    await world.say(first)
    await world.say(second)
    await world.dream(
        lambda n, _: [statement("The user pays 40 for the gym.", (n[first], first)),
                      statement("The user pays 55 for the gym.", (n[second], second))],
        lambda item: {"same_as": item["similar"][0]["id"]} if item.get("similar") else {},
    )
    assert len(await world.statements()) == 2


@pytest.mark.parametrize("as_limit", [None, "promise"])
async def test_a_limit_named_in_the_wrong_field_is_not_lost(world, as_limit):
    words = "i told her id drive her on mondays"
    await world.say(words)
    said = "The user promised to drive her on Mondays."
    await world.dream(
        lambda n, _: [statement(said, (n[words], words), kind="promise", limit=as_limit)],
        lambda _: {"limit": "promise"},
    )
    found, = await world.store.get_statements(world.peer_id)
    assert (found.statement_kind, found.card_section, found.tags) == ("fact", "limits", ["promise"])


async def test_a_conversation_is_read_together_as_far_as_it_fits(world):
    """What somebody argues in ten messages is one view, whatever the words are."""
    talks = [await world.store.create_session(world.peer_id) for _ in range(2)]
    size = STATEMENT_NEW_NOTES + 5
    for i in range(size):
        for t, talk in enumerate(talks[:1] if i >= 6 else talks):
            await world.writer.save(
                world.peer_id, [NewNote(content=f"word{t}x{i} other{t}x{i}")],
                session_id=talk.id, created_at=f"2026-03-02T12:{i:02}:00Z",
            )
    await world.dream()
    new = [[n for n in p["notes"] if n["new"]] for p in world.model.written]
    assert [len(g) for g in new][0] == STATEMENT_NEW_NOTES
    assert {n["words"][:5] for n in new[0]} == {"word0"} and len({n["talk"] for n in new[0]}) == 1
    second = [n["words"][:5] for g in new[1:] for n in g]
    assert sorted(second) == ["word0"] * 5 + ["word1"] * 6


async def test_only_new_notes_are_shown_with_what_stood_around_them(world):
    """The model would quote from it what belongs to a note of another group."""
    async def _tell(text: str, part: str) -> None:
        session = await world.store.create_session(world.peer_id)
        message = await world.store.add_message(session.id, world.peer_id, "user", text)
        at = text.index(part)
        await world.writer.save(world.peer_id, [
            NewNote(content=part, source_start=at, source_end=at + len(part))
        ], source_message_id=message.id)

    await _tell("Rainy day. The shrimp soup was cold. Then home.", "The shrimp soup was cold.")
    await world.dream()
    await _tell("Sunny day. The shrimp soup was hot. Then out.", "The shrimp soup was hot.")
    await world.dream()
    old, new = world.model.written[0]["notes"]
    assert (old["new"], "passage" in old) == (False, False)
    assert new["new"] and "Sunny day" in new["passage"]


# ── Limits that were passed over ────────────────────────────────────

LIFT = "so i told her id drive her every monday, the radio was awful"
PROMISE = "The user promised to drive her every Monday."


def _writes_when_told(n: dict, payload: dict) -> list[dict]:
    """Pass over the lift, and write it once it is pointed out."""
    if not payload.get("refused"):
        return [statement("The user has a bike.", (n["i have a bike"], "i have a bike"))]
    return [statement(PROMISE, (n[LIFT], LIFT), limit="promise")]


async def test_a_limit_the_first_model_passed_over_gets_a_second_try(world):
    await world.say("i have a bike")
    await world.say(LIFT)
    world.model.finds = lambda note: "promise" if note["words"] == LIFT else None
    result = await world.dream(_writes_when_told, lambda i: {"limit": "promise"} if "drive" in i["statement"] else {})
    (seen,), = world.model.looked_at  # only the note that nothing was made of
    assert seen["words"] == LIFT and not {"new", "passage"} & seen.keys()
    first, second = world.model.written
    assert "refused" not in first
    assert second["refused"] == [{"content": LIFT, "why": (
        'no statement was written, but this may be a limit ("promise"): somebody is hurt'
    )}]
    assert set(await world.statements()) == {"The user has a bike.", PROMISE}
    assert (result.statements_rejected, result.notes_waiting) == (0, 0)


async def test_the_first_model_may_say_no_and_is_not_asked_twice(world):
    await world.say(LIFT)
    world.model.finds = lambda note: "promise"
    result = await world.dream(lambda n, p: {"statements": [], "nothing": [1]})
    assert len(world.model.written) == 2 and len(world.model.looked_at) == 1
    assert await world.statements() == [] and result.notes_waiting == 0


async def test_nothing_is_asked_when_every_note_was_used(world):
    await world.say(SHRIMP)
    await world.dream(_allergy)
    assert world.model.looked_at == []


@pytest.mark.parametrize("answer", [
    None, {}, {"notes": 3}, {"notes": [3, {"n": 99, "limit": "body"}, {"n": 1, "limit": "nonsense"}]},
    RuntimeError("gone"),
])
async def test_a_failed_second_look_holds_nothing_up(world, answer, caplog):
    await world.say(LIFT)

    class _Small:
        async def submit_batch(self, requests, name):
            return name

        async def poll_until_done(self, name):
            if isinstance(answer, Exception):
                raise answer

        async def get_results(self, job):
            return [answer]

    world.dreamer._small = _Small()
    result = await world.dream()
    assert (result.notes_waiting, result.failed_note_ids, result.stopped) == (0, [], None)
    assert len(world.model.written) == 1
    is_nonsense = not (isinstance(answer, dict) and isinstance(answer.get("notes"), list))
    assert ("missed limits failed" in caplog.text) is is_nonsense


# ── What a quote points at ──────────────────────────────────────────


async def _tell(world, text: str, *parts: str, **fields) -> list[Note]:
    session = await world.store.create_session(world.peer_id)
    message = await world.store.add_message(session.id, world.peer_id, "user", text)
    return await world.writer.save(world.peer_id, [
        NewNote(content=p, source_start=text.index(p), source_end=text.index(p) + len(p),
                **(fields if i == len(parts) - 1 else {}))
        for i, p in enumerate(parts)
    ], source_message_id=message.id)


GONDOLA, WALKED = "they all took the gondola", "I walked up alone."
AFRAID, STATED = "I can't get into one of those", "The user can't get into a gondola."
TOLD = f"Nice day. {GONDOLA}. {WALKED} Three hours. {AFRAID}."


async def test_the_note_that_names_the_thing_becomes_evidence(world):
    """It stands outside the passage, and the model forgets to cite it."""
    await _tell(world, TOLD, WALKED, GONDOLA, AFRAID)
    await world.dream(lambda n, _: [statement(STATED, (n[AFRAID], AFRAID), limit="fear")])
    assert await world.quotes(STATED) == {AFRAID, GONDOLA}
    words = [q["words"] for q in world.model.judged[0]["quotes"]]
    assert set(words) == {AFRAID, GONDOLA}


@pytest.mark.parametrize("case", ["another message", "nobody knows", "replaced", "names it itself"])
async def test_no_note_is_added_without_need_or_when_it_does_not_count(world, case):
    afraid = "I can't get into a gondola like that" if case == "names it itself" else AFRAID
    if case == "another message":
        await _tell(world, GONDOLA, GONDOLA)
        await _tell(world, AFRAID, AFRAID)
    else:
        text = TOLD.replace(AFRAID, afraid)
        fields = {"unclear": [UnclearWord(word="one of those", places=[17], meanings=[
            Meaning(text=t, message_id="m") for t in ("the gondola", "the bus")])]} \
            if case == "nobody knows" else {}
        named, _, _ = await _tell(world, text, GONDOLA, WALKED, afraid, **fields)
        if case == "replaced":
            other = await world.say("they took the bus", "2199-01-01")
            await world.store.supersede_note(named.id, other.id, GONDOLA)
    await world.dream(lambda n, _: [statement(STATED, (n[afraid], afraid), limit="fear")])
    cited = {q["words"] for item in world.model.judged for q in item["quotes"]}
    assert GONDOLA not in cited
