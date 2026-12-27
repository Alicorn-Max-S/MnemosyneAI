"""The Peer Card, and statements next to the words behind them in search results."""

from datetime import timedelta

import pytest

from mnemosyne.config import (
    BUDGET_ON_CARD_DAYS,
    LIMITS_WITH_QUOTES,
    PROFILE_MAX_FACTS,
    PROFILE_SECTIONS,
)
from mnemosyne.models import NewNote, Note, RetrievalResult
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement.antisycophancy import apply_epsilon_exploration
from mnemosyne.retrieval.evidence import add_evidence, fold, shown_notes
from mnemosyne.retrieval.peer_card import build_peer_card, render_peer_card
from mnemosyne.retrieval.render import render_note, unscored
from mnemosyne.retrieval.retriever import Retriever
from mnemosyne.utils.dates import today
from tests.fakes import FakeColBERT, FakeEmbedder, FakeZvec


class _World:
    def __init__(self, store, peer_id: str) -> None:
        self.store, self.peer_id = store, peer_id
        self.embedder, self.zvec, self.colbert = FakeEmbedder(), FakeZvec(), FakeColBERT()
        self.writer = NoteWriter(store, self.embedder, self.zvec, colbert_reranker=self.colbert)

    async def say(self, content: str, day: str = "2026-03-02", **fields: object) -> Note:
        note, = await self.writer.save(
            self.peer_id, [NewNote(content=content, is_buffered=False, **fields)],
            created_at=f"{day}T12:00:00Z",
        )
        return note

    async def conclude(self, content: str, *behind: Note, kind: str = "fact",
                       section: str | None = None, disputed_by: str | None = None,
                       **fields: object) -> Note:
        """Store a statement as the Dreamer does."""
        note, = await self.writer.save(self.peer_id, [NewNote(
            content=content, note_type="inference", statement_kind=kind, card_section=section,
            provenance="inferred", trust="agent", is_buffered=False, **fields,
        )], created_at=max(n.created_at for n in behind))
        for n in behind:
            await self.store.create_link(note.id, n.id, "derived_from", metadata={
                "quote": n.content, "disputed_by": disputed_by,
            })
        return note

    async def search(self, query: str, limit: int = 10) -> list[RetrievalResult]:
        retriever = Retriever(self.store, self.zvec, self.embedder, self.colbert,
                              enable_antisycophancy=False)
        return await retriever.retrieve(query, self.peer_id, limit)


@pytest.fixture
async def world(store) -> _World:
    return _World(store, (await store.create_peer("me")).id)


# ── The card ────────────────────────────────────────────────────────


async def test_limits_are_never_cut_and_come_first(world):
    said = await world.say("I said a lot")
    for i in range(PROFILE_MAX_FACTS + 5):
        await world.conclude(f"The user can't eat thing{i}.", said, section="limits")
        await world.conclude(f"The user's son can't eat thing{i}.", said, section="limits_of_others")
        await world.conclude(f"The user likes thing{i}.", said, section="preferences",
                             importance=i / 100)
    await world.conclude("The user is called Kim.", said, section="identity", importance=0.9)
    await world.conclude("The user napped once.", said)
    sections = (await build_peer_card(world.store, world.peer_id)).sections
    assert list(sections) == [s for s in PROFILE_SECTIONS if s in sections]
    assert [len(sections[s]) for s in sections] == [35, 35, PROFILE_MAX_FACTS - 1, 1]
    assert sections["preferences"][0].note.content == f"The user likes thing{PROFILE_MAX_FACTS + 4}."


async def test_the_card_as_text(world):
    nuts = await world.say("nuts and me, never again")
    dog = await world.say("the dog can't have grapes")
    await world.conclude("The user can't eat nuts.", nuts, section="limits")
    await world.conclude("The user's dog can't have grapes.", dog, section="limits_of_others")
    against = await world.say("I'm not allergic to anything", "2026-06-10")
    await world.store.create_link(against.id, nuts.id, "contradicts", metadata={"old_quote": "x"})
    assert render_peer_card(await build_peer_card(world.store, world.peer_id)) == (
        'Limits:\n- The user can\'t eat nuts. (from 2026-03-02: "nuts and me, never again") '
        'But on 2026-06-10 the user said: "I\'m not allergic to anything"\n\n'
        "Limits of people and pets around the user:\n"
        '- The user\'s dog can\'t have grapes. (from 2026-03-02: "the dog can\'t have grapes")'
    )
    # Once it is settled, the mark goes.
    await world.store.invalidate_note(against.id)
    assert "But on" not in render_peer_card(await build_peer_card(world.store, world.peer_id))
    assert render_peer_card(await build_peer_card(world.store, "nobody")) == ""


async def test_a_corrected_fact_leaves_the_card_at_once(world):
    nuts, crab = await world.say("nuts are out"), await world.say("crab is out")
    await world.conclude("The user can't eat nuts or crab.", nuts, crab, section="limits")
    await world.store.invalidate_note(crab.id)
    assert (await build_peer_card(world.store, world.peer_id)).sections == {}


async def test_limits_are_ordered_by_kind(world):
    said = await world.say("I said a lot", day=str(today()))  # an old budget would leave
    for kind in ("money", "promise", "house", "diet", "fear", "body"):
        await world.conclude(f"The user has a {kind}.", said, section="limits", tags=[kind])
    await world.conclude("The user has one from before.", said, section="limits")
    await world.conclude("The user usually gets a rash.", said, section="limits", kind="pattern", tags=["body"])
    lines = (await build_peer_card(world.store, world.peer_id)).sections["limits"]
    assert [r.note.tags for r in lines] == [
        ["body"], ["body"], ["fear"], ["diet"], ["house"], ["promise"], ["money"], [],
    ]


async def test_many_limits_stand_without_quotes_except_where_the_user_also_denied(world):
    nuts, said = await world.say("nuts and me, never again"), await world.say("crab is out")
    await world.conclude("The user can't eat nuts.", nuts, section="limits")
    for i in range(LIMITS_WITH_QUOTES - 1):
        await world.conclude(f"The user can't eat thing{i}.", said, section="limits")
    await world.conclude("The user likes crabs.", said, section="preferences")
    card = render_peer_card(await build_peer_card(world.store, world.peer_id))
    assert card.count("crab is out") == LIMITS_WITH_QUOTES
    await world.conclude("The user can't eat one more.", said, section="limits")
    against = await world.say("I'm not allergic to anything", "2026-06-10")
    await world.store.create_link(against.id, nuts.id, "contradicts", metadata={"old_quote": "x"})
    card = await build_peer_card(world.store, world.peer_id)
    assert render_peer_card(card).count("crab is out") == 1  # the preference keeps its own
    assert 'never again") But on 2026-06-10' in render_peer_card(card)
    assert len(card.sections["limits"]) == LIMITS_WITH_QUOTES + 1
    whole = await build_peer_card(world.store, world.peer_id, all_quotes=True)
    assert render_peer_card(whole).count("crab is out") == LIMITS_WITH_QUOTES + 1


@pytest.mark.parametrize(("words", "dates", "tag", "stands"), [
    ("id feed the cat till may", {"event_start": "2020-05"}, "promise", False),
    ("id feed the cat from the 1st to the 9th", {"event_start": "2020-05-01", "event_end": "2020-05-09"}, "promise", False),
    ("id feed the cat next year", {"event_start": "2199"}, "promise", True),
    ("id feed the cat every day from may", {"event_start": "2020-05"}, "promise", True),
    ("id feed the cat", {}, "promise", True),
    ("i broke my hip in may", {"event_start": "2020-05"}, "body", True),
])
async def test_only_a_promise_leaves_when_its_date_has_passed(world, words, dates, tag, stands):
    said = await world.say(words, **dates)
    await world.conclude("The user has something to keep.", said, section="limits", tags=[tag])
    assert bool((await build_peer_card(world.store, world.peer_id)).sections) is stands


@pytest.mark.parametrize(("tags", "days", "stands"), [
    (["money"], BUDGET_ON_CARD_DAYS - 1, True), (["money"], BUDGET_ON_CARD_DAYS + 1, False),
    (["body"], 3000, True), (["money", "promise"], 3000, True), ([], 3000, True),
])
async def test_only_a_budget_leaves_with_age(world, tags, days, stands):
    said = await world.say("40 at most", day=str(today() - timedelta(days=days)))
    found = await world.conclude("The user has 40.", said, section="limits", tags=tags)
    assert bool((await build_peer_card(world.store, world.peer_id)).sections) is stands
    assert found.id in {r.note.id for r in await world.search("user 40")}


@pytest.mark.parametrize(("content", "section", "stands"), [
    ("The user lives at 120 Maple Avenue, Springfield.", "identity", False),
    ("The user's house is 7B Old Mill Rd.", "identity", False),
    ("The user lives in Springfield.", "identity", True),
    ("The user walks 10 minutes each way to school.", "professional", True),
    ("The user must not go near 120 Maple Avenue.", "limits", True),
])
async def test_a_street_address_is_left_to_the_search(world, content, section, stands):
    found = await world.conclude(content, await world.say("my place"), section=section)
    assert bool((await build_peer_card(world.store, world.peer_id)).sections) is stands
    assert found.id in {r.note.id for r in await world.search(content)}


# ── Search results ──────────────────────────────────────────────────


async def test_a_statement_and_its_quote_share_one_result(world):
    said = await world.say("shrimp made my throat close up")
    found = await world.conclude("The user is allergic to shrimp.", said)
    other = await world.say("shrimp boats are pretty")
    results = await world.search("shrimp", limit=2)
    assert {r.note.id for r in results} == {found.id, other.id}  # the place went to the next
    line = next(r for r in results if r.note.id == found.id)
    assert [e.note.id for e in line.evidence] == [said.id] and line.evidence[0].was_found
    assert render_note(line) == (
        "The user is allergic to shrimp. "
        '(from 2026-03-02: "shrimp made my throat close up")'
    )
    assert (await world.store.get_note(said.id)).times_surfaced == 1
    assert said.id in {n.id for n in shown_notes(results)}


def _scored(note: Note, score: float) -> RetrievalResult:
    return unscored(note).model_copy(update={"score": score})


async def test_the_pair_takes_the_better_place_and_nothing_else_moves(world):
    a, b, said, copy = [await world.say(t) for t in ("a a", "b b", "no nuts please", "No nuts, please!")]
    await world.store.merge_notes(said.id, [copy.id])
    copy = await world.store.get_note(copy.id)
    found = await world.conclude("The user eats no nuts.", said)
    second = await world.conclude("The user is picky.", said)
    folded = await fold(world.store, [
        _scored(a, 9), _scored(copy, 8), _scored(b, 7), _scored(found, 6), _scored(second, 5),
        _scored(said, 4),
    ])
    assert [(r.note.id, r.score) for r in folded] == [
        (a.id, 9), (found.id, 8), (b.id, 7), (second.id, 5)
    ]
    assert await fold(world.store, folded) == folded
    # Without the statement, its quote stays a result of its own.
    assert [r.note.id for r in await fold(world.store, [_scored(said, 1)])] == [said.id]


async def test_what_the_search_found_is_shown_first(world):
    notes = [await world.say(f"no nuts {i}", f"2026-03-0{i}") for i in range(1, 6)]
    found = await world.conclude("The user eats no nuts.", *notes)
    result, = await add_evidence(world.store, await fold(
        world.store, [_scored(found, 2), _scored(notes[0], 1)]
    ))
    assert [e.said_on for e in result.evidence] == [
        "2026-03-01", "2026-03-05", "2026-03-04", "2026-03-03", "2026-03-02"
    ]
    assert render_note(result).count("from 2026") == 3


async def test_facts_are_scored_like_their_evidence_and_patterns_are_not(world):
    said = await world.say("nuts are out", provenance="user_confirmed")
    typed = await world.say("really, no nuts", provenance="organic")
    await world.conclude("The user eats no nuts.", said, typed)
    await world.conclude("The user tends to avoid nuts.", said, typed, kind="pattern")
    by_text = {r.note.content: r for r in await world.search("nuts")}
    fact, pattern = by_text["The user eats no nuts."], by_text["The user tends to avoid nuts."]
    assert (fact.provenance_weight, fact.inference_discount) == (1.0, 1.0)
    assert (pattern.provenance_weight, pattern.inference_discount) == (0.3, 0.7)


async def test_marks_on_the_evidence_reach_the_line(world):
    said = await world.say("I live in Berlin with Ana", clear_text="I live in Berlin with my sister Ana")
    moved = await world.say("I moved to Munich", "2026-05-01")
    await world.store.supersede_note(said.id, moved.id, "I live in Berlin")
    found = await world.conclude("The user has a sister called Ana.", said, disputed_by="no she isn't")
    line, = await add_evidence(world.store, [unscored(found)])
    assert render_note(line) == (
        'The user has a sister called Ana. (from 2026-03-02: "I live in Berlin with Ana", '
        'meaning: I live in Berlin with my sister Ana, of which "I live in Berlin" was replaced '
        'on 2026-05-01, which the assistant disputed: "no she isn\'t")'
    )


async def test_exploration_never_trades_a_statement_for_its_own_words(world):
    said = await world.say("nuts are out")
    found = await world.conclude("The user eats no nuts.", said)
    results = await fold(world.store, [_scored(found, 2), _scored(said, 1)])
    explored = await apply_epsilon_exploration(results, world.peer_id, world.store, epsilon=1.0)
    assert [r.note.id for r in explored] == [found.id]
