"""Tests for the batch dedup module."""

import pytest

from mnemosyne.dreamer.dedup import DedupProcessor, DedupResult
from mnemosyne.models import NewNote
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.utils.text import wording
from mnemosyne.utils.unionfind import UnionFind as _UnionFind


# ── UnionFind ──────────────────────────────────────────────────────


class TestUnionFind:
    def test_initial_singletons(self):
        uf = _UnionFind(["a", "b", "c"])
        assert uf.find("a") == "a"
        assert uf.find("b") == "b"
        assert uf.find("c") == "c"

    def test_union_and_find(self):
        uf = _UnionFind(["a", "b", "c"])
        uf.union("a", "b")
        assert uf.find("a") == uf.find("b")
        assert uf.find("c") != uf.find("a")

    def test_transitive_union(self):
        uf = _UnionFind(["a", "b", "c"])
        uf.union("a", "b")
        uf.union("b", "c")
        assert uf.find("a") == uf.find("c")

    def test_idempotent_union(self):
        uf = _UnionFind(["a", "b"])
        uf.union("a", "b")
        root_before = uf.find("a")
        uf.union("a", "b")
        assert uf.find("a") == root_before


# ── Wording ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("first", "second"), [
    ("My sister is a vet", "my  sister is a VET."),
    ("I said “no”, twice!", 'I said "no" twice'),
    ("It’s Anna's", "It's Anna’s"),
    ("Rent (now $900).", "Rent now $900"),
])
def test_same_wording(first, second):
    assert wording(first) == wording(second) != ""


@pytest.mark.parametrize(("first", "second"), [
    ("I use C#", "I use C++"),
    ("I use C", "I use C++"),
    ("It is -5 outside", "It is 5 outside"),
    ("It weighs 5.5 kilos", "It weighs 55 kilos"),
    ("It grew by 5%", "It grew by 5"),
    ("The shelf is 5' long", 'The shelf is 5" long'),
    ("I'm allergic to shellfish?", "I'm allergic to shellfish."),
    ("👍", "👎"),
])
def test_different_wording(first, second):
    assert wording(first) != wording(second)


# ── DedupProcessor ─────────────────────────────────────────────────


class TestDedupProcessor:
    async def test_merges_word_for_word_repeats(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "The cat sat on the mat")
        await store.create_note(peer.id, "the cat sat on the mat.")
        await store.create_note(peer.id, "Quantum computing breakthroughs in 2026")

        result = await DedupProcessor(store).run(peer.id)

        assert result == DedupResult(notes_processed=3, clusters_found=1, notes_merged=1)

    @pytest.mark.parametrize(("first", "second"), [
        ("My rent is $900 a month", "My rent is $1400 a month"),
        ("My sister is a vet", "My brother is a vet"),
        ("I'm allergic to peanuts", "I'm allergic to shellfish"),
        ("I love hiking in the mountains", "Mountain hikes are my favourite thing"),
        ("I don't eat meat", "I'm a vegetarian"),
        ("I live in Berlin", "I moved to Munich"),
        ("...", "!!!"),
    ])
    async def test_similar_notes_stay_separate(self, store, first, second):
        peer = await store.create_peer("Alice")
        for content in (first, second):
            await store.create_note(peer.id, content)
        assert (await DedupProcessor(store).run(peer.id)).notes_merged == 0
        assert len(await store.get_canonical_notes(peer.id)) == 2

    async def test_the_same_words_about_different_things_stay_separate(self, store):
        peer = await store.create_peer("me")
        roof, again, phone = await store.create_notes(peer.id, [
            NewNote(content="I'm saving for a new one", clear_text=f"I'm saving for a new {thing}")
            for thing in ("roof", "roof", "phone")
        ])
        assert (await DedupProcessor(store).run(peer.id)).notes_merged == 1
        assert (await store.get_note(again.id)).canonical_note_id == roof.id
        assert (await store.get_note(phone.id)).canonical_note_id is None

    async def test_the_earliest_note_is_canonical_and_sums_evidence(self, store):
        peer = await store.create_peer("Alice")
        ids = [
            (await store.create_note(peer.id, "Dogs are loyal", importance=i / 10)).id
            for i in range(3)
        ]
        await DedupProcessor(store).run(peer.id)
        notes = [await store.get_note(i) for i in ids]
        assert [n.canonical_note_id for n in notes] == [None, ids[0], ids[0]]
        assert notes[0].evidence_count == 3

    async def test_a_correction_is_canonical_over_an_earlier_note(self, store):
        peer = await store.create_peer("Alice")
        wrong = await store.create_note(peer.id, "I live in Berlin")
        early = await store.create_note(peer.id, "I live in Munich")
        await DedupProcessor(store).run(peer.id)
        fixed = await store.create_note(peer.id, "I live in Munich", correction_of=wrong.id)
        await DedupProcessor(store).run(peer.id)
        assert (await store.get_note(early.id)).canonical_note_id == fixed.id
        assert (await store.get_note(fixed.id)).canonical_note_id is None

    async def test_said_again_after_a_correction_is_a_new_note(self, store):
        peer = await store.create_peer("Alice")
        old = await store.create_note(peer.id, "I live in Berlin")
        await store.invalidate_note(old.id)
        again = await store.create_note(peer.id, "I live in Berlin")
        await DedupProcessor(store).run(peer.id)
        assert [n.id for n in await store.get_canonical_notes(peer.id)] == [again.id]

    async def test_importance_counts_the_days_of_one_long_session(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        for day in (1, 1, 2):
            note = await store.create_note(peer.id, "I run", session_id=session.id)
            await store.update_note(note.id, created_at=f"2026-01-0{day}T08:00:00.000Z")
        await DedupProcessor(store).run(peer.id)
        for note in await store.list_notes(peer.id):
            assert note.importance == pytest.approx(compute_importance(0.5, 2))

    async def test_handles_no_buffered_notes(self, store):
        peer = await store.create_peer("Empty")
        proc = DedupProcessor(store)
        result = await proc.run(peer.id)

        assert result.notes_processed == 0
        assert result.clusters_found == 0
        assert result.notes_merged == 0

    async def test_handles_single_note(self, store):
        peer = await store.create_peer("Single")
        await store.create_note(peer.id, "Just one note here")

        proc = DedupProcessor(store)
        result = await proc.run(peer.id)

        assert result.notes_processed == 1
        assert result.clusters_found == 0
        assert result.notes_merged == 0

    async def test_dissimilar_notes_stay_separate(self, store):
        peer = await store.create_peer("Dissimilar")
        await store.create_note(peer.id, "Python is a programming language for software development", importance=0.5)
        await store.create_note(peer.id, "The Eiffel Tower is located in Paris France", importance=0.5)
        await store.create_note(peer.id, "Chocolate cake recipe with vanilla frosting", importance=0.5)

        proc = DedupProcessor(store)
        result = await proc.run(peer.id)

        assert result.notes_processed == 3
        assert result.clusters_found == 0
        assert result.notes_merged == 0

    @pytest.mark.parametrize("fields", [
        {"context_quote": "Lisbon in March, or Kyoto in April?"},
        {"event_quote": "Monday", "event_start": "2026-12-28"},
        {"clear_text": "I'd like Kyoto"},
    ])
    async def test_the_same_words_with_another_meaning_are_no_repeat(self, store, fields):
        peer = await store.create_peer("me")
        same = {"context_quote": "Tea or coffee?"} if "context_quote" in fields else {}
        await store.create_notes(peer.id, [
            NewNote(content="the second one", **same),
            NewNote(content="the second one", **fields),
            NewNote(content="The second one.", **fields),
        ])
        assert (await DedupProcessor(store).run(peer.id)).notes_merged == 1
