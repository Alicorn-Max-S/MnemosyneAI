"""Regression tests: corrections, feedback, and importance must reach the ranking."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mnemosyne.config import (
    COLBERT_LOAD_RETRY_SECONDS,
    QVALUE_BOOST_CLAMP,
    RETRIEVAL_POOL_LIMIT,
    RETRIEVAL_VECTOR_LIMIT,
)
from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement import create_feedback_processor
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.retrieval.retriever import Retriever
from mnemosyne.retrieval.scorer import (
    compute_final_score,
    compute_importance,
    scale_by_max,
    scale_colbert,
)
from tests.fakes import FakeColBERT, FakeEmbedder, FakeZvec

QUERY = "where do I live"


class _System:
    """The retrieval side of Mnemosyne wired to fakes."""

    def __init__(self, store, colbert: ColBERTReranker | None) -> None:
        """Wire retriever and feedback the way MemoryAPI does."""
        self.store = store
        self.embedder = FakeEmbedder()
        self.zvec = FakeZvec()
        self.colbert = colbert
        tracker = QValueTracker(store)
        self.feedback = create_feedback_processor(
            store, tracker,
            NoteWriter(store, self.embedder, self.zvec, colbert_reranker=colbert),
        )
        self.retriever = Retriever(
            store, self.zvec, self.embedder,
            colbert_reranker=colbert, qvalue_tracker=tracker,
            enable_antisycophancy=False,
        )

    async def add(self, peer_id: str, content: str, tokens: bool = True, **kwargs):
        """Store a note with its embedding and, by default, its ColBERT tokens."""
        note = await self.store.create_note(peer_id, content, **kwargs)
        self.zvec.insert(note.id, self.embedder.embed_document(content))
        if tokens:
            await store_note_tokens(self.store, self.colbert, [note])
        return note

    async def ranking(self, peer_id: str, query: str = QUERY, limit: int = 10) -> list[str]:
        """Return the retrieved note IDs, best first."""
        return [r.note.id for r in await self.retriever.retrieve(query, peer_id, limit)]


@pytest.fixture(params=["colbert", "no_colbert"])
def system(request, store) -> _System:
    """A system with and without the reranker."""
    return _System(store, FakeColBERT() if request.param == "colbert" else None)


@pytest.fixture
def colbert_system(store) -> _System:
    """A system with the reranker."""
    return _System(store, FakeColBERT())


class TestCorrections:
    async def test_correction_is_retrieved_first_and_old_note_is_gone(self, system):
        peer = await system.store.create_peer("Max")
        old = await system.add(peer.id, "I live in Berlin", importance=0.4)
        for i in range(25):
            await system.add(peer.id, f"I live for project number {i} at work", importance=0.4)

        new = await system.feedback.record_correction(peer.id, None, old.id, "I live in Munich")

        ranking = await system.ranking(peer.id, "do I live in Munich or Berlin")
        assert ranking[0] == new.id
        assert old.id not in ranking

    async def test_correction_stores_tokens_and_importance(self, colbert_system):
        peer = await colbert_system.store.create_peer("Max")
        old = await colbert_system.add(
            peer.id, "I live in Berlin", importance=0.7, emotional_weight=0.9
        )
        new = await colbert_system.feedback.record_correction(
            peer.id, None, old.id, "I live in Munich"
        )
        assert new.id in await colbert_system.store.get_colbert_tokens([new.id])
        assert new.importance >= 0.7
        assert new.emotional_weight == 0.9

    async def test_dedup_does_not_touch_the_corrected_note(self, colbert_system):
        """A correction must not be merged into the note it replaced."""
        store = colbert_system.store
        peer = await store.create_peer("Max")
        old = await colbert_system.add(
            peer.id, "I live in the very lovely old city of Berlin", importance=0.9
        )
        new = await colbert_system.feedback.record_correction(
            peer.id, None, old.id, "I live in the very lovely old city of Munich"
        )
        await DedupProcessor(store).run(peer.id)
        new = await store.get_note(new.id)
        assert new.canonical_note_id is None
        assert new.is_buffered is False

    async def test_missing_tokens_are_filled_in_at_retrieval(self, colbert_system):
        """Notes written before this fix have no tokens and must still compete."""
        peer = await colbert_system.store.create_peer("Max")
        target = await colbert_system.add(peer.id, "I live in Munich", tokens=False)
        for i in range(15):
            await colbert_system.add(peer.id, f"I do project number {i} at work")

        results = await colbert_system.retriever.retrieve("live in Munich", peer.id)
        assert results[0].note.id == target.id
        assert results[0].colbert_score > 0
        assert await colbert_system.store.get_note_ids_with_colbert_tokens([target.id])


class TestFeedbackChangesRanking:
    async def _notes(self, system: _System) -> tuple[str, list[str]]:
        """Create twelve similarly relevant notes and return the initial ranking."""
        peer = await system.store.create_peer("Max")
        for i in range(12):
            await system.add(peer.id, f"I live near place{i}", importance=0.4)
        return peer.id, await system.ranking(peer.id, limit=12)

    async def test_thumbs_down_demotes(self, system):
        peer_id, before = await self._notes(system)
        for _ in range(20):
            await system.feedback.record_thumbs_down(peer_id, None, [before[0]])
        assert (await system.ranking(peer_id, limit=12)).index(before[0]) > 0

    async def test_thumbs_up_promotes(self, system):
        peer_id, before = await self._notes(system)
        for _ in range(20):
            await system.feedback.record_thumbs_up(peer_id, None, [before[-1]])
        assert (await system.ranking(peer_id, limit=12)).index(before[-1]) < 6

    async def test_feedback_does_not_override_relevance(self, colbert_system):
        """A disliked but clearly right answer still beats unrelated notes."""
        peer = await colbert_system.store.create_peer("Max")
        right = await colbert_system.add(peer.id, "I live in Munich", importance=0.4)
        for i in range(12):
            await colbert_system.add(peer.id, f"project{i} uses tool{i}", importance=0.4)
        await colbert_system.feedback.record_thumbs_down(peer.id, None, [right.id])
        assert (await colbert_system.ranking(peer.id, "I live in Munich"))[0] == right.id

    async def test_colbert_does_not_cap_results_at_ten(self, colbert_system):
        peer_id, _ = await self._notes(colbert_system)
        assert len(await colbert_system.ranking(peer_id, limit=12)) == 12


class TestImportance:
    async def test_dedup_finalizes_every_note(self, store):
        peer = await store.create_peer("Max")
        contents = ["cats sleep all day", "quantum computing research", "pasta recipe"]
        for content in contents + ["cats sleep all day"]:
            await store.create_note(peer.id, content)

        result = await DedupProcessor(store).run(peer.id)

        assert (result.notes_processed, result.clusters_found, result.notes_merged) == (4, 1, 1)
        for note in await store.list_notes(peer.id):
            assert note.is_buffered is False
            assert note.importance > 0

    async def test_dedup_finalizes_a_lone_note(self, store):
        peer = await store.create_peer("Max")
        note = await store.create_note(peer.id, "cats sleep all day")
        await DedupProcessor(store).run(peer.id)
        note = await store.get_note(note.id)
        assert note.is_buffered is False
        assert note.importance == pytest.approx(compute_importance(0.5))

    async def test_dedup_merges_repeats_across_runs(self, store):
        """A fact repeated in later sessions joins the note already kept for it."""
        peer = await store.create_peer("Max")
        dedup = DedupProcessor(store)
        ids, importances = [], []
        for _ in range(3):
            session = await store.create_session(peer.id)
            note = await store.create_note(peer.id, "cats sleep all day", session_id=session.id)
            ids.append(note.id)
            await dedup.run(peer.id)
            importances.append((await store.get_note(ids[0])).importance)

        assert importances == sorted(set(importances))  # grows with every session
        assert (await store.get_note(ids[0])).evidence_count == 3
        assert {(await store.get_note(i)).canonical_note_id for i in ids[1:]} == {ids[0]}

    async def test_merging_a_canonical_note_moves_its_duplicates(self, store):
        peer = await store.create_peer("Max")
        a, b, c = [(await store.create_note(peer.id, t)).id for t in "abc"]
        await store.merge_notes(b, [c])
        await store.merge_notes(a, [b])
        assert (await store.get_note(c)).canonical_note_id == a
        assert (await store.get_note(a)).evidence_count == 3

    async def test_unscored_notes_still_rank_past_100_memories(self, store):
        """Importance 0 used to zero the composite once decay switched on."""
        system = _System(store, colbert=None)
        peer = await store.create_peer("Max")
        for i in range(120):
            await system.add(peer.id, f"project{i} uses tool{i}", importance=0.3)
        target = await system.add(peer.id, "I live in Munich", importance=0.0)

        results = await system.retriever.retrieve("I live in Munich", peer.id)
        assert results[0].note.id == target.id
        assert results[0].composite_score > 0


    async def test_being_shown_changes_no_place(self, store):
        """An earlier search lifted what it had found over better matches from long ago."""
        system = _System(store, colbert=None)
        peer = await store.create_peer("Max")
        for i in range(120):
            await system.add(peer.id, f"project{i} uses tool{i}", importance=0.3)
        home = await system.add(peer.id, "I live in Munich", importance=0.3)
        other = await system.add(peer.id, "I have a sister in Munich", importance=0.3)
        async with store.transaction():
            await store.connection.execute(
                "UPDATE notes SET created_at = '2025-01-01T10:00:00.000Z'")

        before = await system.retriever.retrieve("live in Munich", peer.id)
        for _ in range(9):
            await store.record_access([other.id])
        after = await system.retriever.retrieve("live in Munich", peer.id)
        assert before[0].note.id == after[0].note.id == home.id
        # A day passes between the two searches at most, which is nothing in two years.
        assert [r.score for r in after] == pytest.approx([r.score for r in before], abs=1e-6)


class TestScoring:
    def test_scale_by_max(self):
        assert scale_by_max({"a": 0.04, "b": 0.01}) == {"a": 1.0, "b": 0.25}
        assert scale_by_max({"a": 0.0}) == {"a": 0.0}
        assert scale_by_max({}) == {}

    def test_scale_colbert_spans_the_range(self):
        assert scale_colbert({"a": 30.0, "b": 25.0, "c": 20.0}) == {"a": 1.0, "b": 0.5, "c": 0.0}

    def test_scale_colbert_keeps_near_ties_close(self):
        """The gap must stay below what feedback can overcome."""
        scaled = scale_colbert({"a": 30.0, "b": 29.96})
        assert scaled["a"] - scaled["b"] < QVALUE_BOOST_CLAMP / 2

    def test_scale_colbert_stretches_real_differences(self):
        """Unrelated notes score only a few percent apart, which must still count."""
        scaled = scale_colbert({"a": 30.0, "b": 29.7, "c": 29.4})
        assert scaled["a"] - scaled["c"] == pytest.approx(1.0)
        assert scaled["a"] - scaled["b"] == pytest.approx(0.5)

    def test_final_score_without_colbert_is_the_composite(self):
        assert compute_final_score(0.6, None, 0.1) == pytest.approx(0.7)

    def test_importance_is_positive_and_grows_with_sessions(self):
        assert 0 < compute_importance(0.0, 0) < compute_importance(0.0, 5)


class TestFallbacks:
    async def test_unavailable_colbert_falls_back_to_composite(self, store):
        reranker = MagicMock()
        reranker.encode_documents.side_effect = RuntimeError("no model")
        reranker.rerank = AsyncMock(side_effect=RuntimeError("no model"))
        system = _System(store, reranker)
        peer = await store.create_peer("Max")
        note = await system.add(peer.id, "I live in Munich")
        results = await system.retriever.retrieve(QUERY, peer.id)
        assert [r.note.id for r in results] == [note.id]
        assert results[0].colbert_score is None

    def test_failed_model_load_is_not_repeated_on_every_call(self, monkeypatch):
        import pylate.models

        loader = MagicMock(side_effect=OSError("offline"))
        monkeypatch.setattr(pylate.models, "ColBERT", loader)
        reranker = ColBERTReranker()
        assert not reranker._ensure_loaded()
        assert not reranker._ensure_loaded()
        assert loader.call_count == 1
        reranker._retry_load_at -= COLBERT_LOAD_RETRY_SECONDS
        assert not reranker._ensure_loaded()
        assert loader.call_count == 2


class TestCandidates:
    async def test_all_are_compared_with_the_question(self, colbert_system):
        """A note that metadata puts last must still win if it is the answer."""
        peer = await colbert_system.store.create_peer("me")
        target = await colbert_system.add(
            peer.id, "I live in Munich", importance=0.4, provenance="inferred",
            note_type="inference",
        )
        await colbert_system.store.update_note(target.id, times_surfaced=200)
        for i in range(45):
            # More keyword hits and closer vectors for one half each of the pool.
            await colbert_system.add(peer.id, f"live project{i}", importance=0.4)
            await colbert_system.add(peer.id, f"munich tool{i}", importance=0.4)

        results = await colbert_system.retriever.retrieve("I live in Munich", peer.id, 50)
        assert target.id in [r.note.id for r in results[:3]]
        assert len(results) == RETRIEVAL_POOL_LIMIT

    async def test_corrected_notes_do_not_use_up_vector_candidates(self, store):
        system = _System(store, colbert=None)
        peer = await store.create_peer("me")
        for i in range(RETRIEVAL_VECTOR_LIMIT + 5):
            wrong = await system.add(peer.id, f"where do I live place{i}")
            await store.invalidate_note(wrong.id)
        # Shares no keyword, so only the vector search can find it.
        live = await system.add(peer.id, "where do I")
        assert await system.ranking(peer.id, "where do I live") == [live.id]

    async def test_a_question_of_stopwords_uses_vectors(self, system):
        peer = await system.store.create_peer("me")
        note = await system.add(peer.id, "who am I")
        assert await system.ranking(peer.id, "Who am I?") == [note.id]
        assert await system.ranking(peer.id, "?!") == []

    async def test_stored_vectors_are_not_embedded_again(self, store):
        system = _System(store, FakeColBERT())
        system.retriever = Retriever(
            store, system.zvec, system.embedder, colbert_reranker=system.colbert
        )
        peer = await store.create_peer("me")
        for i in range(12):
            await system.add(peer.id, f"I live near place{i}")
        missing = await store.create_note(peer.id, "I live on a boat")  # not in Zvec
        system.embedder.embed_documents = MagicMock(
            side_effect=system.embedder.embed_documents
        )
        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=1.0):
            await system.ranking(peer.id)
        assert [c.args[0] for c in system.embedder.embed_documents.call_args_list] == [
            [missing.content]
        ]


class TestCorrectionIsAtomic:
    async def test_a_failure_leaves_the_old_note_alone(self, system, monkeypatch):
        peer = await system.store.create_peer("me")
        old = await system.add(peer.id, "I live in Berlin")
        monkeypatch.setattr(
            system.store, "create_feedback_event", AsyncMock(side_effect=RuntimeError)
        )
        with pytest.raises(RuntimeError):
            await system.feedback.record_correction(peer.id, None, old.id, "I live in Munich")
        notes = await system.store.list_notes(peer.id)
        assert [(n.id, n.is_invalidated, n.q_value) for n in notes] == [(old.id, False, 0.0)]

    async def test_an_inference_from_the_old_note_is_gone_too(self, system):
        peer = await system.store.create_peer("me")
        old = await system.add(peer.id, "I live in Berlin")
        inference = await system.add(
            peer.id, "The user lives in Germany", note_type="inference", is_buffered=False
        )
        await system.store.create_link(inference.id, old.id, "derived_from")
        await system.feedback.record_correction(peer.id, None, old.id, "I live in Porto")
        assert inference.id not in await system.ranking(peer.id, "the user lives in")
