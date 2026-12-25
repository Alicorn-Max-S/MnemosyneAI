"""End-to-end tests for the Phase 6 refinement layer.

Real SQLite store, an in-memory stand-in for Zvec, and a deterministic embedder
whose geometry is chosen per test: mutually orthogonal vectors when clustering
must not interfere, deliberately clustered ones when it must.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from mnemosyne.config import (
    ANTISYC_TOPIC_CLUSTER_CAP,
    FEEDBACK_REPLACEMENT_PROVENANCE,
)
from mnemosyne.models import RetrievalResult
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement import create_reflective_retriever, create_router
from mnemosyne.refinement.antisycophancy import EXPLORATION_SOURCE
from mnemosyne.refinement.feedback import FeedbackProcessor
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.retrieval.retriever import Retriever

DIM = 384

# Jitter weight placing same-topic vectors at cosine 1/(1+w^2) ~= 0.83 — above
# the 0.75 clustering threshold but below the 0.90 MMR dedup threshold, so a
# topic cluster survives dedup and reaches the diversity cap.
_TOPIC_JITTER = 0.45


# ── Test doubles ─────────────────────────────────────────────────


class _FakeZvec:
    """In-memory ZvecStore stand-in doing exact cosine over what was inserted."""

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}

    def insert(self, note_id: str, embedding: list[float]) -> None:
        """Store a note's embedding."""
        self._vectors[note_id] = np.asarray(embedding, dtype=np.float64)

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        """Return the top_k nearest inserted vectors, best first."""
        query = np.asarray(query_embedding, dtype=np.float64)
        scored = sorted(
            ((float(np.dot(query, vec)), nid) for nid, vec in self._vectors.items()),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [{"id": nid, "score": score} for score, nid in scored[:top_k]]

    def delete(self, note_id: str) -> None:
        """Remove a note's embedding."""
        self._vectors.pop(note_id, None)


def _axis_allocator():
    """Hand out a distinct axis index per key, stable within one embedder."""
    axes: dict[str, int] = {}

    def axis(key: str) -> int:
        if key not in axes:
            axes[key] = len(axes)
        return axes[key]

    return axis


def _distinct_embedder() -> MagicMock:
    """Embedder giving every distinct text its own axis — nothing ever clusters."""
    axis = _axis_allocator()

    def vector(text: str) -> list[float]:
        v = np.zeros(DIM)
        v[axis(text) % DIM] = 1.0
        return v.tolist()

    emb = MagicMock()
    emb.embed_document.side_effect = vector
    emb.embed_query.side_effect = vector
    emb.embed_documents.side_effect = lambda texts: [vector(t) for t in texts]
    return emb


def _topic_embedder() -> MagicMock:
    """Embedder where the first word is the topic — same first word, one cluster."""
    axis = _axis_allocator()

    def vector(text: str) -> list[float]:
        words = text.split()
        topic = words[0].lower() if words else ""
        v = np.zeros(DIM)
        v[axis(f"topic:{topic}")] = 1.0
        v[DIM - 1 - axis(f"text:{text}")] += _TOPIC_JITTER
        return (v / np.linalg.norm(v)).tolist()

    emb = MagicMock()
    emb.embed_document.side_effect = vector
    emb.embed_query.side_effect = vector
    emb.embed_documents.side_effect = lambda texts: [vector(t) for t in texts]
    return emb


# ── Fixtures / helpers ───────────────────────────────────────────


@pytest.fixture
def zvec():
    """In-memory vector store shared by a test's writes and reads."""
    return _FakeZvec()


@pytest.fixture
def no_exploration():
    """Force every epsilon roll to fail, so retrieval is deterministic."""
    with patch(
        "mnemosyne.refinement.antisycophancy.random.random", return_value=0.99
    ) as roll:
        yield roll


@pytest.fixture
def always_explore():
    """Force every epsilon roll to succeed."""
    with patch(
        "mnemosyne.refinement.antisycophancy.random.random", return_value=0.0
    ) as roll:
        yield roll


async def _add_note(store, zvec, embedder, peer_id, content, **kwargs):
    """Create a note in SQLite and index its embedding, as the write path does."""
    note = await store.create_note(peer_id=peer_id, content=content, **kwargs)
    zvec.insert(note.id, embedder.embed_document(content))
    return note


def _rank_of(results: list[RetrievalResult], note_id: str) -> int:
    """Return the 0-indexed position of a note, or -1 when absent."""
    for index, result in enumerate(results):
        if result.note.id == note_id:
            return index
    return -1


# ── TestFeedbackDrivesRanking ────────────────────────────────────


class TestFeedbackDrivesRanking:
    """Feedback → Q-value → the next retrieval ranks differently."""

    @pytest.fixture
    async def corpus(self, store, zvec):
        """A peer with twelve mutually distinct notes, enough for z-scoring."""
        embedder = _distinct_embedder()
        peer = await store.create_peer("rank_peer")
        notes = [
            await _add_note(
                store, zvec, embedder, peer.id, f"archive record {i} of the ledger"
            )
            for i in range(12)
        ]
        retriever = Retriever(
            store, zvec, embedder, qvalue_tracker=QValueTracker(store)
        )
        feedback = FeedbackProcessor(
            store, QValueTracker(store), NoteWriter(store, embedder, zvec)
        )
        return peer, notes, retriever, feedback

    @pytest.mark.asyncio
    async def test_positive_feedback_lifts_rank(self, corpus, no_exploration):
        peer, _notes, retriever, feedback = corpus
        baseline = await retriever.retrieve("archive record ledger", peer.id, limit=12)
        assert len(baseline) == 12

        underdog = baseline[-1].note.id
        await feedback.record_thumbs_up(peer.id, None, [underdog])

        after = await retriever.retrieve("archive record ledger", peer.id, limit=12)
        assert _rank_of(after, underdog) < _rank_of(baseline, underdog)
        boosted = next(r for r in after if r.note.id == underdog)
        assert boosted.q_value_boost > 0.0

    @pytest.mark.asyncio
    async def test_negative_feedback_lowers_rank(self, corpus, no_exploration):
        peer, _notes, retriever, feedback = corpus
        baseline = await retriever.retrieve("archive record ledger", peer.id, limit=12)

        favourite = baseline[0].note.id
        await feedback.record_thumbs_down(peer.id, None, [favourite])

        after = await retriever.retrieve("archive record ledger", peer.id, limit=12)
        assert _rank_of(after, favourite) > _rank_of(baseline, favourite)
        penalized = next(r for r in after if r.note.id == favourite)
        assert penalized.q_value_boost < 0.0

    @pytest.mark.asyncio
    async def test_qvalue_persists_between_retrievals(self, corpus, no_exploration):
        peer, notes, retriever, feedback = corpus
        await feedback.record_thumbs_up(peer.id, None, [notes[3].id])

        stored = await retriever._db.get_note(notes[3].id)
        assert stored.q_value > 0.0

    @pytest.mark.asyncio
    async def test_full_pipeline_ranking_reflects_qvalues(
        self, corpus, no_exploration
    ):
        """Write → feedback → retrieve: liked above untouched above disliked."""
        peer, notes, retriever, feedback = corpus
        liked, disliked, neutral = notes[0], notes[1], notes[2]

        await feedback.record_thumbs_up(peer.id, None, [liked.id])
        await feedback.record_thumbs_down(peer.id, None, [disliked.id])

        results = await retriever.retrieve("archive record ledger", peer.id, limit=12)
        assert _rank_of(results, liked.id) < _rank_of(results, neutral.id)
        assert _rank_of(results, neutral.id) < _rank_of(results, disliked.id)

        by_id = {r.note.id: r for r in results}
        assert by_id[liked.id].q_value_boost > by_id[neutral.id].q_value_boost
        assert by_id[neutral.id].q_value_boost > by_id[disliked.id].q_value_boost

    @pytest.mark.asyncio
    async def test_implicit_signals_move_ranking_less_than_explicit(
        self, corpus, no_exploration
    ):
        peer, notes, retriever, feedback = corpus
        await feedback.record_thumbs_up(peer.id, None, [notes[0].id])
        await feedback.record_implicit(peer.id, None, [notes[1].id], "positive")

        results = await retriever.retrieve("archive record ledger", peer.id, limit=12)
        by_id = {r.note.id: r for r in results}
        assert by_id[notes[0].id].q_value_boost > by_id[notes[1].id].q_value_boost


# ── TestCorrectionFlow ───────────────────────────────────────────


class TestCorrectionFlow:
    """A correction hides the contradicted memory and surfaces the user's own."""

    @pytest.fixture
    async def corrected(self, store, zvec):
        """A peer whose only note has been corrected by the user."""
        embedder = _distinct_embedder()
        peer = await store.create_peer("correct_peer")
        stale = await _add_note(
            store, zvec, embedder, peer.id, "alice works at the Berlin office"
        )
        feedback = FeedbackProcessor(
            store, QValueTracker(store), NoteWriter(store, embedder, zvec)
        )
        replacement = await feedback.record_correction(
            peer.id, None, stale.id, "alice works at the Munich office"
        )
        retriever = Retriever(store, zvec, embedder)
        return peer, stale, replacement, retriever

    @pytest.mark.asyncio
    async def test_old_note_is_invalidated_not_deleted(self, store, corrected):
        _peer, stale, replacement, _retriever = corrected
        reloaded = await store.get_note(stale.id)
        assert reloaded is not None
        assert reloaded.is_invalidated is True
        assert reloaded.invalidated_by == replacement.id

    @pytest.mark.asyncio
    async def test_old_note_excluded_from_retrieval(self, corrected, no_exploration):
        peer, stale, _replacement, retriever = corrected
        results = await retriever.retrieve("alice works office", peer.id)
        assert stale.id not in {r.note.id for r in results}

    @pytest.mark.asyncio
    async def test_replacement_surfaces_with_user_confirmed_provenance(
        self, corrected, no_exploration
    ):
        peer, _stale, replacement, retriever = corrected
        results = await retriever.retrieve("alice works office", peer.id)

        surfaced = next((r for r in results if r.note.id == replacement.id), None)
        assert surfaced is not None
        assert surfaced.note.provenance == FEEDBACK_REPLACEMENT_PROVENANCE
        assert surfaced.note.provenance == "user_confirmed"
        assert surfaced.note.correction_of == _stale_id(corrected)
        # The user's own words, so not discounted like agreement with the agent
        assert surfaced.provenance_weight == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_correction_is_the_only_surviving_answer(
        self, corrected, no_exploration
    ):
        peer, stale, replacement, retriever = corrected
        results = await retriever.retrieve("alice works office", peer.id)
        assert [r.note.id for r in results] == [replacement.id]
        assert "Munich" in results[0].note.content
        assert stale.id not in {r.note.id for r in results}


def _stale_id(corrected) -> str:
    """Pull the corrected note's ID out of the `corrected` fixture tuple."""
    _peer, stale, _replacement, _retriever = corrected
    return stale.id


# ── TestAntisycophancyComposition ────────────────────────────────


class TestAntisycophancyComposition:
    """Topic diversity and epsilon exploration stack into a valid result set."""

    @pytest.fixture
    async def topics(self, store, zvec):
        """Six notes on one topic and two on another, all matching one query."""
        embedder = _topic_embedder()
        peer = await store.create_peer("topic_peer")
        crowded = [
            await _add_note(
                store, zvec, embedder, peer.id, f"python packaging detail {i} logged"
            )
            for i in range(6)
        ]
        sparse = [
            await _add_note(
                store, zvec, embedder, peer.id, f"sailing harbour detail {i} logged"
            )
            for i in range(2)
        ]
        retriever = Retriever(store, zvec, embedder)
        return peer, crowded, sparse, retriever

    @pytest.mark.asyncio
    async def test_diversity_cap_trims_the_crowded_topic(
        self, topics, no_exploration
    ):
        peer, crowded, sparse, retriever = topics
        results = await retriever.retrieve("detail logged", peer.id, limit=8)

        crowded_ids = {n.id for n in crowded}
        max_allowed = int(ANTISYC_TOPIC_CLUSTER_CAP * 8)
        assert len([r for r in results if r.note.id in crowded_ids]) <= max_allowed
        # Neither sparse-topic note is crowded out.
        assert {n.id for n in sparse} <= {r.note.id for r in results}

    @pytest.mark.asyncio
    async def test_layers_compose_into_a_valid_result_set(
        self, topics, always_explore
    ):
        peer, crowded, _sparse, retriever = topics
        results = await retriever.retrieve("detail logged", peer.id, limit=8)

        ids = [r.note.id for r in results]
        assert len(ids) == len(set(ids)), "no result may appear twice"
        assert all(isinstance(r, RetrievalResult) for r in results)
        assert all(r.note.peer_id == peer.id for r in results)

        explored = [r for r in results if r.source == EXPLORATION_SOURCE]
        assert len(explored) == 1
        assert explored[0].score == 0.0

        # The cap governs the results retrieval earned; the exploration slot is
        # deliberately outside it.
        crowded_ids = {n.id for n in crowded}
        earned = [r for r in results if r.source != EXPLORATION_SOURCE]
        assert len([r for r in earned if r.note.id in crowded_ids]) <= int(
            ANTISYC_TOPIC_CLUSTER_CAP * 8
        )

    @pytest.mark.asyncio
    async def test_exploration_note_is_recorded_as_surfaced(
        self, store, topics, always_explore
    ):
        peer, _crowded, _sparse, retriever = topics
        results = await retriever.retrieve("detail logged", peer.id, limit=8)

        explored = next(r for r in results if r.source == EXPLORATION_SOURCE)
        reloaded = await store.get_note(explored.note.id)
        assert reloaded.times_surfaced == 1
        assert reloaded.last_accessed_at is not None

    @pytest.mark.asyncio
    async def test_guards_can_be_disabled(self, store, zvec, topics, always_explore):
        """With the guards off, every match comes back and nothing is injected."""
        peer, crowded, sparse, _retriever = topics
        embedder = _topic_embedder()
        plain = Retriever(store, zvec, embedder, enable_antisycophancy=False)

        results = await plain.retrieve("detail logged", peer.id, limit=8)
        assert len(results) == len(crowded) + len(sparse)
        assert all(r.source != EXPLORATION_SOURCE for r in results)

    @pytest.mark.asyncio
    async def test_retrieval_survives_a_broken_diversity_pass(
        self, topics, no_exploration
    ):
        """A guard that throws must cost the user nothing but the guard."""
        peer, crowded, sparse, retriever = topics
        with patch(
            "mnemosyne.retrieval.retriever.enforce_topic_diversity",
            side_effect=Exception("diversity down"),
        ):
            results = await retriever.retrieve("detail logged", peer.id, limit=8)

        # Uncapped, so every match comes back rather than nothing at all.
        assert len(results) == len(crowded) + len(sparse)

    @pytest.mark.asyncio
    async def test_retrieval_survives_a_broken_exploration_pass(self, topics):
        peer, _crowded, _sparse, retriever = topics
        with patch(
            "mnemosyne.retrieval.retriever.apply_epsilon_exploration",
            side_effect=Exception("exploration down"),
        ):
            results = await retriever.retrieve("detail logged", peer.id, limit=8)

        assert len(results) >= 1
        assert all(r.source != EXPLORATION_SOURCE for r in results)


# ── TestReflectiveOnSimpleQueries ────────────────────────────────


class TestReflectiveOnSimpleQueries:
    """A simple query costs exactly one retrieval and returns the same results."""

    @pytest.fixture
    async def reflective_setup(self, store, zvec):
        """A retriever plus a reflective wrapper with no reflect client."""
        embedder = _distinct_embedder()
        peer = await store.create_peer("reflect_peer")
        for i in range(5):
            await _add_note(
                store, zvec, embedder, peer.id, f"my hometown fact {i} on file"
            )

        retriever = Retriever(store, zvec, embedder)
        # No embedder on the router: the distance signal abstains rather than
        # firing on a mock geometry that means nothing.
        reflective = create_reflective_retriever(
            retriever, router=create_router(None), deriver_client=None, embedder=None
        )
        return peer, retriever, reflective

    @pytest.mark.asyncio
    async def test_simple_query_skips_the_loop(
        self, reflective_setup, no_exploration
    ):
        peer, _retriever, reflective = reflective_setup
        outcome = await reflective.retrieve("what is my hometown fact", peer.id)

        assert outcome.is_complex is False
        assert outcome.iterations == 0
        assert outcome.evidence == {}
        assert outcome.gaps == []
        assert len(outcome.results) >= 1

    @pytest.mark.asyncio
    async def test_simple_query_costs_one_retrieval(
        self, reflective_setup, no_exploration
    ):
        peer, retriever, reflective = reflective_setup
        with patch.object(
            retriever, "retrieve", wraps=retriever.retrieve
        ) as spy:
            await reflective.retrieve("what is my hometown fact", peer.id)
        assert spy.call_count == 1

    @pytest.mark.asyncio
    async def test_simple_query_matches_standard_retrieval(
        self, reflective_setup, no_exploration
    ):
        peer, retriever, reflective = reflective_setup
        query = "what is my hometown fact"

        baseline = await retriever.retrieve(query, peer.id)
        outcome = await reflective.retrieve(query, peer.id)

        assert [r.note.id for r in outcome.results] == [r.note.id for r in baseline]

    @pytest.mark.asyncio
    async def test_latency_is_tracked(self, reflective_setup, no_exploration):
        peer, _retriever, reflective = reflective_setup
        outcome = await reflective.retrieve("what is my hometown fact", peer.id)
        assert outcome.latency_ms >= 0.0
