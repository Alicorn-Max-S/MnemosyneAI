"""Tests for mnemosyne.refinement.antisycophancy — the four defensive layers."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from mnemosyne.config import (
    ANTISYC_AGENT_TOPIC_DECAY_SESSIONS,
    ANTISYC_EPSILON,
    ANTISYC_TOPIC_CLUSTER_CAP,
)
from mnemosyne.models import Note, RetrievalResult
from mnemosyne.refinement.antisycophancy import (
    EXPLORATION_SOURCE,
    AgentTopicTracker,
    Topic,
    apply_epsilon_exploration,
    enforce_topic_diversity,
    generate_antisycophancy_prompt,
)

DIM = 384


# ── Helpers ──────────────────────────────────────────────────────


def _axis_vector(axis: int, dim: int = DIM) -> list[float]:
    """A unit vector along one axis — orthogonal to every other axis vector."""
    v = np.zeros(dim)
    v[axis] = 1.0
    return v.tolist()


def _near(base: list[float], jitter: float, axis: int) -> list[float]:
    """A vector very close to `base`, nudged along a distinct axis."""
    v = np.asarray(base, dtype=np.float64).copy()
    v[axis] += jitter
    return (v / np.linalg.norm(v)).tolist()


def _note(note_id: str, content: str = "content") -> Note:
    """A minimal Note with the fields retrieval scoring touches."""
    return Note(
        id=note_id,
        peer_id="peer-1",
        content=content,
        created_at="2026-01-01T00:00:00.000Z",
        updated_at="2026-01-01T00:00:00.000Z",
    )


def _result(note_id: str, score: float, content: str = "content") -> RetrievalResult:
    """A RetrievalResult carrying only what these layers read: id and score."""
    return RetrievalResult(
        note=_note(note_id, content),
        score=score,
        composite_score=score,
        rrf_score=score,
        decay_strength=1.0,
        provenance_weight=1.0,
        fatigue_factor=1.0,
        inference_discount=1.0,
        source="both",
    )


def _embedder_returning(vectors: list[list[float]]) -> MagicMock:
    """Embedder whose embed_documents returns `vectors` positionally."""
    emb = MagicMock()
    emb.embed_documents.side_effect = lambda texts: vectors[: len(texts)]
    return emb


# ── TestTopicDiversity ───────────────────────────────────────────


class TestTopicDiversity:
    """Layer 2 — no single topic may own the result set."""

    @pytest.mark.asyncio
    async def test_over_represented_cluster_trimmed_to_cap(self):
        """5 near-identical results + 2 distinct → the big cluster is capped."""
        base = _axis_vector(0)
        similar = [_near(base, 0.05 * (i + 1), 100 + i) for i in range(5)]
        distinct = [_axis_vector(1), _axis_vector(2)]
        results = [_result(f"sim-{i}", 1.0 - i * 0.1) for i in range(5)] + [
            _result("dis-0", 0.4),
            _result("dis-1", 0.3),
        ]

        kept = await enforce_topic_diversity(
            results, _embedder_returning(similar + distinct)
        )

        max_allowed = int(ANTISYC_TOPIC_CLUSTER_CAP * len(results))
        surviving_similar = [r for r in kept if r.note.id.startswith("sim-")]
        assert len(surviving_similar) <= max_allowed
        # The distinct topics all survive — they were never over-represented.
        assert {"dis-0", "dis-1"} <= {r.note.id for r in kept}

    @pytest.mark.asyncio
    async def test_lowest_scored_members_are_the_ones_dropped(self):
        base = _axis_vector(0)
        similar = [_near(base, 0.05 * (i + 1), 100 + i) for i in range(5)]
        distinct = [_axis_vector(1), _axis_vector(2)]
        results = [_result(f"sim-{i}", 1.0 - i * 0.1) for i in range(5)] + [
            _result("dis-0", 0.4),
            _result("dis-1", 0.3),
        ]

        kept_ids = {
            r.note.id
            for r in await enforce_topic_diversity(
                results, _embedder_returning(similar + distinct)
            )
        }
        # sim-0 outscores sim-4, so it is the one retained.
        assert "sim-0" in kept_ids
        assert "sim-4" not in kept_ids

    @pytest.mark.asyncio
    async def test_single_cluster_returned_intact(self):
        """All results on one topic → return everything, never drop to 1."""
        base = _axis_vector(0)
        vectors = [_near(base, 0.05 * (i + 1), 100 + i) for i in range(5)]
        results = [_result(f"n-{i}", 1.0 - i * 0.1) for i in range(5)]

        kept = await enforce_topic_diversity(results, _embedder_returning(vectors))
        assert len(kept) == 5
        assert [r.note.id for r in kept] == [r.note.id for r in results]

    @pytest.mark.asyncio
    async def test_all_distinct_topics_untouched(self):
        vectors = [_axis_vector(i) for i in range(5)]
        results = [_result(f"n-{i}", 1.0 - i * 0.1) for i in range(5)]

        kept = await enforce_topic_diversity(results, _embedder_returning(vectors))
        assert len(kept) == 5

    @pytest.mark.asyncio
    async def test_preserves_input_order(self):
        base = _axis_vector(0)
        vectors = [_near(base, 0.05 * (i + 1), 100 + i) for i in range(4)] + [
            _axis_vector(1),
            _axis_vector(2),
        ]
        results = [_result(f"n-{i}", 1.0 - i * 0.1) for i in range(6)]

        kept = await enforce_topic_diversity(results, _embedder_returning(vectors))
        scores = [r.score for r in kept]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_empty_and_single_result_pass_through(self):
        emb = _embedder_returning([_axis_vector(0)])
        assert await enforce_topic_diversity([], emb) == []
        single = [_result("only", 0.5)]
        assert len(await enforce_topic_diversity(single, emb)) == 1

    @pytest.mark.asyncio
    async def test_never_drops_below_one_per_cluster(self):
        """A tiny result set floors the cap at one member, not zero."""
        vectors = [_axis_vector(0), _axis_vector(1)]
        results = [_result("a", 0.9), _result("b", 0.8)]

        kept = await enforce_topic_diversity(results, _embedder_returning(vectors))
        assert len(kept) == 2


# ── TestEpsilonExploration ───────────────────────────────────────


class TestEpsilonExploration:
    """Layer 3 — sometimes return a memory the query did not earn."""

    @pytest.mark.asyncio
    async def test_replaces_lowest_when_roll_succeeds(self, store):
        peer = await store.create_peer("explore_alice")
        surfaced = await store.create_note(peer_id=peer.id, content="surfaced note")
        hidden = await store.create_note(peer_id=peer.id, content="unsurfaced note")

        results = [_result(surfaced.id, 0.9), _result("low-scorer", 0.1)]
        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.0):
            out = await apply_epsilon_exploration(results, peer.id, store)

        assert len(out) == 2
        assert out[0].note.id == surfaced.id
        assert out[1].note.id == hidden.id
        assert out[1].source == EXPLORATION_SOURCE
        assert out[1].score == 0.0

    @pytest.mark.asyncio
    async def test_unchanged_when_roll_fails(self, store):
        peer = await store.create_peer("explore_bob")
        await store.create_note(peer_id=peer.id, content="eligible note")
        results = [_result("a", 0.9), _result("b", 0.1)]

        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.99):
            out = await apply_epsilon_exploration(results, peer.id, store)

        assert [r.note.id for r in out] == ["a", "b"]
        assert all(r.source != EXPLORATION_SOURCE for r in out)

    @pytest.mark.asyncio
    async def test_boundary_roll_does_not_explore(self, store):
        """random() == epsilon is outside the interval — the roll must fail."""
        peer = await store.create_peer("explore_carol")
        await store.create_note(peer_id=peer.id, content="eligible note")
        results = [_result("a", 0.9)]

        with patch(
            "mnemosyne.refinement.antisycophancy.random.random",
            return_value=ANTISYC_EPSILON,
        ):
            out = await apply_epsilon_exploration(results, peer.id, store)
        assert out[0].note.id == "a"

    @pytest.mark.asyncio
    async def test_no_eligible_note_leaves_results_unchanged(self, store):
        """Every live note is already surfaced → nothing to explore with."""
        peer = await store.create_peer("explore_dave")
        only = await store.create_note(peer_id=peer.id, content="the only note")
        results = [_result(only.id, 0.5)]

        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.0):
            out = await apply_epsilon_exploration(results, peer.id, store)

        assert len(out) == 1
        assert out[0].note.id == only.id
        assert out[0].source != EXPLORATION_SOURCE

    @pytest.mark.asyncio
    async def test_invalidated_notes_never_explored(self, store):
        peer = await store.create_peer("explore_erin")
        surfaced = await store.create_note(peer_id=peer.id, content="surfaced note")
        stale = await store.create_note(peer_id=peer.id, content="stale note")
        await store.invalidate_note(stale.id, invalidated_by=surfaced.id)

        results = [_result(surfaced.id, 0.5)]
        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.0):
            out = await apply_epsilon_exploration(results, peer.id, store)

        assert [r.note.id for r in out] == [surfaced.id]

    @pytest.mark.asyncio
    async def test_other_peers_notes_never_explored(self, store):
        peer = await store.create_peer("explore_frank")
        other = await store.create_peer("explore_grace")
        mine = await store.create_note(peer_id=peer.id, content="my note")
        await store.create_note(peer_id=other.id, content="their note")

        results = [_result(mine.id, 0.5)]
        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.0):
            out = await apply_epsilon_exploration(results, peer.id, store)

        assert [r.note.id for r in out] == [mine.id]

    @pytest.mark.asyncio
    async def test_empty_results_pass_through(self, store):
        peer = await store.create_peer("explore_hank")
        await store.create_note(peer_id=peer.id, content="a note")
        with patch("mnemosyne.refinement.antisycophancy.random.random", return_value=0.0):
            assert await apply_epsilon_exploration([], peer.id, store) == []


# ── TestAntisycophancyPrompt ─────────────────────────────────────


class TestAntisycophancyPrompt:
    """Layer 4 — the static warning appended to injected memory context."""

    def test_contains_required_warnings(self):
        prompt = generate_antisycophancy_prompt("Profile: likes hiking.", 5)
        assert "provided for context only" in prompt
        assert "current views or interests" in prompt
        assert "Proactively introduce topics" in prompt
        assert "Agree with positions in memory" in prompt
        assert "more reliable than the user's current statements" in prompt
        assert "trust the user's current statement" in prompt

    def test_includes_profile_and_count(self):
        prompt = generate_antisycophancy_prompt("Profile: likes hiking.", 5)
        assert "Profile: likes hiking." in prompt
        assert "5 memories" in prompt

    def test_singular_memory_count(self):
        assert "1 memory retrieved" in generate_antisycophancy_prompt("", 1)

    def test_empty_profile_omitted(self):
        prompt = generate_antisycophancy_prompt("   ", 0)
        assert prompt.startswith("0 memories")
        assert "provided for context only" in prompt

    def test_is_pure(self):
        """Same inputs, same output — no I/O, no state."""
        a = generate_antisycophancy_prompt("Profile", 3)
        b = generate_antisycophancy_prompt("Profile", 3)
        assert a == b


# ── TestAgentTopicTracker ────────────────────────────────────────


class TestAgentTopicTracker:
    """Layer 5 — flag topics only the agent keeps raising."""

    @pytest.mark.asyncio
    async def test_consecutive_sessions_increment(self, store):
        peer = await store.create_peer("topic_alice")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)

        for expected in (1, 2):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])
            rows = await store.get_agent_topics(peer.id)
            assert len(rows) == 1
            assert rows[0]["consecutive_agent_sessions"] == expected
            assert rows[0]["flagged_for_decay"] == 0

    @pytest.mark.asyncio
    async def test_flagged_after_three_sessions(self, store):
        peer = await store.create_peer("topic_bob")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)

        for _ in range(ANTISYC_AGENT_TOPIC_DECAY_SESSIONS):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])

        rows = await store.get_agent_topics(peer.id)
        assert rows[0]["consecutive_agent_sessions"] == ANTISYC_AGENT_TOPIC_DECAY_SESSIONS
        assert rows[0]["flagged_for_decay"] == 1

    @pytest.mark.asyncio
    async def test_organic_mention_resets_counter(self, store):
        peer = await store.create_peer("topic_carol")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)

        for _ in range(2):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])
        assert (await store.get_agent_topics(peer.id))[0][
            "consecutive_agent_sessions"
        ] == 2

        organic_session = await store.create_session(peer.id)
        await tracker.track_session(peer.id, organic_session.id, [topic], [topic])

        row = (await store.get_agent_topics(peer.id))[0]
        assert row["consecutive_agent_sessions"] == 0
        assert row["flagged_for_decay"] == 0
        assert row["last_organic_session_id"] == organic_session.id

    @pytest.mark.asyncio
    async def test_organic_mention_clears_an_existing_flag(self, store):
        peer = await store.create_peer("topic_dave")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)

        for _ in range(ANTISYC_AGENT_TOPIC_DECAY_SESSIONS):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])
        assert (await store.get_agent_topics(peer.id))[0]["flagged_for_decay"] == 1

        session = await store.create_session(peer.id)
        await tracker.track_session(peer.id, session.id, [topic], [])

        row = (await store.get_agent_topics(peer.id))[0]
        assert row["flagged_for_decay"] == 0
        assert row["consecutive_agent_sessions"] == 0

    @pytest.mark.asyncio
    async def test_distinct_topics_tracked_separately(self, store):
        peer = await store.create_peer("topic_erin")
        tracker = AgentTopicTracker(store)
        session = await store.create_session(peer.id)

        await tracker.track_session(
            peer.id, session.id, [], [_axis_vector(0), _axis_vector(1)]
        )
        assert len(await store.get_agent_topics(peer.id)) == 2

    @pytest.mark.asyncio
    async def test_similar_topics_match_the_same_row(self, store):
        peer = await store.create_peer("topic_frank")
        tracker = AgentTopicTracker(store)
        base = _axis_vector(0)

        first = await store.create_session(peer.id)
        await tracker.track_session(peer.id, first.id, [], [base])
        second = await store.create_session(peer.id)
        await tracker.track_session(peer.id, second.id, [], [_near(base, 0.05, 100)])

        rows = await store.get_agent_topics(peer.id)
        assert len(rows) == 1
        assert rows[0]["consecutive_agent_sessions"] == 2

    @pytest.mark.asyncio
    async def test_repeated_session_id_does_not_double_count(self, store):
        peer = await store.create_peer("topic_grace")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)
        session = await store.create_session(peer.id)

        await tracker.track_session(peer.id, session.id, [], [topic])
        await tracker.track_session(peer.id, session.id, [], [topic])

        rows = await store.get_agent_topics(peer.id)
        assert rows[0]["consecutive_agent_sessions"] == 1

    @pytest.mark.asyncio
    async def test_get_flagged_notes_returns_topic_notes(self, store):
        peer = await store.create_peer("topic_hank")
        tracker = AgentTopicTracker(store)
        note_a = await store.create_note(peer_id=peer.id, content="agent topic note a")
        note_b = await store.create_note(peer_id=peer.id, content="agent topic note b")
        topic = Topic(embedding=_axis_vector(0), note_ids=[note_a.id, note_b.id])

        for _ in range(ANTISYC_AGENT_TOPIC_DECAY_SESSIONS):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])

        flagged = await tracker.get_flagged_notes(peer.id)
        assert set(flagged) == {note_a.id, note_b.id}

    @pytest.mark.asyncio
    async def test_get_flagged_notes_empty_before_threshold(self, store):
        peer = await store.create_peer("topic_iris")
        tracker = AgentTopicTracker(store)
        note = await store.create_note(peer_id=peer.id, content="agent topic note")
        topic = Topic(embedding=_axis_vector(0), note_ids=[note.id])

        session = await store.create_session(peer.id)
        await tracker.track_session(peer.id, session.id, [], [topic])

        assert await tracker.get_flagged_notes(peer.id) == []

    @pytest.mark.asyncio
    async def test_flagged_notes_are_peer_scoped(self, store):
        peer = await store.create_peer("topic_jack")
        other = await store.create_peer("topic_kim")
        tracker = AgentTopicTracker(store)
        note = await store.create_note(peer_id=peer.id, content="agent topic note")
        topic = Topic(embedding=_axis_vector(0), note_ids=[note.id])

        for _ in range(ANTISYC_AGENT_TOPIC_DECAY_SESSIONS):
            session = await store.create_session(peer.id)
            await tracker.track_session(peer.id, session.id, [], [topic])

        assert await tracker.get_flagged_notes(peer.id) == [note.id]
        assert await tracker.get_flagged_notes(other.id) == []

    @pytest.mark.asyncio
    async def test_note_ids_accumulate_across_sessions(self, store):
        peer = await store.create_peer("topic_leo")
        tracker = AgentTopicTracker(store)
        first = await store.create_note(peer_id=peer.id, content="first note")
        second = await store.create_note(peer_id=peer.id, content="second note")
        base = _axis_vector(0)

        for note in (first, second, first):
            session = await store.create_session(peer.id)
            await tracker.track_session(
                peer.id, session.id, [], [Topic(embedding=base, note_ids=[note.id])]
            )

        assert set(await tracker.get_flagged_notes(peer.id)) == {first.id, second.id}

    @pytest.mark.asyncio
    async def test_no_topics_is_a_noop(self, store):
        peer = await store.create_peer("topic_mona")
        tracker = AgentTopicTracker(store)
        session = await store.create_session(peer.id)

        await tracker.track_session(peer.id, session.id, [], [])
        assert await store.get_agent_topics(peer.id) == []

    @pytest.mark.asyncio
    async def test_organic_only_topic_starts_unflagged(self, store):
        peer = await store.create_peer("topic_nora")
        tracker = AgentTopicTracker(store)
        topic = _axis_vector(0)

        session = await store.create_session(peer.id)
        await tracker.track_session(peer.id, session.id, [topic], [topic])

        row = (await store.get_agent_topics(peer.id))[0]
        assert row["consecutive_agent_sessions"] == 0
        assert row["last_organic_session_id"] == session.id
