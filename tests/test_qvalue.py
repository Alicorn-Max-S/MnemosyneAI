"""Tests for mnemosyne.refinement.qvalue — MemRL Q-value tracking."""

import pytest

from mnemosyne.config import (
    QVALUE_BOOST_CLAMP,
    QVALUE_DEFAULT,
    QVALUE_LEARNING_RATE,
    QVALUE_NEGATIVE_REWARD,
    QVALUE_POSITIVE_REWARD,
    QVALUE_WEIGHT_IN_COMPOSITE,
    QVALUE_ZSCORE_MIN_SAMPLES,
)
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.retrieval.scorer import compute_composite_score


# ── Fixtures / helpers ───────────────────────────────────────────


@pytest.fixture
def tracker(store):
    """QValueTracker wired to the real temp-dir SQLite store."""
    return QValueTracker(store)


async def _peer_with_notes(store, name, count, contents=None):
    """Create a peer plus `count` notes, returning (peer, notes)."""
    peer = await store.create_peer(name)
    notes = []
    for i in range(count):
        content = contents[i] if contents else f"{name} note number {i}"
        notes.append(await store.create_note(peer_id=peer.id, content=content))
    return peer, notes


# ── TestQValueDefault ────────────────────────────────────────────


class TestQValueDefault:
    """New notes start at the default Q-value."""

    @pytest.mark.asyncio
    async def test_new_note_qvalue_is_zero(self, store):
        _, notes = await _peer_with_notes(store, "alice", 1)
        assert notes[0].q_value == QVALUE_DEFAULT
        assert notes[0].q_value == 0.0

    @pytest.mark.asyncio
    async def test_default_persists_through_reload(self, store):
        _, notes = await _peer_with_notes(store, "bob", 1)
        reloaded = await store.get_note(notes[0].id)
        assert reloaded.q_value == 0.0


# ── TestQValueUpdate ─────────────────────────────────────────────


class TestQValueUpdate:
    """Temporal-difference updates move Q-values in the right direction."""

    @pytest.mark.asyncio
    async def test_positive_update_increases(self, store, tracker):
        _, notes = await _peer_with_notes(store, "carol", 1)
        new_q = await tracker.update(notes[0].id, QVALUE_POSITIVE_REWARD)
        assert new_q > 0.0
        assert abs(new_q - QVALUE_LEARNING_RATE * QVALUE_POSITIVE_REWARD) < 1e-9

    @pytest.mark.asyncio
    async def test_negative_update_decreases(self, store, tracker):
        _, notes = await _peer_with_notes(store, "dave", 1)
        new_q = await tracker.update(notes[0].id, QVALUE_NEGATIVE_REWARD)
        assert new_q < 0.0
        assert abs(new_q - QVALUE_LEARNING_RATE * QVALUE_NEGATIVE_REWARD) < 1e-9

    @pytest.mark.asyncio
    async def test_negative_is_asymmetric_to_positive(self, store, tracker):
        """A thumbs-down moves Q less far than a thumbs-up (reward asymmetry)."""
        _, notes = await _peer_with_notes(store, "erin", 2)
        up = await tracker.update(notes[0].id, QVALUE_POSITIVE_REWARD)
        down = await tracker.update(notes[1].id, QVALUE_NEGATIVE_REWARD)
        assert abs(down) < abs(up)

    @pytest.mark.asyncio
    async def test_update_persists_to_sqlite(self, store, tracker):
        _, notes = await _peer_with_notes(store, "frank", 1)
        new_q = await tracker.update(notes[0].id, QVALUE_POSITIVE_REWARD)
        reloaded = await store.get_note(notes[0].id)
        assert abs(reloaded.q_value - new_q) < 1e-9

    @pytest.mark.asyncio
    async def test_repeated_updates_converge_toward_reward(self, store, tracker):
        _, notes = await _peer_with_notes(store, "gina", 1)
        previous = 0.0
        for _ in range(20):
            current = await tracker.update(notes[0].id, QVALUE_POSITIVE_REWARD)
            assert current > previous
            previous = current
        assert previous < QVALUE_POSITIVE_REWARD  # asymptotic, never overshoots

    @pytest.mark.asyncio
    async def test_unknown_note_returns_default(self, tracker):
        assert await tracker.update("does-not-exist", QVALUE_POSITIVE_REWARD) == QVALUE_DEFAULT


# ── TestQValueBatchUpdate ────────────────────────────────────────


class TestQValueBatchUpdate:
    """Batch updates apply the same reward across many notes."""

    @pytest.mark.asyncio
    async def test_batch_applies_to_all(self, store, tracker):
        _, notes = await _peer_with_notes(store, "hank", 5)
        note_ids = [n.id for n in notes]
        updated = await tracker.batch_update(note_ids, QVALUE_POSITIVE_REWARD)

        assert set(updated) == set(note_ids)
        for note_id in note_ids:
            reloaded = await store.get_note(note_id)
            assert reloaded.q_value > 0.0
            assert abs(reloaded.q_value - updated[note_id]) < 1e-9

    @pytest.mark.asyncio
    async def test_batch_respects_existing_values(self, store, tracker):
        """Each note updates from its own prior Q, not from zero."""
        _, notes = await _peer_with_notes(store, "iris", 2)
        await tracker.update(notes[0].id, QVALUE_POSITIVE_REWARD)
        updated = await tracker.batch_update(
            [n.id for n in notes], QVALUE_POSITIVE_REWARD
        )
        assert updated[notes[0].id] > updated[notes[1].id]

    @pytest.mark.asyncio
    async def test_empty_batch_is_noop(self, tracker):
        assert await tracker.batch_update([], QVALUE_POSITIVE_REWARD) == {}

    @pytest.mark.asyncio
    async def test_unknown_ids_skipped(self, store, tracker):
        _, notes = await _peer_with_notes(store, "jack", 1)
        updated = await tracker.batch_update(
            [notes[0].id, "missing-id"], QVALUE_POSITIVE_REWARD
        )
        assert set(updated) == {notes[0].id}


# ── TestQValueNormalization ──────────────────────────────────────


class TestQValueNormalization:
    """Z-score normalization across the peer's recent notes."""

    @pytest.mark.asyncio
    async def test_zscore_with_sufficient_samples(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "kim", 12)
        for i, note in enumerate(notes):
            await store.update_qvalue(note.id, i * 0.1)

        normalized = await tracker.normalize_qvalues(peer.id)
        assert len(normalized) == 12

        values = list(normalized.values())
        assert abs(sum(values) / len(values)) < 1e-9  # mean ~ 0
        assert max(values) > 1.0                      # spread out to unit scale
        assert min(values) < -1.0

    @pytest.mark.asyncio
    async def test_zscore_skipped_below_min_samples(self, store, tracker):
        """Below the sample floor, raw Q-values pass through unchanged."""
        count = QVALUE_ZSCORE_MIN_SAMPLES - 1
        peer, notes = await _peer_with_notes(store, "leo", count)
        for i, note in enumerate(notes):
            await store.update_qvalue(note.id, i * 0.1)

        normalized = await tracker.normalize_qvalues(peer.id)
        assert len(normalized) == count
        for i, note in enumerate(notes):
            assert abs(normalized[note.id] - i * 0.1) < 1e-9

    @pytest.mark.asyncio
    async def test_identical_qvalues_do_not_divide_by_zero(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "mona", 12)
        for note in notes:
            await store.update_qvalue(note.id, 0.5)

        normalized = await tracker.normalize_qvalues(peer.id)
        assert all(v == 0.0 for v in normalized.values())

    @pytest.mark.asyncio
    async def test_window_caps_at_configured_size(self, store, tracker):
        """Only the most recent QVALUE_ZSCORE_WINDOW notes are considered."""
        peer, _ = await _peer_with_notes(store, "nora", 12)
        normalized = await tracker.normalize_qvalues(peer.id)
        assert len(normalized) <= 100

    @pytest.mark.asyncio
    async def test_peer_isolation(self, store, tracker):
        peer_a, _ = await _peer_with_notes(store, "olive", 12)
        peer_b, notes_b = await _peer_with_notes(store, "pete", 3)
        normalized = await tracker.normalize_qvalues(peer_a.id)
        for note in notes_b:
            assert note.id not in normalized


# ── TestQValueBoost ──────────────────────────────────────────────


class TestQValueBoost:
    """The additive composite-score contribution is scaled and clamped."""

    @pytest.mark.asyncio
    async def test_zero_qvalue_gives_zero_boost(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "quinn", 12)
        boost = await tracker.get_qvalue_boost(notes[0].id, peer.id)
        assert boost == 0.0

    @pytest.mark.asyncio
    async def test_boost_scaled_by_weight(self, store, tracker):
        """Below the normalization floor, boost = raw Q x weight."""
        peer, notes = await _peer_with_notes(store, "rosa", 3)
        await store.update_qvalue(notes[0].id, 0.4)
        boost = await tracker.get_qvalue_boost(notes[0].id, peer.id)
        assert abs(boost - 0.4 * QVALUE_WEIGHT_IN_COMPOSITE) < 1e-9

    @pytest.mark.asyncio
    async def test_boost_clamped_at_upper_bound(self, store, tracker):
        """One strong outlier against a flat window would exceed the clamp."""
        peer, notes = await _peer_with_notes(store, "sam", 12)
        await store.update_qvalue(notes[0].id, 1.0)
        boost = await tracker.get_qvalue_boost(notes[0].id, peer.id)
        assert boost == QVALUE_BOOST_CLAMP

    @pytest.mark.asyncio
    async def test_boost_clamped_at_lower_bound(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "tina", 3)
        await store.update_qvalue(notes[0].id, -5.0)
        boost = await tracker.get_qvalue_boost(notes[0].id, peer.id)
        assert boost == -QVALUE_BOOST_CLAMP

    @pytest.mark.asyncio
    async def test_boost_always_within_clamp(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "umar", 12)
        for i, note in enumerate(notes):
            await store.update_qvalue(note.id, (i - 6) * 2.0)
        for note in notes:
            boost = await tracker.get_qvalue_boost(note.id, peer.id)
            assert -QVALUE_BOOST_CLAMP <= boost <= QVALUE_BOOST_CLAMP

    @pytest.mark.asyncio
    async def test_higher_qvalue_gives_higher_boost(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "vera", 12)
        for i, note in enumerate(notes):
            await store.update_qvalue(note.id, i * 0.05)
        low = await tracker.get_qvalue_boost(notes[0].id, peer.id)
        high = await tracker.get_qvalue_boost(notes[-1].id, peer.id)
        assert high > low

    @pytest.mark.asyncio
    async def test_unknown_note_gives_zero_boost(self, store, tracker):
        peer, _ = await _peer_with_notes(store, "wade", 12)
        assert await tracker.get_qvalue_boost("missing-id", peer.id) == 0.0

    @pytest.mark.asyncio
    async def test_batch_boosts_match_single_boosts(self, store, tracker):
        peer, notes = await _peer_with_notes(store, "xena", 12)
        for i, note in enumerate(notes):
            await store.update_qvalue(note.id, i * 0.05)

        q_values = {n.id: (await store.get_note(n.id)).q_value for n in notes}
        batch = await tracker.get_qvalue_boosts(peer.id, q_values)
        for note in notes:
            single = await tracker.get_qvalue_boost(note.id, peer.id)
            assert abs(batch[note.id] - single) < 1e-9

    @pytest.mark.asyncio
    async def test_batch_boosts_empty_input(self, store, tracker):
        peer, _ = await _peer_with_notes(store, "yuri", 3)
        assert await tracker.get_qvalue_boosts(peer.id, {}) == {}


# ── TestQValueInCompositeScore ───────────────────────────────────


class TestQValueInCompositeScore:
    """Q-value enters the composite score additively."""

    def test_composite_changes_with_qvalue(self):
        base = compute_composite_score(0.5, 1.0, 1.0, 1.0, 1.0)
        boosted = compute_composite_score(0.5, 1.0, 1.0, 1.0, 1.0, q_boost=0.2)
        penalized = compute_composite_score(0.5, 1.0, 1.0, 1.0, 1.0, q_boost=-0.2)
        assert boosted > base > penalized

    def test_composite_is_additive_not_multiplicative(self):
        result = compute_composite_score(0.5, 1.0, 1.0, 1.0, 1.0, q_boost=0.2)
        assert abs(result - 0.7) < 1e-9

    def test_negative_qvalue_cannot_zero_out_a_relevant_memory(self):
        """The design guarantee: a bad Q-value discounts, never erases."""
        result = compute_composite_score(
            0.5, 1.0, 1.0, 1.0, 1.0, q_boost=-QVALUE_BOOST_CLAMP
        )
        assert result > 0.0

    def test_zero_qboost_matches_legacy_signature(self):
        assert compute_composite_score(0.8, 0.9, 0.7, 0.6, 0.5) == (
            compute_composite_score(0.8, 0.9, 0.7, 0.6, 0.5, q_boost=0.0)
        )
