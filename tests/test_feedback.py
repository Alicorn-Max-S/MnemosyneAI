"""Tests for mnemosyne.refinement.feedback — feedback ingestion and corrections."""

from unittest.mock import MagicMock

import pytest

from mnemosyne.config import (
    FEEDBACK_CORRECTION_CONFIDENCE,
    FEEDBACK_REPLACEMENT_CONFIDENCE,
    FEEDBACK_REPLACEMENT_PROVENANCE,
    FEEDBACK_TYPE_CORRECTION,
    FEEDBACK_TYPE_IMPLICIT_NEGATIVE,
    FEEDBACK_TYPE_IMPLICIT_POSITIVE,
    FEEDBACK_TYPE_THUMBS_DOWN,
    FEEDBACK_TYPE_THUMBS_UP,
    QVALUE_IMPLICIT_POSITIVE,
    QVALUE_LEARNING_RATE,
    QVALUE_NEGATIVE_REWARD,
    QVALUE_POSITIVE_REWARD,
)
from mnemosyne.models import Note
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement.feedback import FeedbackProcessor
from mnemosyne.refinement.qvalue import QValueTracker


# ── Fixtures / helpers ───────────────────────────────────────────


@pytest.fixture
def mock_embedder():
    """Embedder returning a fixed vector — content is irrelevant to these tests."""
    emb = MagicMock()
    emb.embed_document.return_value = [0.1] * 384
    emb.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
    emb.embed_query.return_value = [0.1] * 384
    return emb


@pytest.fixture
def mock_zvec():
    """Vector store mock recording inserts."""
    zvec = MagicMock()
    zvec.fetch.return_value = {}
    return zvec


@pytest.fixture
def processor(store, mock_embedder, mock_zvec):
    """FeedbackProcessor on the real SQLite store with mocked vector path."""
    return FeedbackProcessor(store, QValueTracker(store), NoteWriter(store, mock_embedder, mock_zvec))


async def _peer_session_notes(store, name, count=3):
    """Create a peer, a session, and `count` notes; return (peer, session, notes)."""
    peer = await store.create_peer(name)
    session = await store.create_session(peer.id)
    notes = [
        await store.create_note(
            peer_id=peer.id, session_id=session.id, content=f"{name} fact {i}"
        )
        for i in range(count)
    ]
    return peer, session, notes


# ── TestExplicitFeedback ─────────────────────────────────────────


class TestExplicitFeedback:
    """Thumbs up / thumbs down drive Q-values."""

    @pytest.mark.asyncio
    async def test_thumbs_up_increases_qvalue(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "alice")
        await processor.record_thumbs_up(peer.id, session.id, [n.id for n in notes])

        for note in notes:
            reloaded = await store.get_note(note.id)
            assert reloaded.q_value > 0.0
            expected = QVALUE_LEARNING_RATE * QVALUE_POSITIVE_REWARD
            assert abs(reloaded.q_value - expected) < 1e-9

    @pytest.mark.asyncio
    async def test_thumbs_down_decreases_qvalue(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "bob")
        await processor.record_thumbs_down(peer.id, session.id, [n.id for n in notes])

        for note in notes:
            reloaded = await store.get_note(note.id)
            assert reloaded.q_value < 0.0

    @pytest.mark.asyncio
    async def test_thumbs_down_is_asymmetric(self, store, processor):
        """A downvote moves Q less than an upvote — negative reward is smaller."""
        peer, session, notes = await _peer_session_notes(store, "carol", count=2)
        await processor.record_thumbs_up(peer.id, session.id, [notes[0].id])
        await processor.record_thumbs_down(peer.id, session.id, [notes[1].id])

        up = (await store.get_note(notes[0].id)).q_value
        down = (await store.get_note(notes[1].id)).q_value
        assert abs(down) < abs(up)
        assert abs(down / up) == pytest.approx(
            abs(QVALUE_NEGATIVE_REWARD / QVALUE_POSITIVE_REWARD)
        )

    @pytest.mark.asyncio
    async def test_thumbs_up_returns_event(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "dave", count=1)
        event = await processor.record_thumbs_up(peer.id, session.id, [notes[0].id])
        assert event.feedback_type == FEEDBACK_TYPE_THUMBS_UP
        assert event.note_ids == [notes[0].id]
        assert event.peer_id == peer.id
        assert event.session_id == session.id

    @pytest.mark.asyncio
    async def test_feedback_without_session(self, store, processor):
        peer, _, notes = await _peer_session_notes(store, "erin", count=1)
        event = await processor.record_thumbs_up(peer.id, None, [notes[0].id])
        assert event.session_id is None


# ── TestImplicitFeedback ─────────────────────────────────────────


class TestImplicitFeedback:
    """Implicit signals apply small deltas."""

    @pytest.mark.asyncio
    async def test_implicit_positive_applies_small_delta(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "frank", count=1)
        await processor.record_implicit(
            peer.id, session.id, [notes[0].id], "positive"
        )
        reloaded = await store.get_note(notes[0].id)
        expected = QVALUE_LEARNING_RATE * QVALUE_IMPLICIT_POSITIVE
        assert reloaded.q_value > 0.0
        assert abs(reloaded.q_value - expected) < 1e-9

    @pytest.mark.asyncio
    async def test_implicit_negative_applies_small_delta(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "gina", count=1)
        await processor.record_implicit(
            peer.id, session.id, [notes[0].id], "negative"
        )
        reloaded = await store.get_note(notes[0].id)
        assert reloaded.q_value < 0.0

    @pytest.mark.asyncio
    async def test_implicit_delta_smaller_than_explicit(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "hank", count=2)
        await processor.record_thumbs_up(peer.id, session.id, [notes[0].id])
        await processor.record_implicit(
            peer.id, session.id, [notes[1].id], "positive"
        )
        explicit = (await store.get_note(notes[0].id)).q_value
        implicit = (await store.get_note(notes[1].id)).q_value
        assert 0.0 < implicit < explicit

    @pytest.mark.asyncio
    async def test_implicit_records_typed_event(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "iris", count=1)
        pos = await processor.record_implicit(
            peer.id, session.id, [notes[0].id], "positive"
        )
        neg = await processor.record_implicit(
            peer.id, session.id, [notes[0].id], "negative"
        )
        assert pos.feedback_type == FEEDBACK_TYPE_IMPLICIT_POSITIVE
        assert neg.feedback_type == FEEDBACK_TYPE_IMPLICIT_NEGATIVE

    @pytest.mark.asyncio
    async def test_unknown_signal_type_raises(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "jack", count=1)
        with pytest.raises(ValueError, match="Unknown implicit signal_type"):
            await processor.record_implicit(
                peer.id, session.id, [notes[0].id], "sideways"
            )


# ── TestCorrection ───────────────────────────────────────────────


class TestCorrection:
    """The memory correction flow: invalidate, replace, penalize."""

    @pytest.mark.asyncio
    async def test_correction_invalidates_old_note(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "kim", count=1)
        replacement = await processor.record_correction(
            peer.id, session.id, notes[0].id, "I actually work in Berlin"
        )

        old = await store.get_note(notes[0].id)
        assert old.is_invalidated is True
        assert old.invalidated_by == replacement.id

    @pytest.mark.asyncio
    async def test_correction_does_not_delete_old_note(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "leo", count=1)
        await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )
        assert await store.get_note(notes[0].id) is not None

    @pytest.mark.asyncio
    async def test_correction_drops_old_confidence(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "mona", count=1)
        await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )
        old = await store.get_note(notes[0].id)
        assert old.confidence == FEEDBACK_CORRECTION_CONFIDENCE

    @pytest.mark.asyncio
    async def test_correction_creates_replacement(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "nora", count=1)
        replacement = await processor.record_correction(
            peer.id, session.id, notes[0].id, "I actually prefer green tea"
        )

        assert isinstance(replacement, Note)
        assert replacement.id != notes[0].id
        assert replacement.content == "I actually prefer green tea"
        assert replacement.correction_of == notes[0].id
        assert replacement.is_invalidated is False

    @pytest.mark.asyncio
    async def test_replacement_has_user_confirmed_provenance(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "olive", count=1)
        replacement = await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )
        assert replacement.provenance == FEEDBACK_REPLACEMENT_PROVENANCE
        assert replacement.provenance == "user_confirmed"
        assert replacement.confidence == FEEDBACK_REPLACEMENT_CONFIDENCE

    @pytest.mark.asyncio
    async def test_replacement_embedded_into_zvec(
        self, store, processor, mock_embedder, mock_zvec
    ):
        peer, session, notes = await _peer_session_notes(store, "pete", count=1)
        replacement = await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )

        mock_embedder.embed_documents.assert_called_once_with(["corrected content"])
        mock_zvec.insert_batch.assert_called_once()
        (inserted_id, _), = mock_zvec.insert_batch.call_args[0][0]
        assert inserted_id == replacement.id
        assert replacement.zvec_id == replacement.id

    @pytest.mark.asyncio
    async def test_correction_survives_zvec_failure(
        self, store, processor, mock_zvec
    ):
        """A vector-store failure must not lose the user's correction."""
        mock_zvec.insert_batch.side_effect = Exception("zvec down")
        peer, session, notes = await _peer_session_notes(store, "quinn", count=1)

        replacement = await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )
        assert await store.get_note(replacement.id) is not None
        assert (await store.get_note(notes[0].id)).is_invalidated is True

    @pytest.mark.asyncio
    async def test_correction_penalizes_old_qvalue(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "rosa", count=1)
        await processor.record_correction(
            peer.id, session.id, notes[0].id, "corrected content"
        )
        old = await store.get_note(notes[0].id)
        expected = QVALUE_LEARNING_RATE * QVALUE_NEGATIVE_REWARD
        assert old.q_value < 0.0
        assert abs(old.q_value - expected) < 1e-9

    @pytest.mark.asyncio
    async def test_replacement_inherits_classification(self, store, processor):
        peer = await store.create_peer("sam")
        note = await store.create_note(
            peer_id=peer.id,
            content="sam lives in Rome",
            note_type="observation",
            durability="permanent",
        )
        replacement = await processor.record_correction(
            peer.id, None, note.id, "sam lives in Milan"
        )
        assert replacement.durability == "permanent"
        assert replacement.note_type == "observation"

    @pytest.mark.asyncio
    async def test_correction_records_event_with_text(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "tina", count=1)
        await processor.record_correction(
            peer.id, session.id, notes[0].id, "the corrected fact"
        )

        events = await processor.get_feedback_history(peer.id)
        assert len(events) == 1
        assert events[0].feedback_type == FEEDBACK_TYPE_CORRECTION
        assert events[0].correction_text == "the corrected fact"
        assert events[0].note_ids == [notes[0].id]

    @pytest.mark.asyncio
    async def test_correction_of_unknown_note_raises(self, store, processor):
        peer = await store.create_peer("umar")
        with pytest.raises(ValueError, match="unknown note"):
            await processor.record_correction(peer.id, None, "missing-id", "text")


# ── TestFeedbackPersistence ──────────────────────────────────────


class TestFeedbackPersistence:
    """Feedback events land in SQLite and read back in order."""

    @pytest.mark.asyncio
    async def test_events_persisted(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "vera", count=2)
        note_ids = [n.id for n in notes]
        await processor.record_thumbs_up(peer.id, session.id, note_ids)

        events = await store.get_feedback_events(peer.id)
        assert len(events) == 1
        assert events[0].feedback_type == FEEDBACK_TYPE_THUMBS_UP
        assert events[0].note_ids == note_ids
        assert events[0].created_at

    @pytest.mark.asyncio
    async def test_history_newest_first(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "wade", count=1)
        await processor.record_thumbs_up(peer.id, session.id, [notes[0].id])
        await processor.record_thumbs_down(peer.id, session.id, [notes[0].id])

        events = await processor.get_feedback_history(peer.id)
        assert [e.feedback_type for e in events] == [
            FEEDBACK_TYPE_THUMBS_DOWN,
            FEEDBACK_TYPE_THUMBS_UP,
        ]

    @pytest.mark.asyncio
    async def test_history_respects_limit(self, store, processor):
        peer, session, notes = await _peer_session_notes(store, "xena", count=1)
        for _ in range(5):
            await processor.record_thumbs_up(peer.id, session.id, [notes[0].id])
        assert len(await processor.get_feedback_history(peer.id, limit=2)) == 2

    @pytest.mark.asyncio
    async def test_history_is_peer_scoped(self, store, processor):
        peer_a, session_a, notes_a = await _peer_session_notes(store, "yuri", count=1)
        peer_b, _, _ = await _peer_session_notes(store, "zane", count=1)
        await processor.record_thumbs_up(peer_a.id, session_a.id, [notes_a[0].id])

        assert len(await processor.get_feedback_history(peer_a.id)) == 1
        assert await processor.get_feedback_history(peer_b.id) == []
