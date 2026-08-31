"""Tests for mnemosyne.refinement.correction — heuristic correction detection."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from mnemosyne.config import CORRECTION_SIMILARITY_THRESHOLD
from mnemosyne.refinement.correction import (
    CorrectionCandidate,
    CorrectionHandler,
    has_correction_signal,
)


# ── Helpers ──────────────────────────────────────────────────────

# 2-dim vectors keep the cosine geometry obvious; the handler normalizes and
# takes dot products, so dimensionality is irrelevant to the logic under test.
_QUERY_VEC = [1.0, 0.0]
_SIMILAR_VEC = [1.0, 0.3]      # cos ~ 0.958 — above threshold
_DISSIMILAR_VEC = [0.1, 1.0]   # cos ~ 0.100 — below threshold


class _ControlledEmbedder:
    """Embedder whose similarities are dictated by a content -> vector map."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors
        self.embed_query_calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.embed_query_calls += 1
        return _QUERY_VEC

    def embed_document(self, text: str) -> list[float]:
        return self._vectors.get(text, _DISSIMILAR_VEC)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_document(t) for t in texts]


def _handler(store, embedder, feedback=None) -> CorrectionHandler:
    """Build a CorrectionHandler over the real store with mocked collaborators."""
    return CorrectionHandler(
        db=store,
        embedder=embedder,
        zvec=MagicMock(),
        feedback_processor=feedback or AsyncMock(),
    )


async def _peer_with_note(store, name, content):
    """Create a peer and one note, returning (peer, note)."""
    peer = await store.create_peer(name)
    note = await store.create_note(peer_id=peer.id, content=content)
    return peer, note


# ── TestCorrectionSignals ────────────────────────────────────────


class TestCorrectionSignals:
    """The signal-word gate."""

    @pytest.mark.parametrize(
        "message",
        [
            "No, I moved away last year",
            "Actually I switched to Rust",
            "that's wrong, it was Tuesday",
            "That's not right at all",
            "I meant the other project",
            "small correction: it is 42",
            "the date is wrong",
            "that is incorrect",
        ],
    )
    def test_signal_words_detected(self, message):
        assert has_correction_signal(message) is True

    @pytest.mark.parametrize(
        "message",
        [
            "I know nothing about that",
            "Tell me more about my job",
            "The northern route is nicer",
            "Remind me what we decided",
        ],
    )
    def test_non_signals(self, message):
        assert has_correction_signal(message) is False

    def test_word_boundary_not_substring(self):
        """'no' must not fire inside 'nothing', 'know', or 'north'."""
        assert has_correction_signal("I know the north road, nothing else") is False

    def test_bare_no_is_a_signal(self):
        assert has_correction_signal("no") is True


# ── TestDetectCorrection ─────────────────────────────────────────


class TestDetectCorrection:
    """Detection requires both a signal word and semantic proximity."""

    @pytest.mark.asyncio
    async def test_finds_contradiction_with_signal_words(self, store):
        peer, note = await _peer_with_note(store, "alice", "Alice works at Acme Corp")
        embedder = _ControlledEmbedder({"Alice works at Acme Corp": _SIMILAR_VEC})
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "No, actually I left Acme last year", [note.id], peer.id
        )

        assert candidate is not None
        assert isinstance(candidate, CorrectionCandidate)
        assert candidate.note_id == note.id
        assert candidate.correction_text == "No, actually I left Acme last year"
        assert candidate.confidence > CORRECTION_SIMILARITY_THRESHOLD

    @pytest.mark.asyncio
    async def test_returns_none_without_signal_words(self, store):
        peer, note = await _peer_with_note(store, "bob", "Bob works at Acme Corp")
        embedder = _ControlledEmbedder({"Bob works at Acme Corp": _SIMILAR_VEC})
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "Tell me more about my job at Acme", [note.id], peer.id
        )
        assert candidate is None

    @pytest.mark.asyncio
    async def test_skips_embedding_when_no_signal(self, store):
        """The signal gate runs first so unrelated turns cost no embedding."""
        peer, note = await _peer_with_note(store, "carol", "Carol likes hiking")
        embedder = _ControlledEmbedder({"Carol likes hiking": _SIMILAR_VEC})
        handler = _handler(store, embedder)

        await handler.detect_correction("Tell me about hiking", [note.id], peer.id)
        assert embedder.embed_query_calls == 0

    @pytest.mark.asyncio
    async def test_returns_none_with_low_similarity(self, store):
        peer, note = await _peer_with_note(store, "dave", "Dave has a golden retriever")
        embedder = _ControlledEmbedder({"Dave has a golden retriever": _DISSIMILAR_VEC})
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "No, actually the quarterly budget was approved", [note.id], peer.id
        )
        assert candidate is None

    @pytest.mark.asyncio
    async def test_returns_none_for_empty_surfaced_notes(self, store):
        peer, _ = await _peer_with_note(store, "erin", "Erin plays piano")
        handler = _handler(store, _ControlledEmbedder({}))
        assert await handler.detect_correction("No, that's wrong", [], peer.id) is None

    @pytest.mark.asyncio
    async def test_returns_none_for_empty_message(self, store):
        peer, note = await _peer_with_note(store, "frank", "Frank plays guitar")
        handler = _handler(store, _ControlledEmbedder({}))
        assert await handler.detect_correction("", [note.id], peer.id) is None
        assert await handler.detect_correction("   ", [note.id], peer.id) is None

    @pytest.mark.asyncio
    async def test_picks_best_matching_note(self, store):
        peer = await store.create_peer("gina")
        far = await store.create_note(peer_id=peer.id, content="Gina owns a bicycle")
        near = await store.create_note(peer_id=peer.id, content="Gina lives in Lisbon")
        embedder = _ControlledEmbedder(
            {"Gina lives in Lisbon": _SIMILAR_VEC, "Gina owns a bicycle": _DISSIMILAR_VEC}
        )
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "No, I actually live in Porto", [far.id, near.id], peer.id
        )
        assert candidate is not None
        assert candidate.note_id == near.id

    @pytest.mark.asyncio
    async def test_ignores_other_peers_notes(self, store):
        peer_a = await store.create_peer("hank")
        peer_b = await store.create_peer("iris")
        note_b = await store.create_note(peer_id=peer_b.id, content="Iris drives a van")
        embedder = _ControlledEmbedder({"Iris drives a van": _SIMILAR_VEC})
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "No, that's wrong", [note_b.id], peer_a.id
        )
        assert candidate is None

    @pytest.mark.asyncio
    async def test_ignores_already_invalidated_notes(self, store):
        peer, note = await _peer_with_note(store, "jack", "Jack studies biology")
        await store.invalidate_note(note.id, invalidated_by="some-newer-note")
        embedder = _ControlledEmbedder({"Jack studies biology": _SIMILAR_VEC})
        handler = _handler(store, embedder)

        candidate = await handler.detect_correction(
            "No, actually I study chemistry", [note.id], peer.id
        )
        assert candidate is None


# ── TestApplyCorrection ──────────────────────────────────────────


class TestApplyCorrection:
    """apply_correction delegates to the FeedbackProcessor."""

    @pytest.mark.asyncio
    async def test_delegates_to_feedback_processor(self, store):
        feedback = AsyncMock()
        replacement = MagicMock(name="replacement_note")
        feedback.record_correction.return_value = replacement
        handler = _handler(store, _ControlledEmbedder({}), feedback=feedback)

        candidate = CorrectionCandidate(
            note_id="note-123", correction_text="I moved to Oslo", confidence=0.82
        )
        result = await handler.apply_correction(candidate, "peer-1", "session-1")

        assert result is replacement
        feedback.record_correction.assert_awaited_once_with(
            peer_id="peer-1",
            session_id="session-1",
            note_id="note-123",
            correction_text="I moved to Oslo",
        )

    @pytest.mark.asyncio
    async def test_session_id_optional(self, store):
        feedback = AsyncMock()
        handler = _handler(store, _ControlledEmbedder({}), feedback=feedback)

        candidate = CorrectionCandidate(
            note_id="note-9", correction_text="corrected", confidence=0.7
        )
        await handler.apply_correction(candidate, "peer-2")

        assert feedback.record_correction.await_args.kwargs["session_id"] is None

    @pytest.mark.asyncio
    async def test_detect_then_apply_round_trip(self, store, monkeypatch):
        """A detected candidate feeds straight into apply_correction."""
        peer, note = await _peer_with_note(store, "kim", "Kim manages the warehouse")
        embedder = _ControlledEmbedder({"Kim manages the warehouse": _SIMILAR_VEC})
        feedback = AsyncMock()
        handler = _handler(store, embedder, feedback=feedback)

        candidate = await handler.detect_correction(
            "Actually I manage the storefront now", [note.id], peer.id
        )
        assert candidate is not None
        await handler.apply_correction(candidate, peer.id, None)

        feedback.record_correction.assert_awaited_once()
        assert feedback.record_correction.await_args.kwargs["note_id"] == note.id
