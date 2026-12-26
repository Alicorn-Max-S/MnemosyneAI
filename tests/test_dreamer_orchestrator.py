"""Tests for DreamerProcessor and DreamerOrchestrator."""

import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest

from mnemosyne.config import LINK_TYPES
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.gemini_client import GeminiBatchError, GeminiTimeoutError
from mnemosyne.dreamer.orchestrator import CycleResult, DreamerOrchestrator
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Module-scoped embedder — model loading is expensive."""
    return Embedder()


@pytest.fixture
def zvec(tmp_path) -> ZvecStore:
    """Function-scoped Zvec store."""
    return ZvecStore(str(tmp_path))


@pytest.fixture
def mock_gemini() -> AsyncMock:
    """Mock GeminiClient with all async methods."""
    client = AsyncMock(spec=["submit_batch", "poll_until_done", "get_results"])
    client.submit_batch = AsyncMock(return_value="job-123")
    client.poll_until_done = AsyncMock(return_value=MagicMock())
    client.get_results = AsyncMock(return_value=[])
    return client


@pytest.fixture
def mock_deriver() -> MagicMock:
    """Mock Deriver (not used directly by orchestrator)."""
    return MagicMock()


# ── DreamerProcessor ──────────────────────────────────────────────


class TestProcessLinks:
    async def test_creates_links(self, store, embedder, zvec):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Fact one")
        n2 = await store.create_note(peer.id, "Fact two")

        processor = DreamerProcessor(store)
        results = [
            {
                "links": [
                    {
                        "source_id": n1.id,
                        "target_id": n2.id,
                        "link_type": "semantic",
                        "strength": 0.8,
                    }
                ]
            }
        ]

        count = await processor.process_links(results)

        assert count == 1
        links = await store.get_links(n1.id)
        assert len(links) == 1
        assert links[0].link_type == "semantic"
        assert links[0].strength == 0.8

    async def test_skips_duplicates(self, store, embedder, zvec):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Fact one")
        n2 = await store.create_note(peer.id, "Fact two")

        # Create the link first
        await store.create_link(n1.id, n2.id, "semantic", strength=0.5)

        processor = DreamerProcessor(store)
        results = [
            {
                "links": [
                    {
                        "source_id": n1.id,
                        "target_id": n2.id,
                        "link_type": "semantic",
                        "strength": 0.8,
                    }
                ]
            }
        ]

        count = await processor.process_links(results)
        assert count == 0  # Duplicate skipped

    async def test_skips_invalid_link_type(self, store, embedder, zvec):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Fact one")
        n2 = await store.create_note(peer.id, "Fact two")

        processor = DreamerProcessor(store)
        results = [
            {
                "links": [
                    {
                        "source_id": n1.id,
                        "target_id": n2.id,
                        "link_type": "invalid_type",
                        "strength": 0.5,
                    }
                ]
            }
        ]

        count = await processor.process_links(results)
        assert count == 0

    async def test_skips_missing_fields(self, store, embedder, zvec):
        processor = DreamerProcessor(store)
        results = [{"links": [{"source_id": "x"}]}]
        count = await processor.process_links(results)
        assert count == 0

    async def test_clamps_strength(self, store, embedder, zvec):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Fact one")
        n2 = await store.create_note(peer.id, "Fact two")

        processor = DreamerProcessor(store)
        results = [
            {
                "links": [
                    {
                        "source_id": n1.id,
                        "target_id": n2.id,
                        "link_type": "semantic",
                        "strength": 5.0,
                    }
                ]
            }
        ]

        count = await processor.process_links(results)
        assert count == 1
        links = await store.get_links(n1.id)
        assert links[0].strength == 1.0


async def test_a_model_cannot_create_a_replacement_or_conflict_as_a_link(store, embedder, zvec):
    peer = await store.create_peer("Alice")
    a, b = [await store.create_note(peer.id, f"Fact {n}") for n in "ab"]
    processor = DreamerProcessor(store)
    assert await processor.process_links([{"links": [
        {"source_id": a.id, "target_id": b.id, "link_type": kind}
        for kind in ("contradicts", "supersedes", "derived_from")
    ]}]) == 0


# ── DreamerOrchestrator ───────────────────────────────────────────


class TestDreamerOrchestrator:
    async def test_empty_buffer_returns_early(
        self, store, embedder, zvec, mock_gemini, mock_deriver
    ):
        peer = await store.create_peer("Alice")

        orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
        result = await orch.run_cycle(peer.id)

        assert result.notes_deduped == 0
        assert result.links_created == 0
        assert result.statements_found == 0
        assert result.contradictions_found == 0
        mock_gemini.submit_batch.assert_not_called()

    async def test_full_cycle(
        self, store, embedder, zvec, mock_gemini, mock_deriver
    ):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        n1 = await store.create_note(
            peer.id, "Alice likes hiking in the mountains",
            session_id=session.id,
        )
        n2 = await store.create_note(
            peer.id, "Alice enjoys outdoor activities and nature",
            session_id=session.id,
        )
        n3 = await store.create_note(
            peer.id, "Quantum computing is advancing rapidly",
            session_id=session.id,
        )

        # Mock Gemini to return results for each request type
        # The orchestrator sends link requests and then statement requests, one each here.
        mock_gemini.get_results.return_value = [
            # Link result
            {
                "links": [
                    {
                        "source_id": n1.id,
                        "target_id": n2.id,
                        "link_type": "semantic",
                        "strength": 0.85,
                    }
                ]
            },
            {"statements": []},
        ]

        orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
        result = await orch.run_cycle(peer.id)

        # One batch, and one that looks for limits in the notes nothing was made of
        assert [c.args[1].split("-")[0] for c in mock_gemini.submit_batch.call_args_list] == [
            "dreamer", "missed",
        ]

        assert (result.links_created, result.notes_dreamed) == (1, 3)

    async def test_batch_failure_returns_partial(
        self, store, embedder, zvec, mock_gemini, mock_deriver
    ):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Some buffered note")
        await store.create_note(peer.id, "Another buffered note")

        mock_gemini.poll_until_done.side_effect = GeminiBatchError(
            "Job failed"
        )

        orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
        result = await orch.run_cycle(peer.id)

        # Should not raise — returns partial result
        assert isinstance(result, CycleResult)
        # Gemini counts should be zero
        assert result.links_created == 0
        assert result.statements_found == 0
        assert result.contradictions_found == 0

    async def test_timeout_returns_partial(
        self, store, embedder, zvec, mock_gemini, mock_deriver
    ):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "A buffered note")

        mock_gemini.poll_until_done.side_effect = GeminiTimeoutError(
            "Polling timed out"
        )

        orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
        result = await orch.run_cycle(peer.id)

        assert isinstance(result, CycleResult)
        assert result.links_created == 0

    async def test_dedup_runs_before_batch(
        self, store, embedder, zvec, mock_gemini, mock_deriver
    ):
        """Verify dedup merges repeats before Gemini submission."""
        peer = await store.create_peer("Alice")
        # The same words twice — should be merged by dedup
        await store.create_note(peer.id, "The cat sat on the mat", importance=0.5)
        await store.create_note(peer.id, "the cat sat on the mat.", importance=0.3)
        # One different note
        await store.create_note(peer.id, "Quantum physics research", importance=0.4)

        mock_gemini.get_results.return_value = [
            {"links": []},
            {"statements": []},
        ]

        orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
        result = await orch.run_cycle(peer.id)

        # The two repeats should have been merged
        assert result.notes_deduped == 1


async def test_a_cycle_logs_its_tokens(store, embedder, zvec, mock_gemini, mock_deriver, caplog):
    peer = await store.create_peer("me")
    orch = DreamerOrchestrator(store, embedder, zvec, mock_gemini, mock_deriver)
    with caplog.at_level("INFO", logger="mnemosyne"):
        await orch.run_cycle(peer.id)
    assert "Tokens of a Dreamer cycle: none" in caplog.messages
