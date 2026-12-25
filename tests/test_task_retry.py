"""Regression tests: a failed LLM call must never lose a message."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import httpx
import pytest

from mnemosyne.config import DERIVE_MAX_ATTEMPTS, TASK_RETRY_DELAYS
from mnemosyne.pipeline import create_worker, ingest_message
from mnemosyne.pipeline.deriver import Deriver, DeriverAPIError, DeriverParseError
from mnemosyne.pipeline.extraction import Excerpt, Extraction, Source
from tests.fakes import FakeEmbedder, FakeZvec


def _reply(content: object, finish_reason: str = "stop") -> httpx.Response:
    """Build a chat completion response with the given message content."""
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}]
    })


EXTRACTED = _reply('{"notes": [{"n": 1, "quote": "I live in Munich"}]}')
SCORED = _reply('{"labels": [{"n": 1, "emotional_weight": 0.5}]}')


SOURCE = Source("hello", datetime(2026, 12, 25, tzinfo=UTC))


@pytest.fixture
def deriver(monkeypatch) -> Deriver:
    """A Deriver that does not wait between its own retries."""
    monkeypatch.setattr("mnemosyne.pipeline.deriver.asyncio.sleep", AsyncMock())
    return Deriver(api_key="bad-key", base_url="https://test.example.com/v1")


async def _ingest(store, deriver: Deriver):
    """Ingest one user message and return its peer and a worker."""
    peer = await store.create_peer("Max")
    session = await store.create_session(peer.id)
    await ingest_message(session.id, peer.id, "user", "I live in Munich", db=store)
    return peer, create_worker(store, deriver, FakeEmbedder(), FakeZvec())


async def _only_task(store) -> dict:
    """Return the single derive task."""
    cursor = await store._db.execute("SELECT * FROM task_queue WHERE task_type = 'derive'")
    rows = await cursor.fetchall()
    assert len(rows) == 1
    return dict(rows[0])


async def _skip_retry_delay(store) -> None:
    """Make waiting tasks due now."""
    await store._db.execute("UPDATE task_queue SET next_attempt_at = NULL")
    await store._db.commit()


class TestFailedCallsAreRetried:
    async def test_bad_key_keeps_the_message_and_a_fixed_key_recovers_it(self, store, deriver):
        deriver._client.post = AsyncMock(return_value=httpx.Response(401, json={}))
        peer, worker = await _ingest(store, deriver)
        await worker.run_once()

        task = await _only_task(store)
        assert task["status"] == "pending"
        assert "401" in task["error"]
        assert await store.list_notes(peer.id) == []

        assert task["attempts"] == 0
        deriver._client.post = AsyncMock(side_effect=[EXTRACTED, SCORED])
        worker.update(worker.handler_map, 1)
        await worker.run_once()
        assert (await _only_task(store))["status"] == "completed"
        notes = await store.list_notes(peer.id)
        assert [n.content for n in notes] == ["I live in Munich"]
        assert notes[0].importance > 0

    async def test_failed_scoring_is_retried_without_storing_anything(self, store, deriver):
        deriver._client.post = AsyncMock(side_effect=[EXTRACTED, httpx.Response(403, json={})])
        peer, worker = await _ingest(store, deriver)
        await worker.run_once()
        assert (await _only_task(store))["status"] == "pending"
        assert await store.list_notes(peer.id) == []

    async def test_retry_waits(self, store, deriver):
        deriver._client.post = AsyncMock(return_value=httpx.Response(500, json={}))
        _, worker = await _ingest(store, deriver)
        assert await worker.run_once() is True
        assert await worker.run_once() is False  # still waiting
        assert (await _only_task(store))["next_attempt_at"] is not None

    async def test_exhausted_message_can_be_requeued(self, store, deriver):
        deriver._client.post = AsyncMock(return_value=httpx.Response(500, json={}))
        peer, worker = await _ingest(store, deriver)
        for _ in range(DERIVE_MAX_ATTEMPTS):
            assert await worker.run_once() is True
            await _skip_retry_delay(store)
        assert await worker.run_once() is False
        assert len(await store.list_dead_letter_tasks("derive")) == 1

        assert await store.requeue_dead_letter_tasks("derive") == 1
        deriver._client.post = AsyncMock(side_effect=[EXTRACTED, SCORED])
        assert await worker.run_once() is True
        assert len(await store.list_notes(peer.id)) == 1

    def test_every_attempt_but_the_last_has_a_delay(self):
        assert len(TASK_RETRY_DELAYS) == DERIVE_MAX_ATTEMPTS - 1


class TestDeriverErrors:
    @pytest.mark.parametrize("content", [
        "not json {{", None, "[]", '{"facts": []}', '{"notes": null}', '{"notes": [{"txt": "x"}]}',
    ])
    async def test_unusable_extraction_raises(self, deriver, content):
        deriver._client.post = AsyncMock(return_value=_reply(content))
        with pytest.raises(DeriverParseError):
            await deriver.extract(SOURCE)

    async def test_scoring_none_of_the_notes_raises(self, deriver):
        deriver._client.post = AsyncMock(return_value=_reply('{"labels": []}'))
        with pytest.raises(DeriverParseError):
            await deriver.score(SOURCE, [Excerpt(0, 5, (0, 5))])

    async def test_truncated_reply_raises(self, deriver):
        deriver._client.post = AsyncMock(return_value=_reply('{"notes": []}', "length"))
        with pytest.raises(DeriverParseError):
            await deriver.extract(SOURCE)

    async def test_api_error_raises(self, deriver):
        deriver._client.post = AsyncMock(return_value=httpx.Response(401, json={}))
        with pytest.raises(DeriverAPIError, match="401"):
            await deriver.extract(SOURCE)

    async def test_no_facts_is_not_an_error(self, deriver):
        deriver._client.post = AsyncMock(return_value=_reply('{"notes": []}'))
        assert await deriver.extract(SOURCE) == Extraction()

    async def test_malformed_metadata_does_not_fail_the_write(self, store, deriver):
        scored = _reply(
            '{"labels": [{"n": 1, "emotional_weight": "high", '
            '"provenance": ["organic"], "durability": "forever", "keywords": "city", '
            '"tags": [1, "home"], "when": {}}]}'
        )
        deriver._client.post = AsyncMock(side_effect=[EXTRACTED, scored])
        peer, worker = await _ingest(store, deriver)
        await worker.run_once()
        (note,) = await store.list_notes(peer.id)
        assert (note.emotional_weight, note.provenance, note.durability) == (
            0.5, "organic", "contextual"
        )
        assert (note.keywords, note.tags, note.context_description) == ([], ["home"], None)
