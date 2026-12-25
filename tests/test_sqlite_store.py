"""Tests for SQLiteStore."""

import asyncio
import sqlite3
from contextlib import closing

import pytest
import aiosqlite


# ── Schema ──────────────────────────────────────────────────────────


class TestSchema:
    async def test_tables_created(self, store):
        cursor = await store._db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = {row[0] for row in await cursor.fetchall()}
        expected = {"config", "peers", "sessions", "messages", "notes", "links", "task_queue", "notes_fts", "peer_profiles", "entity_mentions", "colbert_tokens"}
        assert expected.issubset(tables)

    async def test_indexes_created(self, store):
        cursor = await store._db.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'"
        )
        indexes = {row[0] for row in await cursor.fetchall()}
        assert "idx_notes_peer_id" in indexes
        assert "idx_task_queue_status_priority" in indexes

    async def test_schema_version(self, store):
        cursor = await store._db.execute(
            "SELECT value FROM config WHERE key = 'schema_version'"
        )
        row = await cursor.fetchone()
        assert row[0] == "3"


# ── Peers ───────────────────────────────────────────────────────────


class TestPeers:
    async def test_create_and_get(self, store):
        peer = await store.create_peer("Alice")
        assert peer.name == "Alice"
        assert peer.peer_type == "user"
        assert len(peer.id) == 26

        fetched = await store.get_peer(peer.id)
        assert fetched is not None
        assert fetched.name == "Alice"

    async def test_get_not_found(self, store):
        result = await store.get_peer("nonexistent")
        assert result is None

    async def test_update(self, store):
        peer = await store.create_peer("Bob")
        updated = await store.update_peer(peer.id, name="Robert", static_profile={"bio": "dev"})
        assert updated.name == "Robert"
        assert updated.static_profile == {"bio": "dev"}
        assert updated.profile_updated_at is not None

    async def test_list(self, store):
        await store.create_peer("Alice")
        await store.create_peer("Bob")
        peers = await store.list_peers()
        assert len(peers) == 2


# ── Sessions ────────────────────────────────────────────────────────


class TestSessions:
    async def test_create_and_get(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        assert session.peer_id == peer.id
        assert session.ended_at is None

    async def test_end_session(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        ended = await store.end_session(session.id, summary="Good chat")
        assert ended.ended_at is not None
        assert ended.summary == "Good chat"

    async def test_list_sessions(self, store):
        peer = await store.create_peer("Alice")
        await store.create_session(peer.id)
        await store.create_session(peer.id)
        sessions = await store.list_sessions(peer.id)
        assert len(sessions) == 2


# ── Messages ────────────────────────────────────────────────────────


class TestMessages:
    async def test_add_and_get(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        msg = await store.add_message(session.id, peer.id, "user", "Hello")
        assert msg.content == "Hello"
        assert msg.role == "user"

        messages = await store.get_messages(session.id)
        assert len(messages) == 1

    async def test_get_order(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        await store.add_message(session.id, peer.id, "user", "First")
        await store.add_message(session.id, peer.id, "assistant", "Second")
        await store.add_message(session.id, peer.id, "user", "Third")

        messages = await store.get_messages(session.id)
        assert [m.content for m in messages] == ["First", "Second", "Third"]

    async def test_get_recent_context(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        await store.add_message(session.id, peer.id, "user", "One")
        await store.add_message(session.id, peer.id, "assistant", "Two")
        await store.add_message(session.id, peer.id, "user", "Three")

        recent = await store.get_recent_context(session.id, 2)
        assert len(recent) == 2
        assert recent[0].content == "Two"
        assert recent[1].content == "Three"


# ── Notes ───────────────────────────────────────────────────────────


class TestNotes:
    async def test_create_minimal(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "A simple note")
        assert note.content == "A simple note"
        assert note.is_buffered is True
        assert note.note_type == "observation"

    async def test_create_all_fields(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        note = await store.create_note(
            peer_id=peer.id,
            content="Detailed note",
            session_id=session.id,
            context_description="During onboarding",
            keywords=["python", "ai"],
            tags=["important"],
            note_type="inference",
            provenance="agent_prompted",
            durability="permanent",
            emotional_weight=0.9,
            importance=0.8,
            confidence=0.7,
            is_buffered=False,
        )
        assert note.keywords == ["python", "ai"]
        assert note.tags == ["important"]
        assert note.note_type == "inference"
        assert note.is_buffered is False
        assert note.importance == 0.8

    async def test_get(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Test note")
        fetched = await store.get_note(note.id)
        assert fetched is not None
        assert fetched.content == "Test note"

    async def test_get_not_found(self, store):
        result = await store.get_note("nonexistent")
        assert result is None

    async def test_update(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Original")
        updated = await store.update_note(note.id, content="Updated", importance=0.9)
        assert updated.content == "Updated"
        assert updated.importance == 0.9
        assert updated.updated_at != note.updated_at

    async def test_delete(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "To delete")
        assert await store.delete_note(note.id) is True
        assert await store.get_note(note.id) is None

    async def test_delete_not_found(self, store):
        assert await store.delete_note("nonexistent") is False

    async def test_list_with_filters(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Obs 1", note_type="observation")
        await store.create_note(peer.id, "Obs 2", note_type="observation")
        await store.create_note(peer.id, "Inf 1", note_type="inference")

        all_notes = await store.list_notes(peer.id)
        assert len(all_notes) == 3

        obs_notes = await store.list_notes(peer.id, note_type="observation")
        assert len(obs_notes) == 2

        limited = await store.list_notes(peer.id, limit=1)
        assert len(limited) == 1

    async def test_get_buffered(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Buffered", is_buffered=True)
        await store.create_note(peer.id, "Not buffered", is_buffered=False)

        buffered = await store.get_buffered_notes(peer.id)
        assert len(buffered) == 1
        assert buffered[0].content == "Buffered"


# ── Links ───────────────────────────────────────────────────────────


class TestLinks:
    async def test_create_and_get(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Note 1")
        n2 = await store.create_note(peer.id, "Note 2")
        link = await store.create_link(n1.id, n2.id, "semantic", strength=0.8)
        assert link.link_type == "semantic"
        assert link.strength == 0.8

    async def test_get_bidirectional(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Note 1")
        n2 = await store.create_note(peer.id, "Note 2")
        await store.create_link(n1.id, n2.id, "semantic")

        # Should find when querying from either side
        links_from_n1 = await store.get_links(n1.id)
        links_from_n2 = await store.get_links(n2.id)
        assert len(links_from_n1) == 1
        assert len(links_from_n2) == 1

    async def test_delete(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Note 1")
        n2 = await store.create_note(peer.id, "Note 2")
        link = await store.create_link(n1.id, n2.id, "semantic")
        assert await store.delete_link(link.id) is True
        assert await store.get_links(n1.id) == []

    async def test_unique_constraint(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Note 1")
        n2 = await store.create_note(peer.id, "Note 2")
        await store.create_link(n1.id, n2.id, "semantic")
        with pytest.raises(Exception):
            await store.create_link(n1.id, n2.id, "semantic")


# ── FTS5 ────────────────────────────────────────────────────────────


class TestFTS5:
    async def test_basic_search(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Python is a great programming language")
        results = await store.fts_search("python", peer.id)
        assert len(results) == 1
        note, score = results[0]
        assert "Python" in note.content
        assert score > 0

    async def test_peer_filter(self, store):
        p1 = await store.create_peer("Alice")
        p2 = await store.create_peer("Bob")
        await store.create_note(p1.id, "Python programming")
        await store.create_note(p2.id, "Python scripting")

        results = await store.fts_search("python", p1.id)
        assert len(results) == 1
        assert results[0][0].peer_id == p1.id

    async def test_trigger_insert_searchable(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Unique quantum computing topic")
        results = await store.fts_search("quantum", peer.id)
        assert len(results) == 1

    async def test_trigger_delete_gone(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Temporary quantum data")
        results = await store.fts_search("quantum", peer.id)
        assert len(results) == 1

        await store.delete_note(note.id)
        results = await store.fts_search("quantum", peer.id)
        assert len(results) == 0

    async def test_trigger_update_reflects(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Original quantum content")
        await store.update_note(note.id, content="Updated blockchain content")

        # Old content gone
        results = await store.fts_search("quantum", peer.id)
        assert len(results) == 0

        # New content found
        results = await store.fts_search("blockchain", peer.id)
        assert len(results) == 1

    async def test_no_results(self, store):
        peer = await store.create_peer("Alice")
        await store.create_note(peer.id, "Something else entirely")
        results = await store.fts_search("nonexistentterm", peer.id)
        assert len(results) == 0


# ── Task Queue ──────────────────────────────────────────────────────


class TestTaskQueue:
    async def test_enqueue(self, store):
        task = await store.enqueue_task("embed", payload={"note_id": "n1"}, priority=5)
        assert task.task_type == "embed"
        assert task.payload == {"note_id": "n1"}
        assert task.status == "pending"
        assert task.priority == 5

    async def test_dequeue(self, store):
        await store.enqueue_task("embed", payload={"note_id": "n1"})
        task = await store.dequeue_task("embed")
        assert task is not None
        assert task.status == "processing"
        assert task.attempts == 1
        assert task.started_at is not None

    async def test_dequeue_empty(self, store):
        result = await store.dequeue_task("embed")
        assert result is None

    async def test_dequeue_priority_order(self, store):
        await store.enqueue_task("embed", payload={"id": "low"}, priority=1)
        await store.enqueue_task("embed", payload={"id": "high"}, priority=10)
        await store.enqueue_task("embed", payload={"id": "mid"}, priority=5)

        task = await store.dequeue_task("embed")
        assert task.payload == {"id": "high"}

    async def test_complete(self, store):
        await store.enqueue_task("embed")
        task = await store.dequeue_task("embed")
        completed = await store.complete_task(task.id)
        assert completed.status == "completed"
        assert completed.completed_at is not None

    async def test_fail_retryable(self, store):
        await store.enqueue_task("embed", max_attempts=3)
        task = await store.dequeue_task("embed")
        assert task.attempts == 1
        failed = await store.fail_task(task.id, "Something went wrong")
        assert failed.status == "pending"
        assert failed.error == "Something went wrong"
        assert failed.completed_at is None

    async def test_dead_letter(self, store):
        await store.enqueue_task("embed", max_attempts=2)
        # First attempt: dequeue (attempts=1) then fail -> retryable
        task = await store.dequeue_task("embed")
        assert task.attempts == 1
        result = await store.fail_task(task.id, "error 1")
        assert result.status == "pending"

        # Second attempt: dequeue (attempts=2) then fail -> dead_letter
        task = await store.dequeue_task("embed")
        assert task.attempts == 2
        result = await store.fail_task(task.id, "error 2")
        assert result.status == "dead_letter"
        assert result.error == "error 2"
        assert result.completed_at is not None


# ── Entity Mentions ────────────────────────────────────────────────


class TestEntityMentions:
    async def test_add_and_get(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Met with Bob today")
        mention = await store.add_entity_mention(
            note.id, peer.id, "Bob", "person", "Met with Bob today"
        )
        assert mention["entity_name"] == "Bob"
        assert mention["entity_type"] == "person"
        assert mention["note_id"] == note.id

        mentions = await store.get_entity_mentions(peer.id, "Bob")
        assert len(mentions) == 1
        assert mentions[0]["mention_context"] == "Met with Bob today"

    async def test_get_entities_for_peer(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Bob is a developer")
        n2 = await store.create_note(peer.id, "Acme Corp is great")
        await store.add_entity_mention(n1.id, peer.id, "Bob", "person")
        await store.add_entity_mention(n2.id, peer.id, "Acme Corp", "organization")

        entities = await store.get_entities_for_peer(peer.id)
        assert len(entities) == 2
        names = {e["entity_name"] for e in entities}
        assert names == {"Bob", "Acme Corp"}

    async def test_peer_isolation(self, store):
        p1 = await store.create_peer("Alice")
        p2 = await store.create_peer("Bob")
        n1 = await store.create_note(p1.id, "Entity X")
        n2 = await store.create_note(p2.id, "Entity X")
        await store.add_entity_mention(n1.id, p1.id, "Entity X", "other")
        await store.add_entity_mention(n2.id, p2.id, "Entity X", "other")

        mentions_p1 = await store.get_entity_mentions(p1.id, "Entity X")
        mentions_p2 = await store.get_entity_mentions(p2.id, "Entity X")
        assert len(mentions_p1) == 1
        assert len(mentions_p2) == 1
        assert mentions_p1[0]["peer_id"] == p1.id
        assert mentions_p2[0]["peer_id"] == p2.id


# ── ColBERT Tokens ─────────────────────────────────────────────────


class TestColbertTokens:
    async def test_store_and_get_roundtrip(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Test note")
        blob = b"\x00\x01\x02\x03" * 96
        await store.store_colbert_tokens(note.id, blob, 4)

        result = await store.get_colbert_tokens([note.id])
        assert note.id in result
        assert result[note.id] == blob

    async def test_missing_ids_omitted(self, store):
        result = await store.get_colbert_tokens(["nonexistent_id"])
        assert result == {}

    async def test_empty_list(self, store):
        result = await store.get_colbert_tokens([])
        assert result == {}

    async def test_replace_on_duplicate(self, store):
        peer = await store.create_peer("Alice")
        note = await store.create_note(peer.id, "Test note")
        blob1 = b"\x00" * 384
        blob2 = b"\xff" * 384
        await store.store_colbert_tokens(note.id, blob1, 4)
        await store.store_colbert_tokens(note.id, blob2, 8)

        result = await store.get_colbert_tokens([note.id])
        assert result[note.id] == blob2

    async def test_batch_get_multiple(self, store):
        peer = await store.create_peer("Alice")
        n1 = await store.create_note(peer.id, "Note 1")
        n2 = await store.create_note(peer.id, "Note 2")
        blob1 = b"\x01" * 100
        blob2 = b"\x02" * 200
        await store.store_colbert_tokens(n1.id, blob1, 2)
        await store.store_colbert_tokens(n2.id, blob2, 3)

        result = await store.get_colbert_tokens([n1.id, n2.id])
        assert len(result) == 2
        assert result[n1.id] == blob1
        assert result[n2.id] == blob2


# ── Merge Notes ────────────────────────────────────────────────────


class TestMergeNotes:
    async def test_canonical_note_id_set_on_merged(self, store):
        peer = await store.create_peer("Alice")
        canonical = await store.create_note(peer.id, "Canonical", importance=0.9)
        merged1 = await store.create_note(peer.id, "Dup 1", importance=0.3)
        merged2 = await store.create_note(peer.id, "Dup 2", importance=0.2)

        await store.merge_notes(canonical.id, [merged1.id, merged2.id])

        m1 = await store.get_note(merged1.id)
        m2 = await store.get_note(merged2.id)
        assert m1.canonical_note_id == canonical.id
        assert m2.canonical_note_id == canonical.id

    async def test_is_buffered_cleared_on_all(self, store):
        peer = await store.create_peer("Alice")
        canonical = await store.create_note(peer.id, "Canonical", is_buffered=True)
        merged = await store.create_note(peer.id, "Dup", is_buffered=True)

        await store.merge_notes(canonical.id, [merged.id])

        c = await store.get_note(canonical.id)
        m = await store.get_note(merged.id)
        assert c.is_buffered is False
        assert m.is_buffered is False

    async def test_evidence_count_summed(self, store):
        peer = await store.create_peer("Alice")
        canonical = await store.create_note(peer.id, "Canonical")  # evidence_count=1
        merged1 = await store.create_note(peer.id, "Dup 1")  # evidence_count=1
        merged2 = await store.create_note(peer.id, "Dup 2")  # evidence_count=1

        await store.merge_notes(canonical.id, [merged1.id, merged2.id])

        c = await store.get_note(canonical.id)
        assert c.evidence_count == 3  # 1 (original) + 1 + 1 (merged)

    async def test_canonical_has_no_canonical_note_id(self, store):
        peer = await store.create_peer("Alice")
        canonical = await store.create_note(peer.id, "Canonical")
        merged = await store.create_note(peer.id, "Dup")

        await store.merge_notes(canonical.id, [merged.id])

        c = await store.get_note(canonical.id)
        assert c.canonical_note_id is None


# ── Count Occasions ───────────────────────────────────────────


class TestCountOccasions:
    async def test_counts_distinct_sessions(self, store):
        peer = await store.create_peer("Alice")
        s1 = await store.create_session(peer.id)
        s2 = await store.create_session(peer.id)
        n1 = await store.create_note(peer.id, "Note 1", session_id=s1.id)
        n2 = await store.create_note(peer.id, "Note 2", session_id=s1.id)
        n3 = await store.create_note(peer.id, "Note 3", session_id=s2.id)

        count = await store.count_occasions([n1.id, n2.id, n3.id])
        assert count == 2

    async def test_null_sessions_excluded(self, store):
        peer = await store.create_peer("Alice")
        s1 = await store.create_session(peer.id)
        n1 = await store.create_note(peer.id, "With session", session_id=s1.id)
        n2 = await store.create_note(peer.id, "No session")  # session_id=None

        count = await store.count_occasions([n1.id, n2.id])
        assert count == 1

    async def test_empty_list_returns_zero(self, store):
        count = await store.count_occasions([])
        assert count == 0

    async def test_one_long_session_counts_once_per_day(self, store):
        peer = await store.create_peer("Alice")
        session = await store.create_session(peer.id)
        ids = []
        for day in ("2026-01-01T08", "2026-01-01T23", "2026-01-02T08", "2026-01-09T08"):
            note = await store.create_note(peer.id, "again", session_id=session.id)
            await store.update_note(note.id, created_at=f"{day}:00:00.000Z")
            ids.append(note.id)
        assert await store.count_occasions(ids) == 3

        await store.merge_notes(ids[0], ids[1:])
        assert await store.count_occasions(ids[:1]) == 3


# ── Transactions ────────────────────────────────────────────────────


class TestTransactions:
    async def _names(self, store, tmp_path) -> list[str]:
        """Return the peers another connection sees, which are the saved ones."""
        with closing(sqlite3.connect(tmp_path / "test.db")) as other:
            return [r[0] for r in other.execute("SELECT name FROM peers ORDER BY name")]

    async def test_commits_the_whole_block(self, store, tmp_path):
        async with store.transaction():
            await store.create_peer("a")
            assert await self._names(store, tmp_path) == []
            await store.create_peer("b")
        assert await self._names(store, tmp_path) == ["a", "b"]

    async def test_an_exception_undoes_the_whole_block(self, store, tmp_path):
        with pytest.raises(RuntimeError):
            async with store.transaction():
                await store.create_peer("a")
                raise RuntimeError
        await store.create_peer("b")
        assert await self._names(store, tmp_path) == ["b"]

    async def test_another_tasks_write_does_not_save_an_unfinished_block(
        self, store, tmp_path
    ):
        written, finish = asyncio.Event(), asyncio.Event()

        async def _fails_halfway() -> None:
            async with store.transaction():
                await store.create_peer("half")
                written.set()
                await finish.wait()
                raise RuntimeError

        failing = asyncio.create_task(_fails_halfway())
        await written.wait()
        other = asyncio.create_task(store.create_peer("other"))
        await asyncio.sleep(0.05)
        assert not other.done()  # it waits for its turn
        finish.set()
        with pytest.raises(RuntimeError):
            await failing
        await other
        assert await self._names(store, tmp_path) == ["other"]

    async def test_a_cancelled_task_rolls_back_and_frees_the_lock(self, store, tmp_path):
        written = asyncio.Event()

        async def _hangs() -> None:
            async with store.transaction():
                await store.create_peer("half")
                written.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(_hangs())
        await written.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(store.create_peer("next"), timeout=5)
        assert await self._names(store, tmp_path) == ["next"]

    async def test_cancelling_at_any_point_leaves_nothing_open(self, store):
        for steps in range(12):
            task = asyncio.create_task(store.create_peer(f"p{steps}"))
            for _ in range(steps):
                await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(store.create_peer("next"), timeout=5)
            assert not store._db.in_transaction

    async def test_a_caught_inner_failure_undoes_only_the_inner_block(self, store, tmp_path):
        async with store.transaction():
            await store.create_peer("outer")
            with pytest.raises(RuntimeError):
                async with store.transaction():
                    await store.create_peer("inner")
                    raise RuntimeError
        assert await self._names(store, tmp_path) == ["outer"]

    async def test_many_tasks_writing_at_once(self, store):
        peer = await store.create_peer("Alice")
        await asyncio.gather(*(store.create_note(peer.id, f"note {i}") for i in range(50)))
        assert await store.count_notes(peer.id) == 50


# ── Deleting and invalidating ───────────────────────────────────────


async def _inference(store, peer_id: str, evidence: list[str]) -> str:
    """Store an inference that rests on the given notes and return its ID."""
    note = await store.create_note(
        peer_id, "The user likes quiet places", note_type="inference",
        provenance="inferred", is_buffered=False,
    )
    for note_id in evidence:
        await store.create_link(note.id, note_id, "derived_from")
    return note.id


class TestDeleteNote:
    async def test_takes_everything_that_points_at_it(self, store):
        peer = await store.create_peer("Alice")
        note, other = [await store.create_note(peer.id, t) for t in ("gone", "stays")]
        await store.create_link(note.id, other.id, "semantic")
        await store.create_link(other.id, note.id, "causal")
        await store.store_colbert_tokens(note.id, b"0000", 1)
        await store.add_entity_mention(note.id, peer.id, "porto")
        await store.update_note(other.id, correction_of=note.id, invalidated_by=note.id)

        assert await store.delete_note(note.id) is True

        assert await store.get_links(other.id) == []
        assert await store.get_colbert_tokens([note.id]) == {}
        assert await store.get_entity_mentions(peer.id, "porto") == []
        other = await store.get_note(other.id)
        assert (other.correction_of, other.invalidated_by) == (None, None)

    async def test_returns_merged_copies_to_dedup(self, store):
        peer = await store.create_peer("Alice")
        ids = [(await store.create_note(peer.id, "same")).id for _ in range(3)]
        await store.merge_notes(ids[0], ids[1:])
        await store.delete_note(ids[0])
        assert [n.id for n in await store.get_buffered_notes(peer.id)] == ids[1:]

    async def test_retires_what_was_drawn_from_it(self, store):
        peer = await store.create_peer("Alice")
        gone, stays = [(await store.create_note(peer.id, t)).id for t in ("gone", "stays")]
        inference = await _inference(store, peer.id, [gone, stays])
        await store.mark_notes_dreamed([gone, stays])
        await store.delete_note(gone)
        assert (await store.get_note(inference)).is_invalidated
        assert (await store.get_note(stays)).dreamed_at is None


class TestInvalidateNote:
    @pytest.mark.parametrize("corrected", [0, 1])
    async def test_covers_the_whole_cluster(self, store, corrected):
        peer = await store.create_peer("Alice")
        ids = [(await store.create_note(peer.id, "same")).id for _ in range(3)]
        await store.merge_notes(ids[0], ids[1:])
        await store.invalidate_note(ids[corrected], invalidated_by="new")
        notes = [await store.get_note(i) for i in ids]
        assert [(n.is_invalidated, n.invalidated_by) for n in notes] == [(True, "new")] * 3

    async def test_retires_inferences_and_wakes_the_remaining_evidence(self, store):
        peer = await store.create_peer("Alice")
        wrong, right, copy, apart = [
            (await store.create_note(peer.id, t)).id
            for t in ("wrong", "right", "right", "apart")
        ]
        await store.merge_notes(right, [copy])
        first = await _inference(store, peer.id, [wrong, copy])
        second = await _inference(store, peer.id, [first])
        unrelated = await _inference(store, peer.id, [apart])
        await store.mark_notes_dreamed([wrong, right, apart])

        await store.invalidate_note(wrong)

        assert (await store.get_note(first)).is_invalidated
        assert (await store.get_note(second)).is_invalidated
        assert not (await store.get_note(unrelated)).is_invalidated
        assert (await store.get_note(right)).dreamed_at is None
        assert (await store.get_note(apart)).dreamed_at is not None

    async def test_a_derived_link_between_ordinary_notes_retires_nothing(self, store):
        """The link prompt lets a model put one between two things the user said."""
        peer = await store.create_peer("Alice")
        old = await store.create_note(peer.id, "I live in Berlin")
        said = await store.create_note(peer.id, "My flat in Berlin has a balcony")
        await store.create_link(said.id, old.id, "derived_from")
        await store.invalidate_note(old.id)
        assert not (await store.get_note(said.id)).is_invalidated

    async def test_no_search_count_or_listing_returns_it(self, store):
        peer = await store.create_peer("Alice")
        seed = await store.create_note(peer.id, "seed", is_buffered=False)
        wrong = await store.create_note(peer.id, "wrong quantum", durability="permanent")
        await store.create_link(seed.id, wrong.id, "semantic")
        await store.invalidate_note(wrong.id)

        assert await store.fts_search("quantum", peer.id) == []
        assert await store.fts_search_ranked("quantum", peer.id) == []
        assert await store.get_permanent_notes(peer.id) == []
        assert await store.get_linked_notes([seed.id]) == []
        assert await store.get_qvalues(peer.id) == {seed.id: 0.0}
        assert [n.id for n in await store.get_notes_by_qvalue(peer.id)] == [seed.id]
        assert await store.count_notes(peer.id) == 1

    async def test_merged_notes_are_not_counted(self, store):
        peer = await store.create_peer("Alice")
        ids = [(await store.create_note(peer.id, "same")).id for _ in range(3)]
        await store.merge_notes(ids[0], ids[1:])
        assert await store.count_notes(peer.id) == 1


# ── Interrupted tasks ───────────────────────────────────────────────


class TestRecovery:
    async def test_interrupted_tasks_go_back(self, store):
        for attempts in (1, 2):
            await store.enqueue_task("embed", {"n": attempts}, max_attempts=attempts)
        for _ in range(2):
            await store.dequeue_task("embed")
        waiting = await store.enqueue_task("other")
        assert await store.recover_tasks() == 2
        assert (await store.dequeue_task("embed")).payload == {"n": 2}
        assert [t.payload for t in await store.list_dead_letter_tasks()] == [{"n": 1}]
        assert (await store.dequeue_task("other")).id == waiting.id


# ── When things were said ───────────────────────────────────────────


class TestTimes:
    async def test_sessions_messages_and_notes_take_a_time(self, store):
        peer = await store.create_peer("Ann")
        session = await store.create_session(peer.id, created_at="2020-01-01")
        message = await store.add_message(
            session.id, peer.id, "user", "hi", created_at="2020-01-01T10:00:00.123456+02:00"
        )
        note = await store.create_note(peer.id, "hi", created_at="2020-01-02T00:00:00Z")
        assert session.started_at == "2020-01-01T00:00:00.000Z"
        assert message.created_at == "2020-01-01T08:00:00.123Z"
        assert note.created_at == "2020-01-02T00:00:00.000Z"
        now = await store.add_message(session.id, peer.id, "assistant", "hello")
        assert len(now.created_at) == len(message.created_at) and now.created_at > "2026"
        assert (message.trust, now.trust) == ("user", "agent")
        with pytest.raises(ValueError):
            await store.create_note(peer.id, "x", created_at="yesterday")
        assert len(await store.list_notes(peer.id)) == 1
