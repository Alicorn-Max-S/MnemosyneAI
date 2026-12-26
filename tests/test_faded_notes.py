"""Short-lived notes from long ago: found and compared, but not dreamed about."""

from datetime import UTC, datetime, timedelta

import pytest

from mnemosyne.config import DREAM_SKIP_EPHEMERAL_DAYS
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer.orchestrator import DreamerOrchestrator
from mnemosyne.models import NewNote, Note
from mnemosyne.pipeline.handlers import handle_derive
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement import create_feedback_processor, create_qvalue_tracker
from tests.fakes import FakeDreamer, FakeEmbedder, FakeZvec, extracted

OLD, NEW = DREAM_SKIP_EPHEMERAL_DAYS + 1, DREAM_SKIP_EPHEMERAL_DAYS - 1


class _World:
    """One person's memory, written through the Extractor's path."""

    def __init__(self, store: SQLiteStore, peer_id: str, session_id: str) -> None:
        self.store, self.peer_id, self.session_id = store, peer_id, session_id
        self.zvec, self.embedder = FakeZvec(), FakeEmbedder()
        self.writer = NoteWriter(store, self.embedder, self.zvec)

    async def say(
        self, text: str, days_ago: float, durability: str = "ephemeral", weight: object = 0.1,
    ) -> Note:
        """Let the Extractor make one note of a message."""
        class _Model:
            async def extract(self, source):
                return extracted(source, source.text)

            async def score(self, source, excerpts):
                return [{"durability": durability, "emotional_weight": weight} for _ in excerpts]

        at = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()
        message_id = await ingest_message(
            self.session_id, self.peer_id, "user", text, self.store, created_at=at)
        task, _ = await self.store.get_message_outcome(message_id)
        await handle_derive(task, self.store, _Model(), self.writer)
        note, = await self.store.get_notes_from_message(message_id)
        return note

    async def dream(self, model: FakeDreamer | None = None) -> FakeDreamer:
        """Run one cycle and return the model that was asked."""
        model = model or FakeDreamer()
        await DreamerOrchestrator(
            self.store, self.embedder, self.zvec, model, None, note_writer=self.writer
        ).run_cycle(self.peer_id)
        return model

    async def waits(self, note: Note) -> bool:
        """Whether a note waits for the Dreamer."""
        return (await self.store.get_note(note.id)).dreamed_at is None


@pytest.fixture
async def world(store, monkeypatch) -> _World:
    monkeypatch.setattr("mnemosyne.dreamer.relations.RELATION_SIMILARITY_FLOOR", 0.5)
    peer = await store.create_peer("me")
    return _World(store, peer.id, (await store.create_session(peer.id)).id)


@pytest.mark.parametrize(("days_ago", "durability", "waits"), [
    (OLD, "ephemeral", False), (NEW, "ephemeral", True),
    (OLD, "contextual", True), (OLD, "permanent", True), (OLD, "nonsense", True),
])
async def test_only_what_was_short_lived_and_is_old_does_not_wait(world, days_ago, durability, waits):
    note = await world.say("My flight leaves from gate nine", days_ago, durability)
    assert await world.waits(note) is waits


@pytest.mark.parametrize(("weight", "waits"), [
    (0.0, False), (0.2, False), (0.3, True), (0.8, True),
    (None, True), ("heavy", True),  # the Scorer said nothing usable
])
async def test_what_weighed_on_the_user_waits_all_the_same(world, weight, waits):
    note = await world.say("My sister was in the ER after a bee sting", OLD, weight=weight)
    assert await world.waits(note) is waits


async def test_it_costs_no_request_and_is_still_found(world):
    note = await world.say("My flight leaves from gate nine", OLD)
    model = await world.dream()
    assert model.batches == [] and await world.store.count_waiting_notes(world.peer_id) == 0
    assert await world.store.fts_search_ranked('"flight"', world.peer_id) == [note.id]
    stored = await world.store.get_note(note.id)
    assert stored.zvec_id and world.zvec.fetch([note.id]) and stored.importance > 0


async def test_a_later_note_is_still_compared_with_it(world):
    old = await world.say("My flight leaves from gate nine", OLD)
    new = await world.say("My flight leaves from gate twelve", NEW)
    model = FakeDreamer(relates=lambda a, b: "update")
    await world.dream(model)
    assert old.id in await world.store.get_replacements([old.id])
    assert not await world.waits(new)


async def test_old_repeats_are_merged_and_still_do_not_wait(world):
    first, second = await world.say("I am so tired", OLD + 5), await world.say("I am so tired", OLD)
    model = await world.dream()
    assert (await world.store.get_note(second.id)).canonical_note_id == first.id
    assert model.batches == [] and not await world.waits(first)


@pytest.mark.parametrize("same_words", [True, False])
async def test_said_again_lately_it_reaches_the_dreamer(world, same_words):
    # The older note stands for both, so it has to carry the news.
    first = await world.say("The left knee hurts", OLD)
    await world.dream()
    second = await world.say(
        "The left knee hurts" if same_words else "My left knee hurts again", NEW, "contextual")
    model = FakeDreamer(relates=lambda a, b: "same")
    await world.dream(model)
    await world.dream(model)
    assert (await world.store.get_note(second.id)).canonical_note_id == first.id
    assert model.written and not await world.waits(first)


async def test_a_retired_conclusion_gives_it_back_to_the_dreamer(world):
    faded = await world.say("My flight leaves from gate nine", OLD)
    other = await world.say("I fly to Oslo every month", OLD, "contextual")
    statement, = await world.writer.save(world.peer_id, [NewNote(
        content="The user flies often.", note_type="inference", statement_kind="fact",
        trust="agent", provenance="inferred", is_buffered=False)])
    for note in (faded, other):
        await world.store.create_link(
            statement.id, note.id, "derived_from", metadata={"quote": note.content})
    await world.store.invalidate_note(other.id)
    assert await world.waits(faded)
    model = await world.dream()
    assert any("My flight leaves from gate nine" == n["words"] for p in model.written for n in p["notes"])


async def test_what_the_user_wrote_or_corrected_always_waits(world):
    long_ago = (datetime.now(UTC) - timedelta(days=OLD)).isoformat()
    typed, = await world.writer.save(
        world.peer_id, [NewNote(content="I am tired", durability="ephemeral")], created_at=long_ago)
    assert await world.waits(typed)
    faded = await world.say("My flight leaves from gate nine", OLD)
    feedback = create_feedback_processor(
        world.store, create_qvalue_tracker(world.store), world.writer)
    fixed = await feedback.record_correction(
        world.peer_id, None, faded.id, "My flight leaves from gate ten")
    assert fixed.durability == "ephemeral" and await world.waits(fixed)
