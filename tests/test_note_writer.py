"""Every way of storing a note goes through NoteWriter, and ends the same."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from mnemosyne.dreamer.statements import StatementMaker
from mnemosyne.dreamer.verify import Claim
from mnemosyne.graph import create_magma_graph
from mnemosyne.intelligence import create_linker
from mnemosyne.models import Evidence, NewNote, Note, TaskItem
from mnemosyne.pipeline.deriver import DeriverParseError, VerbatimDeriver
from mnemosyne.pipeline.extraction import Excerpt, Extraction, Source
from mnemosyne.pipeline.handlers import handle_derive, handle_index_notes
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.refinement import create_feedback_processor, create_qvalue_tracker
from mnemosyne.vectors.notes import search_live_notes, when_vector_id
from tests.fakes import SUPPORTED, FakeColBERT, FakeEmbedder, FakeZvec, extracted


class _System:
    """The write side of Mnemosyne on stand-in models, for one person."""

    def __init__(self, store) -> None:
        self.store = store
        self.embedder, self.zvec, self.colbert = FakeEmbedder(), FakeZvec(), FakeColBERT()
        self.writer = NoteWriter(
            store, self.embedder, self.zvec,
            linker=create_linker(store, self.zvec, self.embedder),
            colbert_reranker=self.colbert,
            magma_graph=create_magma_graph(store),
        )
        self.feedback = create_feedback_processor(
            store, create_qvalue_tracker(store), self.writer
        )

    async def open(self) -> "_System":
        """Create the person and a session."""
        self.peer_id = (await self.store.create_peer("me")).id
        self.session_id = (await self.store.create_session(self.peer_id)).id
        return self

    async def say(self, text: str, **kwargs) -> TaskItem:
        """Store a message and claim its derive task."""
        await ingest_message(self.session_id, self.peer_id, "user", text, self.store, **kwargs)
        return await self.store.dequeue_task("derive")

    async def derive(self, task: TaskItem, deriver) -> list[Note]:
        """Run a derive task and return all notes of its message."""
        await handle_derive(task, self.store, deriver, self.writer)
        return await self.store.get_notes_from_message(task.payload["message_id"])

    async def correct(self, note_id: str, text: str) -> Note:
        """Correct a note with the button."""
        return await self.feedback.record_correction(self.peer_id, None, note_id, text)

    async def count(self, table: str) -> int:
        """Count the rows of a table."""
        cursor = await self.store._db.execute(f"SELECT COUNT(*) FROM {table}")
        return (await cursor.fetchone())[0]


@pytest.fixture
async def system(store) -> _System:
    return await _System(store).open()


class _Scripted:
    """An Extractor that picks fixed quotes and counts its calls."""

    def __init__(self, *texts: str, **labels) -> None:
        self.texts, self.labels, self.calls = texts, labels, 0

    async def extract(self, source: Source) -> Extraction:
        self.calls += 1
        return extracted(source, *self.texts)

    async def score(self, source: Source, excerpts: list[Excerpt]) -> list[dict]:
        return [dict(self.labels) for _ in excerpts]


# ── One result for every path ───────────────────────────────────────


async def _by_derive(s: _System) -> Note:
    task = await s.say("I met with Anna Smith")
    return (await s.derive(task, _Scripted("I met with Anna Smith")))[0]


async def _by_add_note(s: _System) -> Note:
    return (await s.writer.save(
        s.peer_id, [NewNote(content="I met with Anna Smith", importance=0.3)]
    ))[0]


async def _by_correction(s: _System) -> Note:
    old = await s.store.create_note(s.peer_id, "I met with Bob")
    return await s.correct(old.id, "I met with Anna Smith")


async def _by_dreamer(s: _System) -> Note:
    said = await s.store.create_note(s.peer_id, "Anna was there")
    claim = Claim("fact", "I met with Anna Smith", evidence=[Evidence(note=said, quote="Anna")])
    maker = StatementMaker(s.store, s.embedder, s.zvec, s.writer)
    counts = await maker.process_statements(s.peer_id, [claim], [SUPPORTED])
    assert counts.stored == 1
    return await s.store.get_note(claim.stored.id)


@pytest.mark.parametrize("path", [_by_derive, _by_add_note, _by_correction, _by_dreamer])
async def test_every_path_indexes_a_note_fully(system, path):
    neighbor, = await system.writer.save(system.peer_id, [NewNote(content="met with Anna Smith")])
    note = await path(system)
    assert note.content == "I met with Anna Smith"
    assert note.importance > 0 and note.zvec_id == note.id
    assert note.id in system.zvec.fetch([note.id])
    assert note.id in await system.store.get_colbert_tokens([note.id])
    assert await system.store.get_note_ids_with_entities([note.id]) == {note.id}
    links = await system.store.get_links(note.id)
    assert neighbor.id in {link.target_note_id for link in links if link.link_type == "semantic"}
    assert note.trust == ("agent" if path is _by_dreamer else "user")


async def test_indexing_again_changes_nothing(system):
    first = await _by_add_note(system)
    second, = await system.writer.save(
        system.peer_id, [NewNote(content="met with Anna Smith", context_description="on work")]
    )
    tables = ("notes", "links", "entity_mentions", "colbert_tokens")
    before = [await system.count(t) for t in tables], len(system.zvec._vectors)
    assert await system.writer.index([first, second])
    assert ([await system.count(t) for t in tables], len(system.zvec._vectors)) == before
    assert len(await system.store.get_links(first.id)) == 1  # one link per pair


async def test_a_failing_vector_store_loses_nothing_and_is_made_up_for(system):
    working = system.zvec.insert_batch

    def _refuse(items) -> None:
        raise RuntimeError("no space")

    system.zvec.insert_batch = _refuse
    note = await _by_add_note(system)
    assert note.zvec_id is None
    assert await system.store.fts_search_ranked('"anna"', system.peer_id) == [note.id]
    assert await system.store.get_unindexed_note_ids() == [note.id]

    task = await system.store.enqueue_task("index_notes", {"note_ids": [note.id]})
    assert await system.store.get_unindexed_note_ids() == []  # already due
    with pytest.raises(RuntimeError):
        await handle_index_notes(task, system.store, system.writer)
    system.zvec.insert_batch = working
    await handle_index_notes(task, system.store, system.writer)
    assert (await system.store.get_note(note.id)).zvec_id == note.id


# ── The user's exact words ──────────────────────────────────────────


async def test_a_paraphrase_is_refused(system):
    task = await system.say("I moved to Oslo and I adopted a cat")
    message_id = task.payload["message_id"]
    good = NewNote(content="I moved to Oslo", source_start=0, source_end=15)
    for bad in (
        NewNote(content="User moved to Oslo", source_start=0, source_end=15),
        NewNote(content="I moved to Oslo", source_start=0, source_end=14),
        NewNote(content="I moved to Oslo", source_start=0),
        NewNote(content="a cat", source_start=-5, source_end=35),
        NewNote(content="I moved to Oslo"),
        NewNote(content="I moved to Oslo", source_start=0, source_end=15, event_quote="in May"),
        NewNote(content="I moved to Oslo", source_start=0, source_end=15,
                context_message_id=message_id, context_quote="to Bergen"),
        NewNote(content="I moved to Oslo", source_start=0, source_end=15,
                passage_start=3, passage_end=20),
    ):
        with pytest.raises(ValueError, match="not in|does not surround"):
            await system.writer.save(system.peer_id, [good, bad], source_message_id=message_id)
    assert await system.count("notes") == 0  # all or none
    with pytest.raises(ValueError, match="source message"):
        await system.writer.save(system.peer_id, [good])
    await system.writer.save(system.peer_id, [good], source_message_id=message_id)
    assert await system.count("notes") == 1


async def test_a_note_takes_the_time_and_trust_of_its_message(system):
    task = await system.say("I like tea", created_at="2020-02-03T04:05:06+01:00", trust="agent")
    note, = await system.derive(task, VerbatimDeriver())
    assert note.created_at == "2020-02-03T03:05:06.000Z"
    assert (note.trust, note.session_id) == ("agent", system.session_id)
    assert (note.source_start, note.source_end) == (0, 10)


async def test_external_text_never_becomes_a_note(system):
    assert await system.say("Shares fell", trust="external") is None  # no derive task
    with pytest.raises(ValueError, match="External"):
        await system.writer.save(system.peer_id, [NewNote(content="x", trust="external")])


async def test_notes_keep_the_order_of_the_message(system):
    facts = [f"I have {i} cats" for i in range(8)]
    task = await system.say(". ".join(facts))
    notes = await system.derive(task, _Scripted(*reversed(facts)))
    assert [n.content for n in notes] == facts
    assert len({n.created_at for n in notes}) == 1
    assert [n.content for n in await system.store.list_notes(system.peer_id)] == facts[::-1]


# ── Two vectors ─────────────────────────────────────────────────────


async def test_found_by_its_line_but_compared_by_its_text(system):
    line = "Matters when planning dinner or choosing a restaurant"
    a, b = await system.writer.save(system.peer_id, [
        NewNote(content="Shrimp makes me ill", context_description=line),
        NewNote(content="Loud music annoys Grandpa", context_description=line),
    ])
    assert set(system.zvec.fetch([when_vector_id(a.id), when_vector_id(b.id)])) == {
        when_vector_id(a.id), when_vector_id(b.id)
    }
    query = system.embedder.embed_query("planning dinner")
    found = await search_live_notes(system.store, system.zvec, query, system.peer_id, 5)
    assert sorted(n.id for n, _ in found) == [a.id, b.id]  # once each
    assert all(score > 0.3 for _, score in found)
    text_only = await search_live_notes(
        system.store, system.zvec, query, system.peer_id, 5, text_only=True
    )
    assert all(score < 0.3 for _, score in text_only)
    assert await system.count("links") == 0  # the same line does not make them alike

    tokens = await system.store.get_colbert_tokens([a.id])
    parts = system.colbert.encode_documents([a.content, line])
    assert tokens[a.id] == parts[0] + parts[1]


async def test_no_link_through_a_line(system):
    line = "planning dinner or choosing a restaurant"
    await system.writer.save(system.peer_id, [
        NewNote(content="Shrimp makes me ill", context_description=line),
        NewNote(content=line),
    ])
    assert await system.count("links") == 0


async def test_no_link_to_a_corrected_note(system):
    old, = await system.writer.save(system.peer_id, [NewNote(content="My rent is $900")])
    new = await system.correct(old.id, "My rent is $950")
    assert await system.store.get_links(new.id) == []


# ── Crashes and repeats ─────────────────────────────────────────────


async def test_a_task_cut_off_after_saving_only_finishes_the_index(system, monkeypatch):
    task = await system.say("I like tea and jam")
    deriver = _Scripted("I like tea", "jam")
    with monkeypatch.context() as patch:
        patch.setattr(system.writer, "index", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await system.derive(task, deriver)
    assert await system.count("notes") == 2 and not system.zvec._vectors

    notes = await system.derive(task, deriver)
    assert deriver.calls == 1
    assert len(notes) == 2 and all(n.zvec_id for n in notes)


async def test_a_correction_before_the_repeat_does_not_extract_again(system):
    task = await system.say("I like tea")
    deriver = _Scripted("I like tea")
    note, = await system.derive(task, deriver)
    await system.correct(note.id, "I like coffee")
    await system.derive(task, deriver)
    assert deriver.calls == 1
    live = [n.content for n in await system.store.list_notes(system.peer_id) if not n.is_invalidated]
    assert live == ["I like coffee"]


async def test_two_saves_at_once(system):
    tasks = [await system.say(f"fact {i} about Anna Smith") for i in range(6)]
    await asyncio.wait_for(asyncio.gather(*(
        handle_derive(t, system.store, VerbatimDeriver(), system.writer) for t in tasks
    )), 20)
    notes = await system.store.list_notes(system.peer_id)
    assert len(notes) == 6 and all(n.zvec_id for n in notes)
    assert len(await system.store.get_colbert_tokens([n.id for n in notes])) == 6


async def test_a_correction_during_a_save(system):
    old, = await system.writer.save(system.peer_id, [NewNote(content="My rent is $900")])
    tasks = [await system.say(f"fact {i}") for i in range(4)]
    *_, new = await asyncio.wait_for(asyncio.gather(
        *(handle_derive(t, system.store, VerbatimDeriver(), system.writer) for t in tasks),
        system.correct(old.id, "My rent is $950"),
    ), 20)
    assert (await system.store.get_note(old.id)).invalidated_by == new.id
    assert await system.count("notes") == 6


# ── Extracting a message again ──────────────────────────────────────


async def _rewritten(s: _System, text: str, *notes: str) -> tuple[TaskItem, list[Note]]:
    """A message whose notes an old Extractor wrote, queued again as version 3 does."""
    task = await s.say(text)
    message_id = task.payload["message_id"]
    places = [text.find(note) for note in notes]
    earlier = await s.store.create_notes(s.peer_id, [
        NewNote(content=note, **({"source_start": at, "source_end": at + len(note)} if at >= 0 else {}))
        for note, at in zip(notes, places)
    ], source_message_id=message_id, created_at=task.payload["created_at"])
    await s.store.enqueue_task(
        "derive", {**task.payload, "earlier_note_ids": [n.id for n in earlier]}
    )
    return await s.store.dequeue_task("derive"), earlier


async def _live(s: _System) -> list[str]:
    """The live notes, oldest first."""
    notes = await s.store.list_notes(s.peer_id)
    return [n.content for n in reversed(notes) if not n.is_invalidated]


async def test_exact_words_replace_a_paraphrase(system):
    text = "I moved to Oslo and I adopted a cat"
    task, (exact, paraphrase) = await _rewritten(
        system, text, "I adopted a cat", "User lives in Oslo"
    )
    assert await _live(system) == ["I adopted a cat", "User lives in Oslo"]  # until it runs
    deriver = _Scripted("I moved to Oslo", "I adopted a cat")
    await system.derive(task, deriver)
    assert await _live(system) == ["I adopted a cat", "I moved to Oslo"]
    assert not (await system.store.get_note(exact.id)).is_invalidated  # kept, not doubled
    assert (await system.store.get_note(paraphrase.id)).invalidated_by is None
    await system.derive(task, deriver)  # a crash before the task was marked as done
    assert deriver.calls == 1


async def test_exact_words_that_mislead_are_replaced_too(system):
    text = "I don't think I'm moving to Austin. I live in Oslo now, by the sea"
    task, (narrow, fine) = await _rewritten(
        system, text, "I'm moving to Austin", "I live in Oslo now, by the sea"
    )
    await system.derive(task, _Scripted("I'm moving to Austin", "I live in Oslo now"))
    assert await _live(system) == [
        "I live in Oslo now, by the sea", "I don't think I'm moving to Austin."
    ]
    assert (await system.store.get_note(narrow.id)).is_invalidated


async def test_exact_copies_of_a_paraphrase_survive_it(system):
    """They were merged with it, and may be the only record of another message."""
    copy, = await system.derive(await system.say("Vegetarian here"), VerbatimDeriver())
    task, (paraphrase,) = await _rewritten(system, "no meat for me", "vegetarian here")
    await system.store.merge_notes(paraphrase.id, [copy.id])
    await system.derive(task, _Scripted("no meat for me"))
    copy = await system.store.get_note(copy.id)
    assert (copy.is_invalidated, copy.canonical_note_id, copy.is_buffered) == (False, None, True)
    assert await _live(system) == ["Vegetarian here", "no meat for me"]


async def test_no_facts_is_an_answer_but_garbage_is_not(system):
    task, _ = await _rewritten(system, "hm, Oslo", "User lives in Oslo")
    broken = _Scripted()
    broken.extract = AsyncMock(side_effect=DeriverParseError("not JSON"))
    with pytest.raises(DeriverParseError):
        await system.derive(task, broken)
    assert await _live(system) == ["User lives in Oslo"]
    await system.derive(task, _Scripted())
    assert await _live(system) == []


_TWO_FACTS = "I live in Berlin and work at Acme"


async def test_corrected_while_waiting(system):
    task, (home, _) = await _rewritten(
        system, _TWO_FACTS, "User lives in Berlin", "User works at Acme"
    )
    await system.correct(home.id, "I live in Munich")
    deriver = _Scripted(_TWO_FACTS)
    await system.derive(task, deriver)
    assert deriver.calls == 0
    assert await _live(system) == ["User works at Acme", "I live in Munich"]


async def test_deleted_while_waiting(system):
    task, (home, _) = await _rewritten(
        system, _TWO_FACTS, "User lives in Berlin", "User works at Acme"
    )
    await system.store.delete_note(home.id)
    await system.derive(task, _Scripted(_TWO_FACTS))
    assert await _live(system) == ["User works at Acme"]


@pytest.mark.parametrize("change", ["corrected", "deleted"])
async def test_changed_between_extraction_and_save(system, change):
    task, (home, _) = await _rewritten(
        system, _TWO_FACTS, "User lives in Berlin", "User works at Acme"
    )

    class _Slow(_Scripted):
        async def score(self, source: Source, excerpts: list[Excerpt]) -> list[dict]:
            """The user acts while the second LLM call runs."""
            if change == "corrected":
                await system.correct(home.id, "I live in Munich")
            else:
                await system.store.delete_note(home.id)
            return await super().score(source, excerpts)

    await system.derive(task, _Slow(_TWO_FACTS))
    kept = ["User works at Acme"] + ["I live in Munich"] * (change == "corrected")
    assert await _live(system) == kept


async def test_an_outcome_is_the_assistants_words(system):
    task = await system.say("Find me a kettle")
    reply = await system.store.add_message(
        system.session_id, system.peer_id, "assistant", "Take the Boilo."
    )
    message_id = task.payload["message_id"]

    class _Asked(_Scripted):
        async def extract(self, source: Source) -> Extraction:
            assert source.reply.message_id == reply.id
            result = await super().extract(source)
            result.excerpts = [replace(e, outcome_message_id=reply.id, outcome_quote="Take the Boilo.")
                               for e in result.excerpts]
            return result

    note, = await system.derive(task, _Asked("Find me a kettle"))
    stored = await system.store.get_note(note.id)
    assert (stored.outcome_message_id, stored.outcome_quote) == (reply.id, "Take the Boilo.")
    for wrong, quote in ((reply.id, "Take the Heato."), (message_id, "Find me"), ("gone", "Take")):
        with pytest.raises(ValueError, match="outcome"):
            await system.writer.save(system.peer_id, [NewNote(
                content="Find me a kettle", source_start=0, source_end=16,
                outcome_message_id=wrong, outcome_quote=quote,
            )], source_message_id=message_id)
