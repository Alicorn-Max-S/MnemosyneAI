"""Forgetting: what the user said is gone from the disk, and nothing else is."""

import asyncio
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from mnemosyne.api import memory_api
from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import FORGOTTEN_CHAR, SQLITE_DB_NAME, WEB_DREAM_FILE
from mnemosyne.models import Meaning, NewNote, Note, UnclearWord
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.utils.ids import generate_id
from mnemosyne.utils.quotes import find_quote
from tests.fakes import FakeColBERT, FakeEmbedder

WORD = "zyxoquark"

# Text columns that never hold what the user said, with the reason. A new column has to
# be filled with the unique word in _fill(), and forgotten by forget.py, or be put here.
NO_USER_TEXT = {
    "config.key": "names of settings",
    "config.value": "the schema version and flags",
    "peers.name": "who somebody is, not what they said",
    "peers.peer_type": "user or agent",
    "peers.metadata": "nothing writes it",
    "sessions.source": "claude, chatgpt or jsonl",
    "messages.role": "user or assistant",
    "messages.trust": "a level",
    "messages.source": "claude, chatgpt or jsonl",
    "messages.metadata": "the timezone",
    "notes.note_type": "a kind",
    "notes.provenance": "a kind",
    "notes.trust": "a level",
    "notes.durability": "a kind",
    "notes.statement_kind": "a kind",
    "notes.card_section": "a section",
    "notes.event_start": "a date",
    "notes.event_end": "a date",
    "notes.invalidated_by": "an ID",
    "notes.correction_of": "an ID",
    "links.link_type": "a kind",
    "task_queue.task_type": "a kind",
    "task_queue.status": "a state",
    "entity_mentions.entity_type": "a kind",
    "feedback_events.note_ids": "IDs",
    "feedback_events.feedback_type": "a kind",
    "agent_topic_tracker.topic_cluster": "a vector and IDs: the row is looked for instead",
    "colbert_tokens.token_embeddings": "vectors: the row is looked for instead",
    "behavioral_notes.kind": "a kind",
    "behavioral_notes.scope": "a kind",
    "behavioral_notes.status": "a state",
    "behavioral_notes.valence": "a kind",
    "behavioral_notes.context": "a kind",
    "behavioral_notes.confirmation": "a level",
    "behavioral_notes.signals": "kinds",
    "behavioral_notes.embedding": "a vector: its bytes are looked for instead",
    "behavioral_evidence.relation": "a kind",
    "forgotten_sources.source": "claude, chatgpt or jsonl",
}
_ID_OR_TIME = re.compile(r"(?:^|_)id$|_at$")


@pytest.fixture
async def api(tmp_path, monkeypatch):
    """A MemoryAPI without any LLM key, on stand-in models and the real stores."""
    for name in ("INWORLD_API_KEY", "TINKER_API_KEY", "NOUSRESEARCH_API_KEY",
                 "GEMINI_API_KEY", "MNEMOSYNE_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(memory_api, "create_reranker", FakeColBERT)
    api = MemoryAPI(str(tmp_path / "data"), embedder=FakeEmbedder())
    await api.initialize()
    yield api
    await api.close()


class World:
    """One person's memory, written the way the pipeline writes it."""

    def __init__(self, api: MemoryAPI, peer_id: str) -> None:
        self.api, self.db, self.peer_id = api, api._sqlite, peer_id
        self.minute = 0

    async def session(self, title: str | None = None) -> str:
        """Start a conversation."""
        metadata = {"title": title} if title else None
        return (await self.db.create_session(self.peer_id, metadata=metadata)).id

    async def say(self, session_id: str, text: str, role: str = "user") -> str:
        """Store a message with its tasks, a minute after the last one."""
        self.minute += 1
        return await ingest_message(
            session_id, self.peer_id, role, text, self.db,
            created_at=f"2026-06-01T12:{self.minute:02d}:00Z",
        )

    async def note(self, message_id: str, quote: str, **fields: object) -> Note:
        """Store a note of a message, as the Extractor would."""
        text = (await self.db.get_message(message_id)).content
        start, end = find_quote(text, quote)
        note, = await self.api._writer.save(self.peer_id, [NewNote(
            content=text[start:end], source_start=start, source_end=end, **fields,
        )], source_message_id=message_id)
        return note

    async def observe(self, session_id: str, answer_id: str, reaction_id: str, **fields: str) -> str:
        """Store a behavioral note, as a review would. Returns its ID."""
        note_id, texts = generate_id(), {
            "trigger": "User asked for help", "behavior": "Gave a long answer",
            "reaction": "User wants it shorter", "lesson": "Keep answers short",
            "behavior_quote": "a long answer", "reaction_quote": "too long",
        } | fields
        vector = FakeEmbedder().embed_document(f"{texts['trigger']}. {texts['lesson']}")
        async with self.db.transaction():
            await self.db.connection.execute(
                """INSERT INTO behavioral_notes
                   (id, peer_id, kind, session_id, behavior_message_id, source_message_id, embedding,
                    trigger, behavior, reaction, lesson, behavior_quote, reaction_quote)
                   VALUES (?, ?, 'direct', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (note_id, self.peer_id, session_id, answer_id, reaction_id,
                 np.asarray(vector, dtype=np.float32).tobytes(), *texts.values()),
            )
        return note_id

    async def generalize(self, lesson: str, *behind: str, relation: str = "supports") -> str:
        """Store an inference as a guideline that rests on behavioral notes. Returns its ID."""
        note_id = generate_id()
        db = self.db.connection
        async with self.db.transaction():
            await db.execute(
                """INSERT INTO behavioral_notes (id, peer_id, kind, lesson)
                   VALUES (?, ?, 'inference', ?)""", (note_id, self.peer_id, lesson),
            )
            for direct in behind:
                await db.execute(
                    """INSERT INTO behavioral_evidence (inference_id, direct_id, relation)
                       VALUES (?, ?, ?)""", (note_id, direct, relation),
                )
            await db.execute(
                """INSERT INTO behavioral_guidelines (peer_id, rank, inference_id, text, strength)
                   SELECT ?, COUNT(*) + 1, ?, ?, 0.7 FROM behavioral_guidelines""",
                (self.peer_id, note_id, lesson),
            )
        return note_id

    async def conclude(self, content: str, *behind: Note, **fields: object) -> Note:
        """Store a statement that rests on some notes, as the Dreamer would."""
        note, = await self.api._writer.save(self.peer_id, [NewNote(
            content=content, note_type="inference", statement_kind="fact", trust="agent",
            provenance="inferred", is_buffered=False, **fields,
        )])
        for source in behind:
            await self.db.create_link(note.id, source.id, "derived_from", metadata={
                "quote": source.content, "disputed_by": None,
            })
        return note

    async def index(self) -> None:
        """Run the waiting tasks that need no LLM."""
        worker = self.api.create_worker()
        while await worker.run_once():
            pass

    async def forget(self, **target: str):
        """Look at the preview and confirm it."""
        preview = await self.api.preview_forget(self.peer_id, **target)
        return await self.api.forget(self.peer_id, **target, confirm_code=preview.confirm_code)

    async def text_of(self, message_id: str) -> str:
        """Return a stored message."""
        return (await self.db.get_message(message_id)).content


@pytest.fixture
async def world(api) -> World:
    """A person without any memory yet."""
    return World(api, (await api.create_peer("me")).id)


# ── The unique word ─────────────────────────────────────────────────


async def _fill(world: World) -> dict[str, str]:
    """Put the unique word into every text column there is. Returns some IDs."""
    db, api = world.db, world.api
    await db.create_peer("someone else")
    session_id = await world.session(f"My {WORD} trouble")
    await db.end_session(session_id, summary=f"About a {WORD}")
    await db.connection.execute(
        "UPDATE sessions SET source = 'jsonl', source_id = 'chat-1' WHERE id = ?", (session_id,)
    )
    first = await world.say(
        session_id, f"I kept the bike. My {WORD} hurts on Mondays. I live in Berlin."
    )
    second = await world.say(session_id, "I'm saving for a new one. It's rusty.")
    note = await world.note(
        first, f"My {WORD} hurts on Mondays", keywords=[WORD], tags=[WORD],
        context_description=f"Matters when the {WORD} hurts.",
        event_quote=f"{WORD} hurts on Mondays", event_start="2026-06-01",
    )
    beside = await world.note(first, "I live in Berlin")
    saving = await world.note(
        second, "I'm saving for a new one", clear_text=f"I'm saving for a new {WORD}",
        context_message_id=first, context_quote=f"My {WORD}", keywords=[WORD, "money"],
        tags=[WORD], context_description=f"Matters for the {WORD}. Matters for budgets.",
    )
    advice = await world.say(session_id, "Take the recumbent.", role="assistant")
    rusty = await world.note(second, "It's rusty", keywords=[WORD, "the bike"],
                             outcome_message_id=advice, outcome_quote="Take the recumbent.", unclear=[
        UnclearWord(word="It", places=[0], meanings=[
            Meaning(text=f"My {WORD}", message_id=first), Meaning(text="the bike", message_id=first),
        ]),
    ])
    # Only in the note: an answer that says the word stays, and the report names it.
    await db.update_note(rusty.id, outcome_quote=f"For your {WORD}")
    fallen = {
        "live": await world.conclude(f"The user has a bad {WORD}.", note, keywords=[WORD]),
        "beside": await world.conclude(f"The user lives in Berlin with a {WORD}.", beside),
        "from another reading": await world.conclude(f"The user saves for a {WORD}.", saving),
        "retired": await world.conclude(f"The user's {WORD} is ill.", note),
        "replaced by a wider one": await world.conclude(f"The {WORD} hurts.", note, beside),
        "corrected": await world.conclude(f"The user hates the {WORD}.", note),
    }
    await db.update_note(fallen["retired"].id, is_invalidated=True)
    await db.update_note(fallen["replaced by a wider one"].id, is_invalidated=True)
    await api.record_feedback(
        world.peer_id, None, [fallen["corrected"].id], "correction", "I never hate anything"
    )
    current = await api.record_feedback(
        world.peer_id, session_id, [note.id], "correction", f"My {WORD} hurts on Tuesdays"
    )
    await api.record_feedback(
        world.peer_id, None, [current.id], "thumbs_up", query=f"when does the {WORD} hurt"
    )
    for number in (note.id, current.id):
        await db.add_entity_mention(number, world.peer_id, WORD, "other", f"My {WORD} hurts")
    await db.create_agent_topic(world.peer_id, json.dumps({"embedding": [0.1], "note_ids": [note.id]}))
    answer = await world.say(session_id, "Take a rest.", role="assistant")
    seen = await world.observe(session_id, answer, second, **{name: f"the {WORD} and {name}" for name in (
        "trigger", "behavior", "reaction", "lesson", "behavior_quote", "reaction_quote",
    )})
    await world.generalize(f"The user is careful with the {WORD}", seen)
    task = (await db.get_message_outcome(first))[0]
    await db.fail_task(task.id, f"The provider refused: {WORD}")
    await db.complete_task(task.id)
    await world.index()
    Path(api.data_dir, WEB_DREAM_FILE).write_text(json.dumps(
        {"finished_at": "2026-06-02T00:00:00+00:00", "error": f"refused: {WORD}"}
    ))
    return {"session": session_id, "note": current.id, "first": note.id, "message": first,
            **{name: s.id for name, s in fallen.items()}}


def _query(api: MemoryAPI, sql: str) -> list[tuple]:
    """Read the database from outside."""
    with closing(sqlite3.connect(Path(api.data_dir, SQLITE_DB_NAME))) as db:
        return db.execute(sql).fetchall()


def _text_columns(api: MemoryAPI) -> set[str]:
    """Return every column of every table that can hold text or bytes."""
    tables = _query(api, """SELECT name FROM sqlite_master WHERE type = 'table'
                            AND name NOT LIKE '%_fts%' AND name NOT LIKE 'sqlite_%'""")
    return {
        f"{table}.{column}" for table, in tables
        for column, kind in _query(api, f"SELECT name, type FROM pragma_table_info('{table}')")
        if kind not in ("INTEGER", "REAL") and not _ID_OR_TIME.search(column)
    }


def _columns_with(api: MemoryAPI, word: str) -> set[str]:
    """Return the columns that hold a word somewhere."""
    return {
        name for name in _text_columns(api)
        if _query(api, 'SELECT 1 FROM {} WHERE instr("{}", \'{}\') LIMIT 1'.format(
            *name.split("."), word))
    }


def _files_with(api: MemoryAPI, *needles: bytes) -> set[str]:
    """Return the files of the data folder whose raw bytes hold one of these, in any case."""
    root = Path(api.data_dir)
    return {
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
        for data in [path.read_bytes()]
        if any(n in data or n in data.lower() for n in needles)
    }


def _vector_bytes(text: str) -> bytes:
    """Return the start of a text's vector as Zvec stores it."""
    return np.asarray(FakeEmbedder().embed_document(text), dtype=np.float32).tobytes()[:64]


async def _add_others(world: World, count: int = 200) -> None:
    """Store many other notes and messages: from a small index Zvec drops what is deleted."""
    session_id = await world.session()
    vectors = np.random.default_rng(1).normal(size=(count, 384))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    notes, chunks = [], []
    async with world.db.transaction():
        for i, vector in enumerate(vectors.tolist()):
            text = f"Something else, number {i}"
            message = await world.db.add_message(session_id, world.peer_id, "user", text)
            note = await world.db.create_note(world.peer_id, text, zvec_id="set", is_buffered=False)
            await world.db.save_message_chunks(message, [(f"{message.id}:0", 0, len(text))])
            notes.append((note.id, vector))
            chunks.append((f"{message.id}:0", vector))
    world.api._zvec.insert_batch(notes)
    world.api._zvec_messages.insert_batch(chunks)


@pytest.mark.parametrize("target", ["note", "session"])
async def test_a_forgotten_word_is_in_no_file(api, world, target):
    ids = await _fill(world)
    if target == "session":
        await world.say(ids["session"], f"Your {WORD} again?", role="assistant")
    await _add_others(world)

    never = set(NO_USER_TEXT)
    filled = _columns_with(api, WORD)
    assert _text_columns(api) - never == filled, (
        "A column is new or unfilled: put the unique word in it and teach forget.py, "
        "or say in NO_USER_TEXT why it never holds what the user said"
    )
    vectors = [_vector_bytes(t) for t in (
        f"My {WORD} hurts on Mondays", f"My {WORD} hurts on Tuesdays", f"I'm saving for a new {WORD}",
        f"The user has a bad {WORD}.", f"Matters when the {WORD} hurts.",
        f"I kept the bike. My {WORD} hurts on Mondays. I live in Berlin.",
        f"the {WORD} and trigger. the {WORD} and lesson",
    )]
    assert len([v for v in vectors if _files_with(api, v)]) == len(vectors)
    assert WEB_DREAM_FILE in _files_with(api, WORD.encode())

    report = await world.forget(**{f"{target}_id": ids[target]})

    assert report.is_finished
    assert _columns_with(api, WORD) == set()
    assert _files_with(api, WORD.encode(), *vectors) == set()
    assert _query(api, "SELECT * FROM agent_topic_tracker") == []
    assert not {ids["note"], ids["first"]} & {r[0] for r in _query(
        api, "SELECT note_id FROM colbert_tokens UNION SELECT id FROM notes")}


# ── A sentence, and what is around it ───────────────────────────────


async def test_the_other_notes_of_the_message_keep_their_words(api, world):
    chat = await world.session()
    message = await world.say(chat, "I kept the bike. My knee hurts. I live in Berlin.")
    knee = await world.note(message, "My knee hurts")
    berlin = await world.note(message, "I live in Berlin")
    before = await world.text_of(message)
    await world.forget(note_id=knee.id)

    after = await world.text_of(message)
    assert after == f"I kept the bike. {FORGOTTEN_CHAR * len('My knee hurts.')} I live in Berlin."
    assert len(after) == len(before)
    note = await world.db.get_note(berlin.id)
    assert after[note.source_start:note.source_end] == note.content == "I live in Berlin"
    (found,) = (await api.with_evidence([note]))
    assert [n.id for n in await api.search_keyword("Berlin", world.peer_id)] == [berlin.id]
    assert await api.search_keyword("knee", world.peer_id) == []


async def test_notes_that_share_the_sentence_go_and_are_listed(api, world):
    chat = await world.session()
    message = await world.say(chat, "I live in Berlin and my knee hurts. I row.")
    knee = await world.note(message, "my knee hurts")
    berlin = await world.note(message, "I live in Berlin")
    row = await world.note(message, "I row")
    preview = await api.preview_forget(world.peer_id, note_id=knee.id)
    assert {n.note_id for n in preview.notes} == {knee.id, berlin.id}
    assert [w.words for w in preview.words] == ["I live in Berlin and my knee hurts."]
    assert await world.db.get_note(knee.id)  # nothing has happened yet
    await world.forget(note_id=knee.id)
    assert [n.id for n in await api.list_notes(world.peer_id)] == [row.id]


async def test_copies_said_in_other_messages_go_too(api, world):
    one = await world.say(await world.session(), "My knee hurts")
    two = await world.say(await world.session(), "My knee hurts. I row.")
    first, second = await world.note(one, "My knee hurts"), await world.note(two, "My knee hurts")
    await world.db.merge_notes(first.id, [second.id])
    await world.forget(note_id=second.id)
    assert await world.text_of(one) == FORGOTTEN_CHAR * 13
    assert await world.text_of(two) == FORGOTTEN_CHAR * 14 + " I row."


async def test_a_note_an_old_version_rewrote_takes_its_whole_message(api, world):
    message = await world.say(await world.session(), "knee is bad again. rowing hurts")
    note = await world.db.create_note(
        world.peer_id, "User has a bad knee", source_message_id=message
    )
    await world.forget(note_id=note.id)
    assert set(await world.text_of(message)) == {FORGOTTEN_CHAR}


async def test_an_answer_that_repeats_it_leaves_the_note_of_a_request(api, world):
    chat = await world.session()
    lead = await world.say(chat, "My knee hurts.")
    knee = await world.note(lead, "My knee hurts")
    asked = await world.say(chat, "Find me a bike under $900.")
    reply = await world.say(chat, "Since My knee hurts, the Velo 3 at $700.", role="assistant")
    bike = await world.note(asked, "Find me a bike under $900", outcome_message_id=reply,
                            outcome_quote="Since My knee hurts, the Velo 3 at $700.")
    lamp = await world.note(await world.say(chat, "Find me a lamp."), "Find me a lamp",
                            outcome_message_id=await world.say(chat, "The Lumo.", role="assistant"),
                            outcome_quote="The Lumo.")
    await world.forget(note_id=knee.id)
    after = await world.db.get_note(bike.id)
    assert (after.content, after.outcome_message_id, after.outcome_quote) == (
        "Find me a bike under $900", None, None)
    assert (await world.db.get_note(lamp.id)).outcome_quote == "The Lumo."


# ── What a model wrote about other notes ────────────────────────────


async def test_only_notes_tied_to_the_message_lose_their_lines(api, world):
    chat = await world.session()
    message = await world.say(chat, "The roof leaks badly.")
    roof = await world.note(message, "The roof leaks badly")
    follow_up = await world.note(
        await world.say(chat, "I'm saving for a new one"), "I'm saving for a new one",
        clear_text="I'm saving for a new roof", keywords=["roof", "money"],
        context_description="Matters for the roof. Matters for budgets.",
    )
    elsewhere = await world.note(
        await world.say(await world.session(), "I sing when it rains"), "I sing when it rains",
        keywords=["roof"], context_description="Matters when the roof is loud.",
    )
    preview = await api.preview_forget(world.peer_id, note_id=roof.id)
    assert [n.note_id for n in preview.changed] == [follow_up.id]
    await world.forget(note_id=roof.id)

    changed = await world.db.get_note(follow_up.id)
    assert (changed.clear_text, changed.keywords) == (None, ["money"])
    assert changed.context_description == "Matters for budgets."
    assert changed.zvec_id  # and it can be found again
    untouched = await world.db.get_note(elsewhere.id)
    assert (untouched.keywords, untouched.context_description) == (
        ["roof"], "Matters when the roof is loud.")


async def test_a_word_the_user_also_said_elsewhere_in_the_conversation_stays(api, world):
    chat = await world.session()
    leak = await world.note(await world.say(chat, "The roof leaks badly"), "The roof leaks badly")
    text = "The roof is from 1960. I'm saving for a new one"
    saving = await world.note(await world.say(chat, text), "I'm saving for a new one",
                              clear_text="I'm saving for a new roof")
    await world.forget(note_id=leak.id)
    assert (await world.db.get_note(saving.id)).clear_text == "I'm saving for a new roof"


async def test_a_meaning_from_the_forgotten_words_is_no_choice_any_more(api, world):
    chat = await world.session()
    message = await world.say(chat, "I kept the bike. I sold the car.")
    car = await world.note(message, "I sold the car")
    rusty = await world.note(await world.say(chat, "It's rusty"), "It's rusty", unclear=[
        UnclearWord(word="It", places=[0], meanings=[
            Meaning(text="the bike", message_id=message), Meaning(text="the car", message_id=message),
        ])], keywords=["the bike", "the car"])
    settled = await world.note(await world.say(chat, "She sings"), "She sings", unclear=[
        UnclearWord(word="She", places=[0], meanings=[])])
    await api.settle_word(world.peer_id, settled.id, "she", "my aunt")
    await world.forget(note_id=car.id)
    note = await world.db.get_note(rusty.id)
    assert (note.unclear, note.clear_text, note.keywords) == ([], None, ["the bike"])
    assert (await world.db.get_note(settled.id)).clear_text == "My aunt sings"


async def test_a_conclusion_drawn_beside_the_words_goes_and_its_other_evidence_waits(api, world):
    chat = await world.session()
    message = await world.say(chat, "My knee hurts. I live in Berlin.")
    knee, berlin = await world.note(message, "My knee hurts"), await world.note(message, "I live in Berlin")
    other = await world.note(await world.say(chat, "I row"), "I row")
    statement = await world.conclude("The user lives in Berlin.", berlin, other)
    await world.db.mark_notes_dreamed([berlin.id, other.id])
    await world.db.merge_notes(berlin.id, [])
    await world.forget(note_id=knee.id)
    assert await world.db.get_note(statement.id) is None
    assert (await world.db.get_note(other.id)).dreamed_at is None


# ── Corrections and replacements ────────────────────────────────────


async def _corrected_twice(world: World) -> tuple[str, list[Note]]:
    """Store a note that the user corrected twice. Returns its message and all versions."""
    chat = await world.session()
    message = await world.say(chat, "My rent is $900")
    first = await world.note(message, "My rent is $900")
    versions = [first]
    for price in ("$1200", "$1400"):
        versions.append(await world.api.record_feedback(
            world.peer_id, chat, [versions[-1].id], "correction", f"My rent is {price}"
        ))
    return message, versions


async def test_forgetting_the_current_version_takes_the_older_ones(api, world):
    message, versions = await _corrected_twice(world)
    await world.forget(note_id=versions[-1].id)
    assert await api.list_notes(world.peer_id) == []
    assert set(await world.text_of(message)) == {FORGOTTEN_CHAR}
    assert await api.search_messages("what is my rent", world.peer_id) == []


async def test_forgetting_an_old_version_keeps_its_correction(api, world):
    message, (first, second, third) = await _corrected_twice(world)
    preview = await api.preview_forget(world.peer_id, note_id=second.id)
    assert {n.note_id for n in preview.notes} == {first.id, second.id}
    assert [n.note_id for n in preview.stays] == [third.id]
    await world.forget(note_id=second.id)
    (left,) = await api.list_notes(world.peer_id)
    assert (left.id, left.correction_of, left.is_invalidated) == (third.id, None, False)
    assert set(await world.text_of(message)) == {FORGOTTEN_CHAR}


async def test_what_the_note_had_replaced_counts_again_and_is_said_before(api, world):
    chat = await world.session()
    berlin = await world.note(await world.say(chat, "I live in Berlin"), "I live in Berlin")
    munich = await world.note(await world.say(chat, "I moved to Munich"), "I moved to Munich")
    await world.db.supersede_note(berlin.id, munich.id, "I live in Berlin", "I moved to Munich")
    preview = await api.preview_forget(world.peer_id, note_id=munich.id)
    assert [n.words for n in preview.counts_again] == ["I live in Berlin"]
    assert "count as current again (1)" in preview.text
    await world.forget(note_id=munich.id)
    assert await world.db.get_replacements([berlin.id]) == {}


# ── What a caller is told ───────────────────────────────────────────


async def test_errors_say_what_to_do(api, world):
    message = await world.say(await world.session(), "My knee hurts")
    note = await world.note(message, "My knee hurts")
    statement = await world.conclude("The user has a bad knee.", note)
    for target, words in (
        ({}, "either a note_id or a session_id"),
        ({"note_id": note.id, "session_id": "x"}, "either a note_id or a session_id"),
        ({"note_id": "nope"}, "Search for it again"),
        ({"session_id": "nope"}, "no conversation 'nope'"),
        ({"note_id": statement.id}, f"note_id '{note.id}'"),
    ):
        with pytest.raises(ValueError, match=re.escape(words)):
            await api.preview_forget(world.peer_id, **target)
    stranger = await api.create_peer("stranger")
    with pytest.raises(ValueError, match="of this person"):
        await api.preview_forget(stranger.id, note_id=note.id)


async def test_a_conclusion_that_rests_on_nothing_can_go_itself(api, world):
    statement = await world.conclude("The user has a bad knee.")
    await world.forget(note_id=statement.id)
    assert await api.list_notes(world.peer_id) == []


async def test_nothing_goes_without_the_code_of_the_current_list(api, world):
    message = await world.say(await world.session(), "My knee hurts")
    note = await world.note(message, "My knee hurts")
    preview = await api.preview_forget(world.peer_id, note_id=note.id)
    await world.conclude("The user has a bad knee.", note)
    for code in ("", "guess", preview.confirm_code):
        with pytest.raises(ValueError, match="show the user the new list"):
            await api.forget(world.peer_id, note_id=note.id, confirm_code=code)
    assert await world.text_of(message) == "My knee hurts"
    await world.forget(note_id=note.id)


async def test_an_old_sqlite_refuses_before_it_changes_anything(api, world, monkeypatch):
    note = await world.note(await world.say(await world.session(), "I row"), "I row")
    monkeypatch.setattr("mnemosyne.forget.sqlite3.sqlite_version_info", (3, 40, 1))
    with pytest.raises(RuntimeError, match="needs 3.42.0 or newer"):
        await api.preview_forget(world.peer_id, note_id=note.id)
    with pytest.raises(RuntimeError, match="Nothing was forgotten"):
        await api.forget(world.peer_id, note_id=note.id, confirm_code="x")
    assert await api.search_keyword("row", world.peer_id)


async def test_the_preview_is_short_for_a_long_conversation_and_complete_as_data(api, world):
    chat = await world.session("Rowing")
    for i in range(30):
        await world.note(await world.say(chat, f"I rowed {i} miles"), f"I rowed {i} miles")
    preview = await api.preview_forget(world.peer_id, session_id=chat)
    assert len(preview.notes) == len(preview.words) == 30
    assert 'The whole conversation "Rowing" goes.' in preview.text
    assert "These memories go (30):" in preview.text and "- and 20 more" in preview.text


async def test_what_cannot_be_erased_is_named_with_what_to_do(api, world):
    chat = await world.session()
    message = await world.say(chat, "I'm allergic to shrimp. I row.")
    reply = await world.say(chat, "Noted, you are allergic to shrimp.", role="assistant")
    await world.say(chat, "Nice weather today.", role="assistant")
    note = await world.note(message, "I'm allergic to shrimp")
    backup = Path(api.data_dir, f"{SQLITE_DB_NAME}.v5.bak")
    backup.write_bytes(b"old")
    report = await world.forget(note_id=note.id)
    places = {p.what: p for p in report.not_erased}
    (old,) = (p for what, p in places.items() if backup.name in what)
    assert old.until and "delete the file" in old.you_can
    (said,) = (p for what, p in places.items() if "assistant" in what)
    assert said.message_ids == [reply] and "whole conversation" in said.you_can
    assert not any("received to read" in what for what in places)  # no provider has a key
    assert all(p.you_can in report.text for p in report.not_erased)


# ── A whole conversation ────────────────────────────────────────────


async def test_a_conversation_goes_and_others_stay(api, world):
    chat, other = await world.session("Knees"), await world.session("Rowing")
    knee = await world.note(await world.say(chat, "My knee hurts"), "My knee hurts")
    await world.say(chat, "Sorry about your knee", role="assistant")
    copy = await world.note(await world.say(other, "My knee hurts"), "My knee hurts")
    await world.db.merge_notes(knee.id, [copy.id])
    await world.db.connection.execute(
        "UPDATE sessions SET source = 'claude', source_id = 'c-1' WHERE id = ?", (chat,))
    report = await world.forget(session_id=chat)
    assert (report.messages_deleted, report.messages_overwritten) == (2, 0)
    assert await world.db.get_session(chat) is None and await world.db.get_messages(chat) == []
    (left,) = await api.list_notes(world.peer_id)
    assert (left.id, left.canonical_note_id, left.is_buffered) == (copy.id, None, True)
    assert _query(api, "SELECT source, source_id FROM forgotten_sources") == [("claude", "c-1")]
    assert _query(api, "SELECT COUNT(*) FROM task_queue WHERE json_extract(payload, '$.session_id') = "
                       f"'{chat}'") == [(0,)]


# ── What a model and the user see of it afterwards ──────────────────


async def test_a_run_of_marks_is_shown_as_one_word(api, world):
    chat = await world.session()
    message = await world.say(chat, "I kept the bike. My knee hurts. I live in Berlin.")
    knee, berlin = await world.note(message, "My knee hurts"), await world.note(message, "I live in Berlin")
    await world.forget(note_id=knee.id)
    await world.index()
    (result,) = await api.retrieve("Berlin", world.peer_id)
    assert result.passage == "[forgotten] I live in Berlin."
    (found,) = await api.search_messages("the bike", world.peer_id)
    assert found.excerpt == "I kept the bike. [forgotten] I live in Berlin."


async def test_a_message_with_nothing_left_is_not_indexed_or_found(api, world):
    chat = await world.session()
    message = await world.say(chat, "My knee hurts")
    note = await world.note(message, "My knee hurts")
    await world.index()
    await world.forget(note_id=note.id)
    await world.index()
    assert _query(api, "SELECT * FROM message_chunks") == []
    assert await world.db.get_unindexed_message_ids() == []
    for query in ("knee", "My knee hurts", FORGOTTEN_CHAR * 13, "forgotten"):
        assert await api.search_messages(query, world.peer_id) == []


async def test_forgotten_words_never_become_a_note_again(world):
    from mnemosyne.pipeline.extraction import Reply, Source, build
    from datetime import UTC, datetime
    text = f"I kept the bike. {FORGOTTEN_CHAR * 14} I live in Berlin."
    source = Source(text, datetime(2026, 6, 1, tzinfo=UTC))
    found = build(source, Reply({1: {"quote": "not there"}}), failed=True)
    assert [text[e.start:e.end] for e in found.excerpts] == ["I kept the bike.", "I live in Berlin."]


# ── While other work is going on ────────────────────────────────────


async def test_a_search_waits_while_the_index_is_rebuilt(api, world):
    await _add_others(world, 400)
    chat = await world.session()
    message = await world.say(chat, "My knee hurts. I live in Berlin.")
    knee, berlin = await world.note(message, "My knee hurts"), await world.note(message, "I live in Berlin")
    searches, stop = 0, False

    async def _search() -> None:
        """Search by meaning, over and over. A failed search returns nothing."""
        nonlocal searches
        while not stop:
            found = await api.search_vector("I live in Berlin", world.peer_id, top_k=3)
            assert found and found[0][0].id == berlin.id
            searches += 1

    async def _write() -> None:
        """Store notes meanwhile. A vector that is lost shows at the end."""
        while not stop:
            written.append(await api.add_note(world.peer_id, f"I counted {len(written)} sheep"))

    written: list[Note] = []
    running = [asyncio.create_task(_search()) for _ in range(3)] + [asyncio.create_task(_write())]
    await asyncio.sleep(0.2)
    report = await world.forget(note_id=knee.id)
    before = searches
    await asyncio.sleep(0.2)
    stop = True
    await asyncio.gather(*running)
    assert report.is_finished and searches > before > 0
    ids = [n.id for n in written]
    assert len(ids) > 1 and set(api._zvec.fetch(ids)) == set(ids)
    assert api._zvec.fetch([knee.id]) == {}


async def test_an_index_step_that_read_the_words_before_stores_nothing(api, world):
    message = await world.say(await world.session(), "My knee hurts")
    note = await world.note(message, "My knee hurts")
    preview = await api.preview_forget(world.peer_id, note_id=note.id)
    await api.forget(world.peer_id, note_id=note.id, confirm_code=preview.confirm_code)
    await api._writer.index([note])  # as it was read before
    assert api._zvec.fetch([note.id]) == {}
    assert _query(api, "SELECT COUNT(*) FROM colbert_tokens") == [(0,)]


async def test_an_extraction_that_read_the_words_before_is_done_again(api, world):
    from mnemosyne.pipeline.handlers import handle_derive
    from tests.fakes import extracted
    chat = await world.session()
    earlier = await world.say(chat, "The roof leaks")
    roof = await world.note(earlier, "The roof leaks")
    second = await world.say(chat, "I'm saving for a new one")
    task = (await world.db.get_message_outcome(second))[0]

    class _Slow:
        """A model during whose first answer the user has something forgotten."""

        calls = 0

        async def extract(self, source):
            self.calls += 1
            if self.calls == 1:
                await world.forget(note_id=roof.id)
            else:
                assert source.turns[0].content == FORGOTTEN_CHAR * 14
            return extracted(source, source.text)

        async def score(self, source, excerpts):
            return [{} for _ in excerpts]

    model = _Slow()
    with pytest.raises(RuntimeError, match="changed meanwhile"):
        await handle_derive(task, world.db, model, api._writer)
    assert await api.list_notes(world.peer_id) == []
    await handle_derive(task, world.db, model, api._writer)
    assert [n.content for n in await api.list_notes(world.peer_id)] == ["I'm saving for a new one"]


async def test_a_conclusion_written_before_is_not_stored(api, world):
    from mnemosyne.dreamer.orchestrator import DreamerOrchestrator
    from tests.fakes import FakeDreamer
    chat = await world.session()
    knee = await world.note(await world.say(chat, "My knee hurts a lot"), "My knee hurts a lot")
    row = await world.note(await world.say(chat, "I row every single day"), "I row every single day")

    class _Forgets(FakeDreamer):
        """The user has something forgotten while the statement is checked."""

        forgets = True

        async def submit_batch(self, requests, name):
            if name.startswith("verify") and self.forgets:
                self.forgets = False
                await world.forget(note_id=knee.id)
            return await super().submit_batch(requests, name)

    dreamer = _Forgets(writes=lambda n, _: [{
        "kind": "fact", "content": "The user rows every day.", "about": "user",
        "when": "Matters for a bad knee.", "keywords": ["knee"],
        "evidence": [{"n": n["I row every single day"], "quote": "I row every single day"}],
    }])
    cycle = DreamerOrchestrator(
        world.db, api._embedder, api._zvec, dreamer, None, note_writer=api._writer)
    result = await cycle.run_cycle(world.peer_id)
    assert (result.statements_found, result.notes_waiting) == (0, 1)
    assert "knee" not in str(_query(api, "SELECT * FROM notes"))
    assert (await cycle.run_cycle(world.peer_id)).statements_found == 1


# ── A crash ─────────────────────────────────────────────────────────


async def test_the_next_start_finishes_what_was_cut_off(api, world, monkeypatch, tmp_path):
    await _add_others(world, 100)
    message = await world.say(await world.session(), f"My {WORD} hurts")
    note = await world.note(message, f"My {WORD} hurts")

    def _crash(keep):
        raise OSError("no space left")

    monkeypatch.setattr(api._zvec, "rebuild", _crash)
    report = await world.forget(note_id=note.id)
    vector = _vector_bytes(f"My {WORD} hurts")
    assert not report.is_finished and "next start" in report.text
    assert _files_with(api, vector)
    await api.close()
    await api.initialize()
    assert _files_with(api, vector, WORD.encode()) == set()


@pytest.mark.parametrize("cut", ["before the swap", "between the renames", "after the swap"])
def test_a_rebuild_that_was_cut_off_leaves_a_whole_index(tmp_path, cut):
    from mnemosyne.vectors.zvec_store import ZvecStore
    rows = {f"n{i}": row for i, row in enumerate(np.eye(384)[:5].tolist())}
    store = ZvecStore(str(tmp_path))
    store.insert_batch(list(rows.items()))
    store.close()
    path = tmp_path / "zvec_notes"
    if cut == "before the swap":
        Path(f"{path}.new").mkdir()
    else:
        import shutil
        shutil.copytree(path, f"{path}.old")
        if cut == "between the renames":
            path.rename(f"{path}.new")
    store = ZvecStore(str(tmp_path))
    assert set(store.fetch(list(rows))) == set(rows)
    store.rebuild(["n1", "gone"])
    assert set(store.fetch(list(rows))) == {"n1"}
    store.rebuild([])
    store.insert("n2", rows["n2"])
    assert [h["id"] for h in store.search(rows["n2"], 3)] == ["n2"]
    assert [p.name for p in tmp_path.iterdir()] == ["zvec_notes"]
    store.close()


async def test_another_program_that_reads_the_log_is_reported(api, world, monkeypatch):
    note = await world.note(await world.say(await world.session(), "I row"), "I row")
    preview = await api.preview_forget(world.peer_id, note_id=note.id)

    async def _busy() -> bool:
        return False

    monkeypatch.setattr(world.db, "checkpoint", _busy)
    report = await api.forget(world.peer_id, note_id=note.id, confirm_code=preview.confirm_code)
    assert not report.is_finished and "Another program" in report.text
    monkeypatch.undo()
    await api._forgetter.finish()
    assert not await world.db.has_flag("unfinished_forget")


# ── What was seen of the user's reactions ───────────────────────────


def _behaviors(api: MemoryAPI) -> set[str]:
    """Return the IDs of the behavioral notes that are left."""
    return {i for i, in _query(api, "SELECT id FROM behavioral_notes")}


async def _reactions(world: World) -> dict[str, str]:
    """Store a conversation with four reactions, and what follows from them. Returns IDs."""
    chat = await world.session()
    ids = {"chat": chat, "asked": await world.say(chat, "My knee hurts. What helps?")}
    ids["answer"] = await world.say(chat, "Here is a long answer about rest.", role="assistant")
    ids["said"] = await world.say(chat, "That is too long.")
    ids["later answer"] = await world.say(chat, "Another long answer, with emojis.", role="assistant")
    ids["later"] = await world.say(chat, "No emojis please.")
    ids["last answer"] = await world.say(chat, "Fine, here is a long answer.", role="assistant")
    ids["end"] = await world.say(chat, "Too long for me.")
    ids["knee"] = await world.note(ids["asked"], "My knee hurts")
    ids["tied"] = await world.observe(chat, ids["answer"], ids["said"])
    ids["by word"] = await world.observe(
        chat, ids["last answer"], ids["end"], trigger="User asked about a knee")
    ids["other"] = await world.observe(chat, ids["later answer"], ids["later"], lesson="No emojis")
    ids["both"] = await world.generalize("The user likes it short", ids["tied"], ids["other"])
    ids["alone"] = await world.generalize("The user dislikes emojis", ids["other"])
    ids["opposed"] = await world.generalize("The user reads a lot", ids["tied"], relation="contradicts")
    async with world.db.transaction():
        await world.db.connection.execute(
            "INSERT INTO session_reviews (session_id, peer_id, message_count) VALUES (?, ?, 7)",
            (chat, world.peer_id),
        )
        await world.db.connection.execute(
            "INSERT INTO review_failures VALUES (?, 1, '2026-06-02T00:00:00.000Z')", (chat,)
        )
    return ids


async def test_reactions_tied_to_the_words_go_and_the_others_are_named(api, world):
    ids = await _reactions(world)
    preview = await api.preview_forget(world.peer_id, note_id=ids["knee"].id)
    going = {ids[name] for name in ("tied", "by word", "both")}
    assert {b.behavior_id for b in preview.behaviors} == going
    assert [(s.words, s.behavior_id) for s in preview.stays if s.behavior_id] == [("No emojis", ids["other"])]
    assert "The user likes it short" in preview.text and "No emojis" in preview.text

    report = await world.forget(note_id=ids["knee"].id)
    assert set(report.behavior_ids) == going
    assert _behaviors(api) == {ids["other"], ids["alone"], ids["opposed"]}
    assert _query(api, "SELECT inference_id, direct_id FROM behavioral_evidence") == [
        (ids["alone"], ids["other"])]
    assert {i for i, in _query(api, "SELECT inference_id FROM behavioral_guidelines")} == {
        ids["alone"], ids["opposed"]}


async def test_what_else_a_forgotten_conclusion_rested_on(api, world):
    """It is looked at again, unless the user had dismissed the conclusion."""
    sessions = [await world.session() for _ in range(4)]
    seen = []
    for chat in sessions:
        answer = await world.say(chat, "A long answer.", role="assistant")
        seen.append(await world.observe(chat, answer, await world.say(chat, "Too long.")))
    a, b, c, d = seen
    await world.generalize("The user likes it short", a, b)
    dismissed = await world.generalize("The user hates lists", a, c, d)
    other = await world.generalize("The user likes tables", d)
    async with world.db.transaction():
        await world.db.connection.execute("UPDATE behavioral_notes SET distilled_at = created_at")
        await world.db.connection.execute(
            "UPDATE behavioral_notes SET status = 'dismissed' WHERE id = ?", (dismissed,))
    await world.forget(session_id=sessions[0])
    left = {i: (status, at is None) for i, status, at in _query(
        api, "SELECT id, status, distilled_at FROM behavioral_notes")}
    assert left == {
        b: ("active", True), c: ("dismissed", False),
        d: ("active", False), other: ("active", False),  # it still supports the other one
    }


async def test_a_conversation_takes_all_its_reactions_with_it(api, world):
    ids = await _reactions(world)
    elsewhere = await _reactions(world)
    await world.forget(session_id=ids["chat"])
    left = {elsewhere[n] for n in ("tied", "by word", "other", "both", "alone", "opposed")}
    assert _behaviors(api) == left | {ids["opposed"]}
    for table in ("session_reviews", "review_failures"):
        assert _query(api, f"SELECT session_id FROM {table}") == [(elsewhere["chat"],)]


async def test_a_reaction_seen_since_the_preview_needs_a_new_one(api, world):
    ids = await _reactions(world)
    preview = await api.preview_forget(world.peer_id, note_id=ids["knee"].id)
    await world.observe(ids["chat"], ids["answer"], ids["said"])
    with pytest.raises(ValueError, match="not what the preview"):
        await api.forget(world.peer_id, note_id=ids["knee"].id, confirm_code=preview.confirm_code)
