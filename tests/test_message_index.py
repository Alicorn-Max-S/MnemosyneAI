"""Search over raw messages: nothing said is lost, and a correction comes first."""

import pytest

from mnemosyne.api import memory_api
from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.models import MessageResult, NewNote
from mnemosyne.pipeline.message_index import chunk_spans
from mnemosyne.utils.quotes import opens_like_a_correction
from tests.fakes import FakeColBERT, FakeEmbedder


@pytest.fixture
async def api(tmp_path, monkeypatch):
    """A MemoryAPI without any LLM key, on stand-in models."""
    for name in ("INWORLD_API_KEY", "TINKER_API_KEY", "NOUSRESEARCH_API_KEY",
                 "GEMINI_API_KEY", "MNEMOSYNE_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(memory_api, "create_reranker", FakeColBERT)
    api = MemoryAPI(str(tmp_path / "data"), embedder=FakeEmbedder())
    await api.initialize()
    yield api
    await api.close()


class _Chat:
    """One person's session, a message per day from 1 June 2026."""

    def __init__(self, api: MemoryAPI, peer_id: str, session_id: str) -> None:
        self.api, self.peer_id, self.session_id = api, peer_id, session_id
        self.day = 0

    async def say(self, text: str, notes: bool = False, **kwargs) -> str:
        """Store a message, by default without notes, as if the Extractor skipped it."""
        self.day += 1
        kwargs.setdefault("created_at", f"2026-06-{self.day:02d}T12:00:00Z")
        if notes:
            return await self.api.submit_message(
                self.session_id, self.peer_id, text, verbatim=True, **kwargs
            )
        kwargs.setdefault("role", "user")
        role = kwargs.pop("role")
        return (await self.api.add_message(
            self.session_id, self.peer_id, role, text, **kwargs
        )).id

    async def index(self) -> None:
        """Run every waiting task."""
        worker = self.api.create_worker()
        while await worker.run_once():
            pass

    async def ask(self, question: str, **kwargs) -> list[MessageResult]:
        """Search the messages."""
        return await self.api.search_messages(question, self.peer_id, **kwargs)


@pytest.fixture
async def chat(api) -> _Chat:
    """A person with an open session."""
    peer = await api.create_peer("me")
    return _Chat(api, peer.id, (await api.start_session(peer.id)).id)


# ── A correction is always directly above what it corrects ──────────


async def test_a_correction_from_the_button_is_attached(api, chat):
    message_id = await chat.say("My rent is $1200 a month", notes=True)
    await chat.index()
    (note,) = await api._sqlite.get_notes_from_message(message_id)
    correction = await api.record_feedback(
        chat.peer_id, chat.session_id, [note.id], "correction", "My rent is $1400 a month"
    )
    (found,) = await chat.ask("how much is my rent")
    assert found.message_id == message_id
    assert found.excerpt == "My rent is $1200 a month"  # shown as it was written
    assert [n.id for n in found.replaced_by] == [correction.id]
    assert found.followed_by is None


async def test_a_corrected_paraphrase_belongs_to_its_message(api, chat):
    """The old Extractor's words are not in the message, but the note knows its source."""
    message_id = await chat.say("we pay twelve hundred in rent")
    note, = await api._sqlite.create_notes(  # NoteWriter would refuse it today
        chat.peer_id, [NewNote(content="User's rent is $1200")], source_message_id=message_id
    )
    correction = await api.record_feedback(
        chat.peer_id, None, [note.id], "correction", "It is $1400"
    )
    (found,) = await chat.ask("rent")
    assert [n.id for n in found.replaced_by] == [correction.id]


async def test_a_chain_of_corrections_leads_to_the_newest(api, chat):
    message_id = await chat.say("I live in Berlin", notes=True)
    await chat.index()
    (note,) = await api._sqlite.get_notes_from_message(message_id)
    for city in ("Munich", "Hamburg"):
        note = await api.record_feedback(
            chat.peer_id, None, [note.id], "correction", f"I live in {city}"
        )
    (found,) = await chat.ask("Berlin")
    assert [n.content for n in found.replaced_by] == ["I live in Hamburg"]


async def test_other_messages_with_the_corrected_words(api, chat):
    earlier = await chat.say("As you know, I live in Berlin, near the zoo")
    source = await chat.say("I live in Berlin", notes=True)
    await chat.index()
    (note,) = await api._sqlite.get_notes_from_message(source)
    await api.record_feedback(chat.peer_id, None, [note.id], "correction", "I live in Munich")
    # Said again after the correction, the words are true again.
    again = await chat.say("I live in Berlin once more", created_at="2099-01-01T00:00:00Z")
    found = {m.message_id: bool(m.replaced_by) for m in await chat.ask("Berlin")}
    assert found == {earlier: True, source: True, again: False}


async def test_a_short_corrected_note_marks_only_its_own_message(api, chat):
    source = await chat.say("Yes", notes=True)
    await chat.index()
    (note,) = await api._sqlite.get_notes_from_message(source)
    await api.record_feedback(chat.peer_id, None, [note.id], "correction", "Not at all")
    other = await chat.say("yes I like walnuts", created_at="2026-05-01T00:00:00Z")
    (found,) = [m for m in await chat.ask("walnuts") if m.message_id == other]
    assert found.replaced_by == []


async def test_a_short_typed_correction_is_placed_above(chat):
    """It shares no word with the question, so no ranking could do this."""
    message_id = await chat.say("My rent is $1200 a month")
    await chat.say("The weather is lovely")
    correction = await chat.say("no, it's $1400")
    await chat.index()
    found = [m for m in await chat.ask("how much rent do I pay each month", limit=1)]
    assert [m.message_id for m in found] == [message_id]
    assert found[0].followed_by.message_id == correction
    assert found[0].followed_by.excerpt == "no, it's $1400"
    assert found[0].replaced_by == []  # a guess is never called a correction


async def test_a_typed_correction_the_search_also_found_is_listed_once(chat):
    message_id = await chat.say("My rent is $1200")
    correction = await chat.say("Actually, my rent is rent of $1400 rent")
    await chat.index()
    found = await chat.ask("rent")
    assert [m.message_id for m in found] == [message_id]
    assert found[0].followed_by.message_id == correction


async def test_a_real_replacement_makes_the_guess_unnecessary(api, chat):
    message_id = await chat.say("My rent is $1200 a month", notes=True)
    await chat.say("no, it's $1400")
    await chat.index()
    (note,) = await api._sqlite.get_notes_from_message(message_id)
    await api.record_feedback(chat.peer_id, None, [note.id], "correction", "Rent is $1400")
    found = {m.message_id: m for m in await chat.ask("monthly rent a month")}[message_id]
    assert found.replaced_by and found.followed_by is None


async def test_a_typed_correction_taken_back_by_the_next(chat):
    message_id = await chat.say("My rent is $1200 a month")
    second = await chat.say("no, it's $1400")
    third = await chat.say("actually $1500")
    await chat.index()
    found = {m.message_id: m for m in await chat.ask("rent month", limit=5)}[message_id]
    assert found.followed_by.message_id == second
    assert found.followed_by.followed_by.message_id == third


async def test_only_the_next_few_messages_can_follow_up(chat):
    message_id = await chat.say("My rent is $1200 a month")
    for i in range(3):
        await chat.say(f"unrelated thing number {i}")
    await chat.say("no, it's $1400")
    found = {m.message_id: m for m in await chat.ask("rent month")}[message_id]
    assert found.followed_by is None


@pytest.mark.parametrize(("text", "opens"), [
    ("no, it's $1400", True), ("No it’s Tuesday", True), ("Actually, make that two", True),
    ("I meant the red one", True), ("Oops wrong day", True), ('"No, Thursday"', True),
    ("no one came to my party", False), ("No problem at all", False),
    ("nothing to add", False), ("I actually like it", False), ("Notes from today", False),
])
def test_correction_openings(text, opens):
    assert opens_like_a_correction(text) is opens


async def test_a_newer_restatement_goes_above(chat):
    old = await chat.say("My rent is $1200 a month rent rent")
    new = await chat.say("My rent is $1400 a month")
    await chat.say("I love my garden")
    await chat.index()
    found = [m.message_id for m in await chat.ask("rent")]
    assert found.index(new) < found.index(old)
    # It is found among all candidates, not just among those shown.
    assert [m.message_id for m in await chat.ask("rent", limit=1)] == [new]


# ── Finding messages ────────────────────────────────────────────────


async def test_found_by_keyword_at_once_and_by_vector_after_its_task(api, chat):
    message_id = await chat.say("The plumber found mold behind the bathtub")
    assert [m.message_id for m in await chat.ask("bathtubs?")] == [message_id]
    assert await api._message_search._by_meaning("bathtub", chat.peer_id, []) == {}
    await chat.index()
    (chunk,) = (await api._message_search._by_meaning("bathtub", chat.peer_id, [])).values()
    assert chunk[0] == message_id


async def test_shows_the_part_of_a_long_message_that_matches(chat):
    filler = "We talked about the garden and the weather for quite a while. " * 20
    text = f"{filler}\nMy locker code is walrus. {filler}"
    await chat.say(text)
    (found,) = await chat.ask("walrus")
    assert "My locker code is walrus." in found.excerpt
    assert found.excerpt in text and found.is_excerpt and len(found.excerpt) <= 1000


async def test_what_a_returned_note_says_is_left_out(api, chat):
    message_id = await chat.say("I play the cello", notes=True)
    other = await chat.say("My cello needs new strings")
    await chat.index()
    notes = await api._sqlite.get_notes_from_message(message_id)
    assert {m.message_id for m in await chat.ask("cello")} == {message_id, other}
    assert [m.message_id for m in await chat.ask("cello", exclude=notes)] == [other]


async def test_assistant_messages_are_stored_and_never_indexed(api, chat):
    await chat.say("Your cello teacher is on holiday", role="assistant")
    await chat.index()
    assert await chat.ask("cello teacher") == []
    # Also after a rebuild, which reads every row behind the index.
    await api._sqlite._db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
    assert await chat.ask("cello teacher") == []


async def test_other_people_are_never_found(api, chat):
    await chat.say("My cello is old")
    await chat.index()
    other = await api.create_peer("other")
    assert await api.search_messages("cello", other.id) == []


async def test_the_keyword_index_follows_edits_and_deletes(api, chat):
    message_id = await chat.say("My cello is old")
    db = api._sqlite._db
    await db.execute("UPDATE messages SET content = 'My piano is old' WHERE id = ?", (message_id,))
    assert await chat.ask("cello") == []
    assert len(await chat.ask("piano")) == 1
    await db.execute("DELETE FROM messages WHERE id = ?", (message_id,))
    assert await chat.ask("piano") == []


async def test_indexing_twice_leaves_one_set_of_chunks(api, chat):
    await chat.say("One sentence. " * 200)
    await chat.index()
    count = "SELECT COUNT(*) FROM message_chunks"
    (before,), = await (await api._sqlite._db.execute(count)).fetchall()
    await api._sqlite._db.execute(
        "UPDATE task_queue SET status = 'pending' WHERE task_type = 'index_message'"
    )
    await chat.index()
    (after,), = await (await api._sqlite._db.execute(count)).fetchall()
    assert before == after == 3


async def test_a_message_that_never_got_a_task_is_made_up_for(api, chat):
    """An older version, or the store alone, saves messages without one."""
    await api._sqlite.add_message(chat.session_id, chat.peer_id, "user", "My cello is old")
    await api._sqlite.add_message(chat.session_id, chat.peer_id, "assistant", "I see")
    for _ in range(2):  # the second start finds the task already waiting
        await api._recover()
    assert len(await api._sqlite.get_unindexed_message_ids()) == 0
    await chat.index()
    await api._recover()
    cursor = await api._sqlite._db.execute("SELECT status FROM task_queue")
    assert [row[0] for row in await cursor.fetchall()] == ["completed"]
    assert await api._message_search._by_meaning("cello", chat.peer_id, [])


async def test_external_text_is_labelled_and_makes_no_note(api, chat):
    message_id = await chat.say("Quarterly revenue rose", notes=True, trust="external")
    await chat.index()
    (found,) = await chat.ask("revenue")
    assert (found.message_id, found.trust) == (message_id, "external")
    assert await api.list_notes(chat.peer_id) == []


@pytest.mark.parametrize("question", ["", "  ", "?!", "who am I", '"unclosed AND (', "a* NEAR"])
async def test_odd_questions(chat, question):
    await chat.say("My cello is old")
    await chat.index()
    await chat.ask(question)


# ── Chunks ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("text", [
    "Short.",
    "One sentence. " * 300,
    "word " * 900,  # one sentence without an end
    "x" * 3500,  # not even a space
    "First.\n\n\nSecond line\n" + "ab cd " * 400 + "! Last? Yes",
    "No end here", "  lead and trail  ", "。".join(["文" * 300] * 5),
])
def test_chunks_cover_the_message(text):
    spans = chunk_spans(text)
    assert "".join(text[start:end] for start, end in spans) == text
    assert all(0 < end - start <= 1000 for start, end in spans)


def test_chunks_end_with_a_sentence():
    text = "This is one whole sentence. " * 100
    for start, end in chunk_spans(text):
        assert text[start:end].startswith("This") and text[start:end].endswith(". ")
