"""Importing: old stays old, twice is once, and the running app is left alone."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mnemosyne.api import memory_api
from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import IMPORT_TASK_PRIORITY, SQLITE_DB_NAME
from mnemosyne.importer import runner as runner_module
from mnemosyne.importer.__main__ import main
from mnemosyne.importer.runner import ImportRunner
from mnemosyne.llm.usage import add_usage
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.utils.timestamps import to_timestamp
from tests.fakes import FakeColBERT, FakeEmbedder, extracted

_CLAUDE = Path(__file__).parent / "fixtures" / "claude_export.json"


class _Model:
    """Makes one note of each message, all with the same labels."""

    async def extract(self, source):
        return extracted(source, source.text)

    async def score(self, source, excerpts):
        return [{"emotional_weight": 0.5} for _ in excerpts]


@pytest.fixture
async def api(tmp_path, monkeypatch):
    """A running memory with a model, on stand-ins and the real stores."""
    for name in ("INWORLD_API_KEY", "TINKER_API_KEY", "NOUSRESEARCH_API_KEY",
                 "GEMINI_API_KEY", "MNEMOSYNE_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(memory_api, "create_reranker", FakeColBERT)
    # No memory is swapped for a random one.
    monkeypatch.setattr("mnemosyne.refinement.antisycophancy.random.random", lambda: 1.0)
    api = MemoryAPI(str(tmp_path / "data"), embedder=FakeEmbedder())
    await api.initialize()
    api._deriver = _Model()
    yield api
    await api.close()


@pytest.fixture
async def peer_id(api) -> str:
    """The person the app shows."""
    return (await api.create_peer("me")).id


async def _work(api: MemoryAPI) -> None:
    """Let the app's worker empty the queue."""
    worker = api.create_worker()
    while await worker.run_once():
        pass


def _lines(path: Path, *messages: tuple[str, str, str, datetime]) -> Path:
    """Write (conversation, role, text, time) as a .jsonl export."""
    path.write_text("".join(
        json.dumps({"conversation_id": c, "role": r, "content": t, "created_at": at.isoformat()}) + "\n"
        for c, r, t, at in messages
    ))
    return path


def _query(api: MemoryAPI, sql: str) -> list[tuple]:
    """Read the database from outside."""
    with closing(sqlite3.connect(Path(api.data_dir, SQLITE_DB_NAME))) as db:
        return db.execute(sql).fetchall()


# ── Old stays old ───────────────────────────────────────────────────


async def test_what_was_said_18_months_ago_is_18_months_old(api, peer_id, tmp_path):
    now = datetime.now(UTC)
    long_ago, last_week = now - timedelta(days=548), now - timedelta(days=7)
    # Below 100 memories nothing decays, and every strength would be 1.0.
    for i in range(150):
        await api._sqlite.create_note(peer_id, f"filler {i}", is_buffered=False)
    path = _lines(
        tmp_path / "chat.jsonl",
        ("new", "user", "The harbour crane is painted green", last_week),
        ("old", "user", "The harbour crane is painted yellow", long_ago),
        ("old", "assistant", "A bright colour.", long_ago + timedelta(seconds=9)),
    )
    await ImportRunner(api._sqlite).run(path, "jsonl", peer_id)
    await _work(api)

    said = to_timestamp(long_ago)
    session = await api._sqlite.find_imported(peer_id, "jsonl", "old")
    question, answer = await api._sqlite.get_messages(session.id)
    (note,) = await api._sqlite.get_notes_from_message(question.id)
    assert session.started_at == question.created_at == note.created_at == said
    assert session.ended_at == answer.created_at == to_timestamp(long_ago + timedelta(seconds=9))

    found = {r.note.content.split()[-1]: r for r in
             await api.retrieve("which colour is the harbour crane painted", peer_id)}
    old, new = found["yellow"], found["green"]
    assert old.note.importance == new.note.importance > 0  # only the age differs
    assert old.decay_strength < new.decay_strength * 0.95  # age only nudges
    assert old.score < new.score


async def test_dates_are_worked_out_from_when_and_where_it_was_said(api, peer_id):
    seen = []

    class _Looks(_Model):
        async def extract(self, source):
            seen.append(source.sent_at)
            return await super().extract(source)

    api._deriver = _Looks()
    await ImportRunner(api._sqlite, "America/New_York").run(_CLAUDE, None, peer_id, limit=1)
    await _work(api)
    assert [f"{at:%Y-%m-%d %H:%M}" for at in seen] == ["2026-12-20 05:00"]


# ── What is written ─────────────────────────────────────────────────


async def test_conversations_are_written_oldest_first_with_their_tasks(api, peer_id):
    report = await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    assert _query(api, "SELECT source_id FROM sessions ORDER BY rowid") == [
        ("conv-lighthouse",), ("conv-old-format",), ("conv-bad-message",)]
    assert _query(api, "SELECT source_id FROM messages ORDER BY rowid") == [
        ("l1",), ("l2",), ("l3",), ("l4",), ("o1",), ("b1",)]
    # Assistant messages are kept for context, and nothing is made of them.
    assert _query(api, """SELECT task_type, priority, COUNT(*) FROM task_queue
                          GROUP BY task_type, priority""") == [
        ("derive", IMPORT_TASK_PRIORITY, 4), ("index_message", IMPORT_TASK_PRIORITY, 4)]
    assert _query(api, "SELECT DISTINCT role, trust FROM messages ORDER BY role") == [
        ("assistant", "agent"), ("user", "user")]
    assert (report.found, report.conversations, report.without_user_text) == (5, 3, 2)
    assert (report.messages["user"], report.messages["assistant"], report.empty_messages) == (4, 2, 2)


async def test_live_messages_go_before_imported_ones(api, peer_id):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    session = await api.start_session(peer_id)
    live = await api.submit_message(session.id, peer_id, "I row")
    worker = api.create_worker()
    await worker.run_once()
    assert [n.source_message_id for n in await api.list_notes(peer_id)] == [live]


async def test_imported_words_pass_the_same_checks(api, peer_id):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    notes = await api.list_notes(peer_id)
    assert {n.content for n in notes} == {
        "I collect model lighthouses", "I have twelve of them", "I play the bassoon",
        "I only drink green tea"}
    for note in notes:
        message = await api._sqlite.get_message(note.source_message_id)
        assert message.content[note.source_start:note.source_end] == note.content
        assert note.zvec_id and message.role == "user"
    assert (await api.search_messages("bassoon", peer_id))[0].excerpt == "I play the bassoon"


async def test_the_title_is_never_searched_or_taken_for_the_users_words(api, peer_id):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    session = await api._sqlite.find_imported(peer_id, "claude", "conv-lighthouse")
    assert session.metadata == {"title": "Lighthouse holiday"}
    assert await api.search_keyword("holiday", peer_id) == []
    assert _query(api, """SELECT COUNT(*) FROM task_queue WHERE payload LIKE '%holiday%'""") == [(0,)]


async def test_limit_takes_the_newest(api, peer_id):
    report = await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id, limit=1)
    assert report.conversations == 1
    assert _query(api, "SELECT source_id FROM sessions") == [("conv-bad-message",)]


# ── Again, further, and not again ───────────────────────────────────


async def test_the_same_export_twice_adds_nothing(api, peer_id):
    everything = "SELECT (SELECT COUNT(*) FROM sessions), (SELECT COUNT(*) FROM messages), " \
                 "(SELECT COUNT(*) FROM task_queue), (SELECT COUNT(*) FROM notes)"
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    before = _query(api, everything)
    report = await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    assert _query(api, everything) == before
    assert (report.conversations, report.unchanged, report.requests) == (0, 3, 0)


async def test_a_newer_export_adds_only_what_is_new(api, peer_id, tmp_path):
    start = datetime(2025, 7, 1, tzinfo=UTC)
    first = [("a", "user", "I bake bread", start), ("a", "assistant", "Rye?", start + timedelta(1))]
    more = [("a", "user", "Yes, rye", start + timedelta(2)), ("b", "user", "I juggle", start)]
    await ImportRunner(api._sqlite).run(_lines(tmp_path / "1.jsonl", *first), None, peer_id)
    report = await ImportRunner(api._sqlite).run(_lines(tmp_path / "2.jsonl", *first, *more), None, peer_id)
    session = await api._sqlite.find_imported(peer_id, "jsonl", "a")
    messages = await api._sqlite.get_messages(session.id)
    assert [m.content for m in messages] == ["I bake bread", "Rye?", "Yes, rye"]
    assert session.ended_at == messages[-1].created_at
    assert (report.conversations, report.continued, report.messages["user"]) == (1, 1, 2)
    (task,) = _query(api, "SELECT payload FROM task_queue WHERE task_type = 'derive' "
                          "AND payload LIKE '%Yes, rye%'")
    assert [t["content"] for t in json.loads(task[0])["preceding_turns"]] == ["I bake bread", "Rye?"]


async def test_an_import_that_is_cut_off_leaves_whole_conversations(api, peer_id, monkeypatch):
    real, calls = runner_module.ingest_message, 0

    async def _dies(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 6:  # in the third conversation
            raise KeyboardInterrupt
        return await real(*args, **kwargs)

    monkeypatch.setattr(runner_module, "ingest_message", _dies)
    with pytest.raises(KeyboardInterrupt):
        await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    assert _query(api, "SELECT COUNT(*) FROM sessions") == [(2,)]
    assert _query(api, "SELECT COUNT(*) FROM messages") == [(5,)]
    monkeypatch.undo()
    report = await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    assert (report.conversations, report.unchanged) == (1, 2)
    assert _query(api, "SELECT COUNT(*) FROM messages") == [(6,)]


async def test_a_forgotten_conversation_stays_forgotten(api, peer_id):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    session = await api._sqlite.find_imported(peer_id, "claude", "conv-lighthouse")
    preview = await api.preview_forget(peer_id, session_id=session.id)
    assert preview.title == "Lighthouse holiday" and len(preview.notes) == 2
    assert any("export" in place.what for place in preview.not_erased)
    await api.forget(peer_id, session_id=session.id, confirm_code=preview.confirm_code)
    report = await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    assert (report.forgotten, report.conversations, report.unchanged) == (1, 0, 2)
    assert await api.search_keyword("lighthouses", peer_id) == []
    # Somebody else's import is their own business.
    other = await api.create_peer("other")
    assert (await ImportRunner(api._sqlite).run(_CLAUDE, "claude", other.id)).conversations == 3


async def test_a_forgotten_sentence_does_not_come_back_either(api, peer_id):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    (note,) = [n for n in await api.list_notes(peer_id) if "bassoon" in n.content]
    preview = await api.preview_forget(peer_id, note_id=note.id)
    await api.forget(peer_id, note_id=note.id, confirm_code=preview.confirm_code)
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    await _work(api)
    assert await api.search_keyword("bassoon", peer_id) == []
    assert "bassoon" not in str(await api.search_messages("bassoon", peer_id))


async def test_a_message_edited_since_is_kept_and_counted(api, peer_id, tmp_path):
    await ImportRunner(api._sqlite).run(_CLAUDE, "claude", peer_id)
    raw = json.loads(_CLAUDE.read_text())
    later = dict(raw[0]["chat_messages"][-2], uuid="l3-new", created_at="2025-06-21T09:00:00Z")
    raw[0]["chat_messages"].append(later)
    (tmp_path / "conversations.json").write_text(json.dumps(raw))
    report = await ImportRunner(api._sqlite).run(tmp_path / "conversations.json", None, peer_id)
    assert (report.continued, report.outdated_messages, report.messages["user"]) == (1, 2, 1)


# ── Next to the running app ─────────────────────────────────────────


async def test_it_runs_while_the_app_holds_zvec_and_never_loads_it(api, peer_id):
    # `api` has the Zvec folder open in this process.
    code = ("import sys; from mnemosyne.importer.__main__ import main; code = main(sys.argv[1:]); "
            "print('LOADED', sorted({m.split('.')[0] for m in sys.modules} "
            "& {'zvec', 'torch', 'sentence_transformers', 'onnxruntime'})); sys.exit(code)")
    done = subprocess.run(
        [sys.executable, "-c", code, str(_CLAUDE), "--data-dir", api.data_dir],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "LOADED []" in done.stdout
    assert "Lighthouse" not in done.stdout + done.stderr
    # The same person as in the app, and the app's worker takes the messages up.
    assert len(await api.list_peers()) == 1
    await _work(api)
    assert len(await api.list_notes(peer_id)) == 4


# ── The command ─────────────────────────────────────────────────────


def test_a_dry_run_counts_and_writes_nothing(tmp_path, capsys):
    folder = tmp_path / "data"
    assert main([str(_CLAUDE), "--dry-run", "--data-dir", str(folder)]) == 0
    out = capsys.readouterr().out
    assert not folder.exists()
    assert "nothing was written" in out and "2025-06-20" in out and "2026-12-20" in out
    assert "Lighthouse" not in out and "bassoon" not in out
    counts = {line[2:46].strip(): line[46:].strip() for line in out.splitlines()[1:]}
    assert counts["conversations to import"] == "3" and counts["your messages to import"] == "4"
    assert counts["model calls to extract and score"] == "8"


def test_the_command_refuses_what_it_cannot_read(tmp_path, capsys):
    assert main([str(tmp_path / "gone.zip"), "--data-dir", str(tmp_path / "data")]) == 1
    assert "Nothing was imported" in capsys.readouterr().err
    for wrong in (["--timezone", "Mars/Olympus"], ["--limit", "0"], ["--source", "icq"]):
        with pytest.raises(SystemExit):
            main([str(_CLAUDE), *wrong])


def test_the_default_person_is_the_one_the_app_shows(tmp_path):
    assert main([str(_CLAUDE), "--data-dir", str(tmp_path)]) == 0
    with closing(sqlite3.connect(tmp_path / SQLITE_DB_NAME)) as db:
        assert db.execute("SELECT name FROM peers").fetchall() == [("me",)]


async def test_a_message_logs_its_tokens_also_when_it_fails(api, caplog):
    class _Pays:
        async def extract(self, source):
            add_usage("extract", {"usage": {"prompt_tokens": 40, "completion_tokens": 2}})
            raise RuntimeError("no")

    api._deriver = _Pays()
    peer = await api.create_peer("me")
    session = await api.start_session(peer.id)
    await ingest_message(session.id, peer.id, "user", "I like tea", api._sqlite)
    with caplog.at_level("INFO", logger="mnemosyne"):
        await api.create_worker().run_once()
    assert any(m.startswith("Tokens of task") and m.endswith("extract 1 call 40 in 2 out") for m in caplog.messages)
