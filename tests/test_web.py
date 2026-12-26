"""Tests for the web app: real stores and pipeline, stand-in models."""

import logging
import re
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mnemosyne.api import memory_api
from mnemosyne.config import COLBERT_TOKEN_DIM, EMBEDDING_DIM
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.llm import LLMProvider
from mnemosyne.pipeline.deriver import DeriverAPIError
from mnemosyne.pipeline.extraction import (
    Excerpt,
    Extraction,
    Reply,
    Source,
    build,
    read_points,
)
from mnemosyne.web import create_app
from mnemosyne.web.app import _show_log
from tests.fakes import extracted
from tests.reactions import infer, react

TOKEN = "test-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _words_to_rows(text: str, dim: int) -> np.ndarray:
    """One fixed random unit vector per word, so shared words mean similarity."""
    rows = []
    for word in re.findall(r"\w+", text.lower()) or ["_"]:
        row = np.random.default_rng(zlib.crc32(word.encode())).normal(size=dim)
        rows.append(row / np.linalg.norm(row))
    return np.array(rows, dtype=np.float32)


class _WordEmbedder:
    """Bag-of-words stand-in for the nomic model."""

    def embed_document(self, text: str) -> list[float]:
        total = _words_to_rows(text, EMBEDDING_DIM).sum(axis=0)
        return (total / np.linalg.norm(total)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_document(t) for t in texts]

    embed_query = embed_document


class _WordColBERT:
    """Stand-in for the pylate model; the real MaxSim scoring still runs."""

    def encode(self, texts: list[str], is_query: bool, convert_to_numpy: bool) -> list:
        return [_words_to_rows(t, COLBERT_TOKEN_DIM) for t in texts]


class _FakeDeriver:
    """Splits on ' and ' where the real one asks an LLM."""

    @classmethod
    def from_provider(cls, provider: LLMProvider, **_: object) -> "_FakeDeriver":
        return cls()

    async def extract(self, source: Source) -> Extraction:
        return extracted(source, *source.text.split(" and "))

    async def score(self, source: Source, excerpts: list[Excerpt]) -> list[dict]:
        return [{"durability": "permanent"} for _ in excerpts]

    async def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    """No network, no keys, no epsilon-greedy randomness."""
    for name in (
        "INWORLD_API_KEY", "TINKER_API_KEY", "NOUSRESEARCH_API_KEY", "GEMINI_API_KEY",
        "MNEMOSYNE_LLM_PROVIDER", "MNEMOSYNE_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)

    def _reranker() -> ColBERTReranker:
        reranker = ColBERTReranker()
        reranker._model = _WordColBERT()
        return reranker

    monkeypatch.setattr(memory_api, "create_reranker", _reranker)
    # No memory is swapped for a random one.
    monkeypatch.setattr("mnemosyne.refinement.antisycophancy.random.random", lambda: 1.0)


@pytest.fixture
def make_client(tmp_path):
    """Build a client over one data dir, so a second one simulates a restart."""
    def _make() -> TestClient:
        app = create_app(token=TOKEN, data_dir=str(tmp_path), embedder=_WordEmbedder())
        return TestClient(app, headers=AUTH)
    return _make


def _wait_for(client: TestClient, message_id: str) -> dict:
    """Wait until the worker is done with a message."""
    for _ in range(100):
        out = client.get(f"/api/remember/{message_id}").json()
        if out["status"] in ("completed", "dead_letter"):
            return out
        time.sleep(0.1)
    raise AssertionError(f"worker never finished: {out}")


def _remember(client: TestClient, text: str, **extra) -> dict:
    """Save text and wait for the worker."""
    res = client.post("/api/remember", json={"text": text, **extra})
    assert res.status_code == 202, res.text
    return _wait_for(client, res.json()["message_id"])


def _recall(client: TestClient, query: str) -> list[dict]:
    res = client.post("/api/recall", json={"query": query})
    assert res.status_code == 200, res.text
    return res.json()["results"]


def test_refuses_a_short_token(tmp_path):
    with pytest.raises(RuntimeError, match="at least"):
        create_app(token="short", data_dir=str(tmp_path))


def test_generates_a_private_token_once(tmp_path):
    create_app(data_dir=str(tmp_path / "data"))
    path = tmp_path / "data" / "access_token"
    token = path.read_text()
    assert len(token) >= 32
    assert path.stat().st_mode & 0o077 == 0
    create_app(data_dir=str(tmp_path / "data"))
    assert path.read_text() == token


def test_every_api_route_needs_the_token(make_client):
    with make_client() as client:
        routes = [
            ("GET", "/api/status"), ("GET", "/api/notes"), ("GET", "/api/remember/x"),
            ("POST", "/api/remember"), ("POST", "/api/recall"), ("POST", "/api/feedback"),
            ("GET", "/api/settings"), ("GET", "/api/settings/models"),
            ("POST", "/api/settings/key"), ("POST", "/api/settings/job"),
            ("POST", "/api/settings/nightly"), ("POST", "/api/dream"), ("POST", "/api/settle"),
            ("GET", "/api/guidelines"), ("POST", "/api/guidelines/dismiss"),
        ]
        for bad in ("", "Bearer wrong", f"Bearer {TOKEN}x", "Bearer é".encode()):
            for method, path in routes:
                res = client.request(method, path, headers={"Authorization": bad}, json={})
                assert res.status_code == 401, (method, path, bad)
        page = client.get("/", headers={"Authorization": ""})
        assert page.status_code == 200 and "Mnemosyne" in page.text
        assert client.get("/openapi.json").status_code == 404


def test_remember_recall_and_survive_restart(make_client):
    with make_client() as client:
        out = _remember(client, "Buddy the retriever loves swimming")
        assert out["status"] == "completed"
        assert [n["content"] for n in out["notes"]] == ["Buddy the retriever loves swimming"]
        _remember(client, "Shellfish gives me hives")

        top = _recall(client, "loves swimming?")[0]
        assert "Buddy" in top["note"]["content"]
        assert top["source"] == "both"
        assert top["scores"]["colbert_score"] > 0

    with make_client() as client:
        assert len(client.get("/api/notes").json()) == 2
        assert "Shellfish" in _recall(client, "shellfish")[0]["note"]["content"]


def test_correction_replaces_and_still_ranks_first(make_client):
    with make_client() as client:
        old = _remember(client, "Ana lives in Boston")["notes"][0]
        _remember(client, "Ana likes jazz")

        res = client.post("/api/feedback", json={
            "note_id": old["id"], "kind": "correction", "correction": "Ana lives in Denver",
        })
        assert res.json()["content"] == "Ana lives in Denver"

        found = [r["note"]["content"] for r in _recall(client, "where Ana lives")]
        assert found[0] == "Ana lives in Denver"
        assert "Ana lives in Boston" not in found


def test_thumbs_move_the_learned_value(make_client):
    with make_client() as client:
        note = _remember(client, "I run on Tuesdays")["notes"][0]
        body = {"note_id": note["id"], "kind": "thumbs_up"}
        assert client.post("/api/feedback", json=body).json()["q_value"] > 0


def test_bad_input_is_rejected(make_client):
    with make_client() as client:
        assert client.post("/api/remember", json={"text": "   "}).status_code == 422
        assert client.post("/api/remember", json={"text": "x" * 4001}).status_code == 422
        assert client.get("/api/remember/nope").status_code == 404
        missing = {"note_id": "nope", "kind": "thumbs_up"}
        assert client.post("/api/feedback", json=missing).status_code == 404
        note = _remember(client, "A fact")["notes"][0]
        blank = {"note_id": note["id"], "kind": "correction", "correction": " "}
        assert client.post("/api/feedback", json=blank).status_code == 422


@pytest.mark.parametrize("provider", ["inworld", "tinker"])
def test_with_a_key_messages_are_split_unless_verbatim(make_client, monkeypatch, provider):
    monkeypatch.setenv("MNEMOSYNE_LLM_PROVIDER", provider)
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "k")
    monkeypatch.setattr(memory_api, "Deriver", _FakeDeriver)
    with make_client() as client:
        assert client.get("/api/status").json() == {"can_extract": True}
        text = "I moved to Oslo and I adopted a cat"
        assert len(_remember(client, text)["notes"]) == 2
        assert [n["content"] for n in _remember(client, text, verbatim=True)["notes"]] == [text]


def test_a_failed_model_call_is_reported_then_retried_after_a_restart(
    make_client, monkeypatch
):
    monkeypatch.setenv("MNEMOSYNE_LLM_PROVIDER", "inworld")
    monkeypatch.setenv("INWORLD_API_KEY", "wrong")

    class _Rejected(_FakeDeriver):
        async def extract(self, source: Source) -> Extraction:
            raise DeriverAPIError("API returned non-retryable status 400", 400)

    monkeypatch.setattr("mnemosyne.pipeline.intake.DERIVE_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(memory_api, "Deriver", _Rejected)
    with make_client() as client:
        res = client.post("/api/remember", json={"text": "I moved to Oslo"})
        message_id = res.json()["message_id"]
        out = _wait_for(client, message_id)
        assert out["status"] == "dead_letter" and "400" in out["error"]

    monkeypatch.setattr(memory_api, "Deriver", _FakeDeriver)
    with make_client() as client:
        out = _wait_for(client, message_id)
        assert [n["content"] for n in out["notes"]] == ["I moved to Oslo"]


def test_messages_come_back_as_written_with_their_correction(make_client):
    html = 'My rent is <b>$1200</b> <img src=x onerror="alert(1)"> & "more"'
    with make_client() as client:
        note = _remember(client, html, timezone="Europe/Oslo")["notes"][0]
        _remember(client, "Grandma bakes bread")
        out = client.post("/api/recall", json={"query": "who bakes bread"}).json()
        assert len(out["results"]) == 2
        assert out["messages"] == []  # the notes shown say it all

        client.post("/api/feedback", json={
            "note_id": note["id"], "kind": "correction", "correction": "My rent is $1400",
        })
        found, = client.post("/api/recall", json={"query": "rent"}).json()["messages"]
        assert found["excerpt"] == html
        assert [n["content"] for n in found["replaced_by"]] == ["My rent is $1400"]
        assert found["followed_by"] is None and not found["is_excerpt"]

        # Whatever a message holds, the page may only ever add it as text.
        page = client.get("/").text
        for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert unsafe not in page


def test_the_timezone_is_stored_and_a_bad_one_loses_nothing(make_client):
    with make_client() as client:
        store = client.app.state.api._sqlite
        for sent, stored in (
            ("America/Los_Angeles", {"timezone": "America/Los_Angeles"}),
            ("Mars/Olympus", {}), ("../../etc/passwd", {}), ("", {}), (None, {}),
        ):
            message_id = client.post(
                "/api/remember", json={"text": "I run", "timezone": sent}
            ).json()["message_id"]
            message = client.portal.call(store.get_message, message_id)
            assert message.metadata == stored


def test_message_search_failing_still_returns_notes(make_client, monkeypatch):
    with make_client() as client:
        _remember(client, "I run on Tuesdays")

        async def _broken(*_: object, **__: object) -> None:
            raise RuntimeError("no index")

        monkeypatch.setattr(client.app.state.api, "search_messages", _broken)
        out = client.post("/api/recall", json={"query": "run"}).json()
        assert len(out["results"]) == 1 and out["messages"] == []


def test_a_restart_finishes_what_a_crash_cut_off(make_client):
    with make_client() as client:
        store = client.app.state.api._sqlite
        client.portal.call(store.close)  # the worker can finish nothing from here on
        client.portal.call(store.initialize)
        ids = [client.post("/api/remember", json={"text": f"fact {i}"}).json()["message_id"]
               for i in range(3)]
        _wait_for(client, ids[-1])
    with make_client() as client:  # as if killed while these were in hand
        store = client.app.state.api._sqlite

        async def _claim() -> None:
            async with store.transaction():
                await store._db.execute("UPDATE task_queue SET status = 'processing', attempts = 1")
        client.portal.call(_claim)
    with make_client() as client:
        for message_id in ids:
            assert len(_wait_for(client, message_id)["notes"]) == 1
        assert len(client.get("/api/notes").json()) == 3


def test_upgrade_without_a_key_then_with_one(make_client, tmp_path, monkeypatch):
    """A rewritten note waits, unharmed and unreported, until an LLM can redo it."""
    text = "I moved to Oslo and I adopted a cat"
    with closing(sqlite3.connect(tmp_path / "mnemosyne.db")) as db:
        db.executescript((Path(__file__).parent / "fixtures" / "version_1.sql").read_text())
        db.execute("DELETE FROM task_queue")
        db.execute(
            """INSERT INTO messages (id, session_id, peer_id, role, content)
               SELECT 'm', sessions.id, peers.id, 'user', ? FROM peers
               JOIN sessions ON sessions.peer_id = peers.id WHERE name = 'me' LIMIT 1""", (text,)
        )
        db.execute(
            """INSERT INTO notes (id, peer_id, session_id, source_message_id, content)
               SELECT 'n', peer_id, session_id, 'm', 'User lives in Oslo'
               FROM messages WHERE id = 'm'"""
        )
        db.commit()

    def _live(client: TestClient) -> set[str]:
        return {n["content"] for n in client.get("/api/notes").json() if not n["is_invalidated"]}

    with make_client() as client:
        store = client.app.state.api._sqlite
        for _ in range(100):
            if not client.portal.call(store.get_unindexed_message_ids) and client.post(
                "/api/recall", json={"query": "adopted"}
            ).json()["messages"]:
                break
            time.sleep(0.1)
        assert "User lives in Oslo" in _live(client)
        found = client.post("/api/recall", json={"query": "adopted"}).json()["messages"]
        assert text in [m["excerpt"] for m in found]
        # Nothing the page reads says that something failed or is stuck.
        assert client.get("/api/status").json() == {"can_extract": False}
        assert client.get("/api/remember/m").json()["error"] is None
        assert client.portal.call(store.list_dead_letter_tasks) == []

    monkeypatch.setenv("MNEMOSYNE_LLM_PROVIDER", "inworld")
    monkeypatch.setenv("INWORLD_API_KEY", "k")
    monkeypatch.setattr(memory_api, "Deriver", _FakeDeriver)
    with make_client() as client:
        assert _wait_for(client, "m")["status"] == "completed"
        live = _live(client)
        assert {"I moved to Oslo", "I adopted a cat"} <= live
        assert "User lives in Oslo" not in live


def test_recall_says_what_was_replaced_and_that_nothing_answers(make_client, monkeypatch):
    with make_client() as client:
        old = _remember(client, "My rent is $900")["notes"][0]
        new = _remember(client, "My rent is $1400")["notes"][0]
        api = client.app.state.api
        client.portal.call(api._sqlite.supersede_note, old["id"], new["id"], "My rent is $900")
        out = client.post("/api/recall", json={"query": "rent $900"}).json()
        assert [r["note"]["id"] for r in out["results"]] == [new["id"], old["id"]]
        assert out["results"][1]["replaced_on"] and not out["results"][0]["replaced_on"]
        assert out["results"][1]["conflict_days"] == out["results"][1]["replaced_parts"] == []
        assert all(not isinstance(v, (list, str)) for v in out["results"][1]["scores"].values())
        assert out["not_found"] is False

        retrieve = api._reflective.retrieve

        async def _nothing(*args, **kwargs):
            found = await retrieve(*args, **kwargs)
            return found.model_copy(update={"not_found": True, "is_complex": True})

        monkeypatch.setattr(api._reflective, "retrieve", _nothing)
        assert client.post("/api/recall", json={"query": "rent"}).json()["not_found"] is True


def test_a_tap_settles_an_unclear_word(make_client, monkeypatch):
    class _Unsure(_FakeDeriver):
        async def extract(self, source: Source) -> Extraction:
            could_be = {"the car": True, "the bike": True}
            points = read_points({"points": [{"in": "It's rusty", "word": "it", "could_be": could_be}]})
            notes = {1: {"quote": "I kept the bike"}, 2: {"quote": "It's rusty"}}
            return build(source, Reply(notes, points=points), failed=False)

    monkeypatch.setenv("INWORLD_API_KEY", "k")
    monkeypatch.setattr(memory_api, "Deriver", _Unsure)
    with make_client() as client:
        _, note = _remember(client, "I sold the car. I kept the bike. It's rusty.")["notes"]
        assert [m["text"] for m in note["unclear"][0]["meanings"]] == ["the car", "the bike"]
        hit = next(r for r in _recall(client, "is my bike rusty?") if r["note"]["id"] == note["id"])
        assert hit["unclear"][0]["answer"] is None and "unclear" not in hit["scores"]

        def _settle(**change) -> httpx.Response:
            return client.post("/api/settle", json={
                "note_id": note["id"], "word": "it", "answer": "the bike", **change,
            })

        assert _settle(note_id="nope").status_code == 404
        refused = _settle(answer="that one")
        assert refused.status_code == 422 and "does not say" in refused.json()["detail"]
        settled = _settle().json()
        assert settled["clear_text"] == "The bike's rusty" and settled["content"] == "It's rusty"
        assert settled["unclear"][0]["settled_by"] == "user"
        assert _settle(answer="the car").json()["clear_text"] == "The car's rusty"


async def test_an_agent_settles_through_the_api(tmp_path):
    api = memory_api.MemoryAPI(data_dir=str(tmp_path), embedder=_WordEmbedder())
    await api.initialize()
    peer = await api.create_peer("me")
    note = await api.add_note(peer.id, "she called again")
    settled = await api.settle_word(peer.id, note.id, "she", "my aunt Vi")
    assert settled.unclear[0].settled_by == "agent" and settled.clear_text == "my aunt Vi called again"
    found = await api.retrieve("did Vi call?", peer.id)
    assert found[0].note.id == note.id
    with pytest.raises(ValueError, match="no memory"):
        await api.settle_word("somebody else", note.id, "she", "my aunt Vi")
    await api.close()


# ── Forgetting ──────────────────────────────────────────────────────


def _forget(client: TestClient, **target) -> dict:
    """Look at the preview and confirm it."""
    preview = client.post("/api/forget/preview", json=target).json()
    return client.post("/api/forget", json={**target, "confirm_code": preview["confirm_code"]}).json()


def test_forget_shows_the_list_and_erases_what_was_confirmed(make_client):
    with make_client() as client:
        note, = _remember(client, "My knee hurts", verbatim=True)["notes"]
        preview = client.post("/api/forget/preview", json={"note_id": note["id"]}).json()
        assert [w["words"] for w in preview["words"]] == ["My knee hurts"]
        assert preview["conversation"] is None  # only the app's own running one
        assert len(client.get("/api/notes").json()) == 1
        out = _forget(client, note_id=note["id"])
        assert out["report"]["is_finished"] and out["report"]["not_erased"]
        assert client.get("/api/notes").json() == []
        found = client.post("/api/recall", json={"query": "knee"}).json()
        assert found["results"] == found["messages"] == []


def test_forget_answers_with_the_new_list_when_it_changed(make_client):
    with make_client() as client:
        note, = _remember(client, "My knee hurts", verbatim=True)["notes"]
        out = client.post("/api/forget", json={"note_id": note["id"], "confirm_code": "old"})
        assert out.status_code == 200
        assert out.json()["changed"]["notes"][0]["note_id"] == note["id"]
        assert len(client.get("/api/notes").json()) == 1


def test_forget_errors_reach_the_page(make_client):
    with make_client() as client:
        res = client.post("/api/forget/preview", json={"note_id": "nope"})
        assert res.status_code == 422 and "no memory 'nope'" in res.json()["detail"]
        assert client.post("/api/forget/preview", json={}).status_code == 422
        client.headers.pop("authorization")
        assert client.post("/api/forget/preview", json={"note_id": "x"}).status_code == 401
        assert client.post("/api/forget", json={"note_id": "x", "confirm_code": "x"}).status_code == 401


def test_the_app_goes_on_when_its_own_conversation_is_forgotten(make_client):
    with make_client() as client:
        _remember(client, "My knee hurts", verbatim=True)
        session_id = client.app.state.session_id
        assert _forget(client, session_id=session_id)["report"]["messages_deleted"] == 1
        assert client.app.state.session_id != session_id
        note, = _remember(client, "I row", verbatim=True)["notes"]
        assert [n["id"] for n in client.get("/api/notes").json()] == [note["id"]]
    with make_client() as client:
        assert len(client.get("/api/notes").json()) == 1


def test_a_memory_of_an_imported_conversation_offers_to_forget_all_of_it(make_client, tmp_path):
    with make_client() as client:
        note, = _remember(client, "My knee hurts", verbatim=True)["notes"]
        session_id = client.app.state.session_id
        with closing(sqlite3.connect(tmp_path / "mnemosyne.db")) as db:
            db.execute("""UPDATE sessions SET source = 'claude', source_id = 'c',
                          metadata = '{"title": "Knees"}' WHERE id = ?""", (session_id,))
            db.commit()
        preview = client.post("/api/forget/preview", json={"note_id": note["id"]}).json()
        assert preview["conversation"] == {"session_id": session_id, "title": "Knees"}
        shown, = client.get("/api/notes").json()
        assert (shown["title"], shown["outcome"]) == ("Knees", None)
        assert _recall(client, "knee")[0]["title"] == "Knees"


def test_guidelines_are_shown_with_their_reactions_and_can_be_dismissed(make_client):
    with make_client() as client:
        state = client.app.state

        async def _learn() -> str:
            db = state.api._sqlite
            behind = [await react(db, state.peer_id, context=c) for c in ("coding", "planning")]
            rule = await infer(db, state.peer_id, "The user prefers short answers", behind)
            await state.api._behavior.refresh_guidelines(state.peer_id)
            return rule

        assert client.get("/api/guidelines").json() == []
        rule = client.portal.call(_learn)
        shown, = client.get("/api/guidelines").json()
        assert (shown["text"], shown["sessions"], shown["contexts"]) == (
            "The user prefers short answers", 2, ["coding", "planning"])
        assert shown["supports"][0].items() >= {
            "agent_said": "A long answer", "you_said": "That is too long", "is_quote": True}.items()
        assert client.post("/api/guidelines/dismiss", json={"behavior_id": "x"}).status_code == 404
        res = client.post("/api/guidelines/dismiss", json={"behavior_id": rule})
        assert (res.status_code, res.json()) == (200, [])
        assert client.get("/api/guidelines").json() == []


def test_the_log_is_shown_unless_the_program_set_it_up(monkeypatch):
    package = logging.getLogger("mnemosyne")
    monkeypatch.setattr(package, "handlers", [])
    monkeypatch.setattr(package, "level", logging.NOTSET)
    monkeypatch.setattr(package, "propagate", False)  # as if nothing were set up above it
    _show_log()
    _show_log()
    assert len(package.handlers) == 1 and package.isEnabledFor(logging.INFO)
    own = [logging.NullHandler()]
    monkeypatch.setattr(package, "handlers", own)
    _show_log()
    assert package.handlers == own
