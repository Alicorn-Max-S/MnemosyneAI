"""Tests for the web app: real stores and pipeline, stand-in models."""

import gc
import logging
import re
import time
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mnemosyne.api import memory_api
from mnemosyne.config import COLBERT_TOKEN_DIM, EMBEDDING_DIM
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.llm import LLMProvider
from mnemosyne.pipeline.deriver import DeriverAPIError
from mnemosyne.web import create_app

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

    async def extract(self, user_message: str, preceding_turns: list[dict]) -> list[dict]:
        return [{"text": part} for part in user_message.split(" and ")]

    async def score(self, notes: list[dict]) -> list[dict]:
        return [{**n, "durability": "permanent"} for n in notes]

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
    monkeypatch.setattr("mnemosyne.refinement.antisycophancy.ANTISYC_EPSILON", 0.0)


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
            ("POST", "/api/settings/nightly"), ("POST", "/api/dream"),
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
        async def extract(self, user_message: str, preceding_turns: list[dict]) -> list[dict]:
            raise DeriverAPIError("API returned non-retryable status 401")

    monkeypatch.setattr("mnemosyne.pipeline.intake.DERIVE_MAX_ATTEMPTS", 1)
    # A captured log record would keep the exception, and through its traceback the
    # first app's vector store, alive and locked. A real restart ends the process.
    monkeypatch.setattr(logging.getLogger("mnemosyne.pipeline.worker"), "disabled", True)
    monkeypatch.setattr(memory_api, "Deriver", _Rejected)
    with make_client() as client:
        res = client.post("/api/remember", json={"text": "I moved to Oslo"})
        message_id = res.json()["message_id"]
        out = _wait_for(client, message_id)
        assert out["status"] == "dead_letter" and "401" in out["error"]
    gc.collect()

    monkeypatch.setattr(memory_api, "Deriver", _FakeDeriver)
    with make_client() as client:
        out = _wait_for(client, message_id)
        assert [n["content"] for n in out["notes"]] == ["I moved to Oslo"]
