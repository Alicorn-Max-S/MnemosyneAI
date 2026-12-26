"""Deterministic stand-ins for the embedding model, vector store, and ColBERT.

They run without downloading a model. Texts are similar when they share words,
which is enough geometry to exercise ranking, dedup, and correction end to end.
"""

import hashlib
import json
import re

import numpy as np

from mnemosyne.behavior.prompts import (
    CHECK_PROMPT,
    DISTILL_PROMPT,
    MATCH_PROMPT,
    REACTION_CHECK_PROMPT,
    REVIEW_PROMPT,
)
from mnemosyne.config import COLBERT_TOKEN_DIM, EMBEDDING_DIM
from mnemosyne.dreamer.prompts import (
    MISSED_LIMIT_PROMPT,
    RELATION_PROMPT,
    STATEMENT_PROMPT,
    VERIFY_PROMPT,
)
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.pipeline.extraction import Extraction, Reply, Source, build


# What the second call says of a statement that follows from its quotes.
SUPPORTED = {
    "about": "user", "meant": True, "over": False, "adds": None, "verdict": "supported",
    "clear": True, "lasts": True, "same_as": None, "harm": None, "limit": None, "keeps": None,
}


def agrees(rule: dict) -> dict:
    """What the second call says of a rule that its quotes bear out."""
    return {
        "moments": [{"id": m["id"], "shows": "for"} for m in rule["moments"]], "adds": None,
        "everywhere": True, "situation_fits": True, "hides_problems": False, "same_as": None, "verdict": "supported",
    }


# What the second look says of a note that reads the user right.
HOLDS = {
    "says": "It is python3.", "is": "objects", "whose": "agent", "shown": True,
    "better_quote": None, "adds": None, "is_the_point": True, "helps_elsewhere": True,
}


def all_hold(payload: dict) -> dict:
    """Let the second look bear out every note of a conversation."""
    kinds = {"mistake": "objects", "success": "praises"}
    return {"checks": [
        HOLDS | {"n": note["n"], "is": kinds[note["kind"]]} for note in payload["notes"]
    ]}


class FakeDreamer:
    """A Dreamer backend whose answers are written in the test.

    `writes` gets the notes by their words, and returns statements. `judges` gets a
    statement as the second call sees it, and returns what differs from SUPPORTED, or
    None for no answer. Relations are "separate" unless `relates` says otherwise.
    `reviews` gets a conversation and returns the whole reply; by default nothing is seen.
    `matches` gets one reaction and the known rules, and returns the ids of those it is a case
    of. `distils` gets the reactions and returns the whole reply, by default nothing, and `checks`
    gets a rule and returns what differs from agrees(), or None for no answer. `finds` gets a
    note that nothing was made of and returns the kind of limit it holds, by default None.
    """

    def __init__(self, writes=None, judges=None, relates=None, reviews=None,
                 distils=None, checks=None, matches=None,
                 finds=None) -> None:
        self.writes = writes or (lambda numbers, payload: [])
        self.judges = judges or (lambda item: {})
        self.relates = relates or (lambda a, b: "separate")
        self.reviews = reviews or (lambda payload: {"observations": []})
        self.matches = matches or (lambda moment, rules: [])
        self.distils = distils or (lambda payload: {"new": []})
        self.checks = checks or (lambda rule: {})
        self.finds = finds or (lambda note: None)
        self.batches: list[list[dict]] = []
        self.looked_at: list[list[dict]] = []  # notes per request for missed limits
        self.written: list[dict] = []  # payloads of statement requests
        self.judged: list[dict] = []   # statements seen by the second call

    async def submit_batch(self, requests: list[dict], name: str) -> str:
        """Take a batch."""
        self.batches.append(requests)
        return name

    async def poll_until_done(self, name: str) -> object:
        """There is nothing to wait for."""
        return object()

    async def get_results(self, job: object) -> list[dict | None]:
        """Answer the last batch."""
        return [self._reply(request) for request in self.batches[-1]]

    def _reply(self, request: dict) -> dict | None:
        prompt = request["config"]["system_instruction"]["parts"][0]["text"]
        payload = json.loads(request["contents"][0]["parts"][0]["text"])
        if prompt == STATEMENT_PROMPT:
            self.written.append(payload)
            reply = self.writes({n["words"]: n["n"] for n in payload["notes"]}, payload)
            return {"statements": reply} if isinstance(reply, list) else reply
        if prompt == MISSED_LIMIT_PROMPT:
            self.looked_at.append(payload["notes"])
            return {"notes": [
                {"n": n["n"], "why": "somebody is hurt", "limit": self.finds(n)} for n in payload["notes"]
            ]}
        if prompt == VERIFY_PROMPT:
            self.judged += payload["statements"]
            verdicts = [(s["n"], self.judges(s)) for s in payload["statements"]]
            return {"verdicts": [
                {"n": n, **SUPPORTED, **verdict} for n, verdict in verdicts if verdict is not None
            ]}
        if prompt == RELATION_PROMPT:
            return {"relations": [
                {"pair": p["pair"], "relation": self.relates(p["a"]["words"], p["b"]["words"]),
                 "quote_a": p["a"]["words"], "quote_b": p["b"]["words"]}
                for p in payload["pairs"]
            ]}
        if prompt == REVIEW_PROMPT:
            return self.reviews(payload)
        if prompt == REACTION_CHECK_PROMPT:
            return all_hold(payload)
        if prompt == MATCH_PROMPT:
            return {"moments": [
                {"id": m["id"], "for": self.matches(m, payload["rules"]), "against": []}
                for m in payload["moments"]
            ]}
        if prompt == DISTILL_PROMPT:
            return self.distils(payload)
        if prompt == CHECK_PROMPT:
            answers = [(r, self.checks(r)) for r in payload["rules"]]
            return {"verdicts": [
                {"n": r["n"], **agrees(r), **a} for r, a in answers if a is not None
            ]}
        return {"links": []}


def _words(text: str) -> list[str]:
    """Return the lowercased words of a text."""
    return re.findall(r"\w+", text.lower())


def _word_vector(word: str, dim: int) -> np.ndarray:
    """Return a fixed random unit vector for a word."""
    seed = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big")
    vector = np.random.default_rng(seed).normal(size=dim)
    return vector / np.linalg.norm(vector)


def extracted(source: Source, *quotes: str) -> Extraction:
    """What the Extractor makes of a message when the model names these quotes."""
    notes = {n: {"quote": quote} for n, quote in enumerate(quotes, start=1)}
    return build(source, Reply(notes), failed=False)


class FakeEmbedder:
    """Embeds a text as the normalized sum of its word vectors."""

    backend = "fake"
    dimension = EMBEDDING_DIM

    def embed_document(self, text: str) -> list[float]:
        """Embed one document."""
        total = np.sum([_word_vector(w, EMBEDDING_DIM) for w in _words(text)], axis=0)
        norm = np.linalg.norm(total)
        return (total / norm).tolist() if norm > 0 else [0.0] * EMBEDDING_DIM

    def embed_query(self, text: str) -> list[float]:
        """Embed a query, in the same space as documents."""
        return self.embed_document(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed several documents."""
        return [self.embed_document(t) for t in texts]


class FakeZvec:
    """In-memory vector store doing exact cosine search."""

    def __init__(self) -> None:
        """Start empty."""
        self._vectors: dict[str, np.ndarray] = {}

    def insert(self, note_id: str, embedding: list[float]) -> None:
        """Store one embedding."""
        self._vectors[note_id] = np.asarray(embedding)

    def insert_batch(self, items: list[tuple[str, list[float]]]) -> None:
        """Store several embeddings."""
        for note_id, embedding in items:
            self.insert(note_id, embedding)

    def delete(self, note_id: str) -> None:
        """Remove one embedding, if it is there."""
        self._vectors.pop(note_id, None)

    def fetch(self, note_ids: list[str]) -> dict[str, list[float]]:
        """Return the stored embeddings of the given notes."""
        return {i: self._vectors[i].tolist() for i in note_ids if i in self._vectors}

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        """Return the nearest embeddings, best first."""
        query = np.asarray(query_embedding)
        hits = [{"id": i, "score": float(query @ v)} for i, v in self._vectors.items()]
        return sorted(hits, key=lambda h: h["score"], reverse=True)[:top_k]


class _FakeColBERTModel:
    """Encodes a text as one unit vector per word."""

    def encode(
        self, texts: list[str], is_query: bool, convert_to_numpy: bool
    ) -> list[np.ndarray]:
        """Encode texts into per-token embeddings, as pylate's ColBERT does."""
        return [
            np.array(
                [_word_vector(w, COLBERT_TOKEN_DIM) for w in _words(t)], dtype=np.float32
            )
            for t in texts
        ]


class FakeColBERT(ColBERTReranker):
    """The real reranker, MaxSim included, around a fake token encoder."""

    def _ensure_loaded(self) -> bool:
        """Install the fake model instead of downloading one."""
        self._model = _FakeColBERTModel()
        return True
