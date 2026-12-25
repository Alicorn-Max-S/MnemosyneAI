"""Deterministic stand-ins for the embedding model, vector store, and ColBERT.

They run without downloading a model. Texts are similar when they share words,
which is enough geometry to exercise ranking, dedup, and correction end to end.
"""

import hashlib
import re

import numpy as np

from mnemosyne.config import COLBERT_TOKEN_DIM, EMBEDDING_DIM
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.pipeline.extraction import Extraction, Reply, Source, build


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
