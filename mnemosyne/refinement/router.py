"""Adaptive retrieval routing — decides whether a query needs the MemR3 loop.

Classification is pure local computation: no LLM call, no SQLite access. Four
independent signals vote, and the query is routed to the expensive reflective
loop only when at least ROUTER_COMPLEX_SIGNAL_COUNT of them fire. Any failure
routes to "simple" — a misclassification must never cost the user an LLM round
trip they did not need.
"""

import logging
import re

import numpy as np

from mnemosyne.config import (
    ROUTER_COMPLEX,
    ROUTER_COMPLEX_SIGNAL_COUNT,
    ROUTER_DISTANCE_PERCENTILE,
    ROUTER_DISTANCE_TOP_K,
    ROUTER_MIN_CANDIDATE_SCORE,
    ROUTER_MIN_CANDIDATES,
    ROUTER_SIMPLE,
    ROUTER_SIMPLE_THRESHOLD,
)
from mnemosyne.models import RetrievalResult
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import note_vectors
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

# Queries whose answer spans several memories: counting, comparison, or two
# entities/events joined in one question.
_MULTI_HOP_PATTERNS = tuple(
    re.compile(p) for p in (
        r"\bhow (?:many|much|often)\b",
        r"\bcompare[ds]?\b",
        r"\bcomparison\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bdifferences? between\b",
        r"\bbetween\b[^?]*\band\b",
        r"\bwhen did\b[^?]*\band\b",
        r"\bwhy did\b[^?]*\band\b",
        r"\brelationships? between\b",
        r"\bconnection between\b",
        r"\bhow do(?:es)?\b[^?]*\brelate\b",
        r"\bboth\b",
        r"\beach of\b",
        r"\ball of (?:the|my|our|his|her|their)\b",
        r"\b(?:before|after)\b[^?]*\b(?:then|and)\b",
        r"\bacross\b[^?]*\b(?:sessions|conversations|years|months|projects|time)\b",
        r"\?[^?]*\?",  # two questions in one turn
    )
)

# Direct single-entity lookups: one fact, one memory.
_SINGLE_ENTITY_PATTERNS = tuple(
    re.compile(p) for p in (
        r"^(?:what|who|where|when)(?:'s|s)?\s+(?:is|are|was|were)\b",
        r"^(?:what|who|where|when)'s\b",
        r"^(?:do|does|did|is|are|was|were|have|has)\s+i\b",
        r"^tell me about\b",
        r"^remind me (?:what|who|where|when)\b",
        r"^my\b",
    )
)

# A short query with no coordination is a direct lookup even without a pattern.
_SHORT_QUERY_TOKENS = 6
_COORDINATION_PATTERN = re.compile(r"\b(?:and|or|then|also|plus)\b")

# Cosine distance treated as "unlike anything stored". ROUTER_DISTANCE_PERCENTILE
# is expressed on a 0-100 scale; it stands in for the percentile cut of the
# peer's historical query-to-result distances, which we do not persist.
_DISTANCE_CUTOFF = ROUTER_DISTANCE_PERCENTILE / 100.0


class RetrievalRouter:
    """Classifies queries as "simple" or "complex" for adaptive retrieval."""

    def __init__(
        self, embedder: Embedder | None = None, zvec: ZvecStore | None = None
    ) -> None:
        """Initialize with an optional embedder used by the distance signal.

        With `zvec`, that signal reads the notes' stored vectors.
        """
        self._embedder = embedder
        self._zvec = zvec

    # ── Signals ─────────────────────────────────────────────────────

    @staticmethod
    def _score_spread_signal(candidates: list[RetrievalResult]) -> bool:
        """Fire when the candidate scores are bunched together.

        A narrow spread means nothing stood out — every result is a mediocre
        match, which is the signature of a query the index cannot answer in one
        hop.
        """
        if not candidates:
            return True
        scores = [c.score for c in candidates]
        return (max(scores) - min(scores)) < ROUTER_SIMPLE_THRESHOLD

    @staticmethod
    def _candidate_count_signal(candidates: list[RetrievalResult]) -> bool:
        """Fire when too few candidates cleared the minimum score."""
        scoring = sum(1 for c in candidates if c.score > ROUTER_MIN_CANDIDATE_SCORE)
        return scoring < ROUTER_MIN_CANDIDATES

    @staticmethod
    def _structure(query: str) -> str:
        """Classify the query's shape as "complex", "simple", or "neutral"."""
        lowered = query.lower().strip()
        if any(p.search(lowered) for p in _MULTI_HOP_PATTERNS):
            return ROUTER_COMPLEX
        if any(p.search(lowered) for p in _SINGLE_ENTITY_PATTERNS):
            return ROUTER_SIMPLE
        tokens = lowered.split()
        if len(tokens) <= _SHORT_QUERY_TOKENS and not _COORDINATION_PATTERN.search(lowered):
            return ROUTER_SIMPLE
        return "neutral"

    def _distance_signal(
        self,
        query: str,
        candidates: list[RetrievalResult],
        embedder: Embedder | None,
    ) -> bool:
        """Fire when the query sits far from its own top results.

        A large mean cosine distance means the query is unlike anything stored,
        so the first retrieval is unlikely to have found the whole answer.
        """
        if embedder is None or not candidates:
            return False

        top = candidates[:ROUTER_DISTANCE_TOP_K]
        query_vec = _unit(embedder.embed_query(query))
        doc_vecs = note_vectors([c.note for c in top], embedder, self._zvec)

        distances = [1.0 - float(np.dot(query_vec, _unit(v))) for v in doc_vecs.values()]
        if not distances:
            return False

        mean_distance = float(np.mean(distances))
        logger.debug(
            "Mean query-result distance %.3f (cutoff %.3f)",
            mean_distance, _DISTANCE_CUTOFF,
        )
        return mean_distance > _DISTANCE_CUTOFF

    # ── Entry point ─────────────────────────────────────────────────

    def classify(
        self,
        query: str,
        candidates: list[RetrievalResult],
        embedder: Embedder | None = None,
    ) -> str:
        """Return "simple" or "complex" for a query and its first-pass results.

        Four signals vote: score spread, query-to-result embedding distance,
        query structure, and candidate count. The query is "complex" when at
        least ROUTER_COMPLEX_SIGNAL_COUNT fire. A structurally simple query
        withholds its structure vote rather than casting one.

        `embedder` overrides the instance embedder for the distance signal;
        without either, that signal abstains. Never raises — any error routes
        to "simple".
        """
        try:
            active = embedder if embedder is not None else self._embedder

            fired: list[str] = []
            if self._score_spread_signal(candidates):
                fired.append("score_spread")
            if self._candidate_count_signal(candidates):
                fired.append("candidate_count")
            if self._structure(query) == ROUTER_COMPLEX:
                fired.append("structure")
            if self._distance_signal(query, candidates, active):
                fired.append("embedding_distance")

            verdict = (
                ROUTER_COMPLEX
                if len(fired) >= ROUTER_COMPLEX_SIGNAL_COUNT
                else ROUTER_SIMPLE
            )
            logger.debug("Routed query as %s (signals: %s)", verdict, fired or "none")
            return verdict
        except Exception:
            logger.warning("Router classification failed, defaulting to simple")
            return ROUTER_SIMPLE


def _unit(vector: list[float]) -> np.ndarray:
    """Return the L2-normalized form of a vector (zero vectors pass through)."""
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    return array / norm if norm > 0 else array
