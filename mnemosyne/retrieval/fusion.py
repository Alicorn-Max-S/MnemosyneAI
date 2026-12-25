"""Reciprocal Rank Fusion and MMR deduplication for Mnemosyne.

Pure functions with no store dependencies.
Also the newest-first ordering of statements about the same thing.
"""

import logging

import numpy as np

from mnemosyne.config import (
    MMR_SIMILARITY_THRESHOLD,
    RECENCY_FALLBACK_RATIO,
    RECENCY_RELEVANCE_RATIO,
    RECENCY_SIMILARITY_THRESHOLD,
    RRF_K,
)
from mnemosyne.models import RetrievalResult

logger = logging.getLogger(__name__)


def rrf_fuse(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> dict[str, float]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion.

    For each list, each item at rank i (0-indexed) receives a score
    of 1/(k + i). Scores accumulate across lists.

    Returns dict mapping id to aggregated RRF score.
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for i, item_id in enumerate(ranked_list):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + i)
    return scores


def mmr_dedup(
    scored_ids: list[str],
    embeddings: dict[str, list[float]],
    threshold: float = MMR_SIMILARITY_THRESHOLD,
) -> list[str]:
    """Remove near-duplicate results using Maximal Marginal Relevance.

    Walks scored_ids in order (assumed pre-sorted by score descending).
    Candidates without embeddings are auto-accepted. Candidates whose
    cosine similarity to any already-selected item exceeds the threshold
    are skipped.

    Returns filtered list preserving insertion order.
    """
    selected: list[str] = []
    selected_embeddings: list[np.ndarray] = []

    for item_id in scored_ids:
        raw_emb = embeddings.get(item_id)
        if raw_emb is None:
            selected.append(item_id)
            continue

        candidate = np.asarray(raw_emb, dtype=np.float64)
        norm = np.linalg.norm(candidate)
        if norm > 0:
            candidate = candidate / norm

        is_duplicate = False
        for sel_emb in selected_embeddings:
            similarity = float(np.dot(candidate, sel_emb))
            if similarity > threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(item_id)
            selected_embeddings.append(candidate)

    return selected


def _as_relevant(newer: RetrievalResult, older: RetrievalResult) -> bool:
    """Whether the query finds the newer note about as relevant as the older."""
    if newer.colbert_score is not None and older.colbert_score is not None:
        return newer.colbert_score >= RECENCY_RELEVANCE_RATIO * older.colbert_score
    return newer.score >= RECENCY_FALLBACK_RATIO * older.score


def prefer_newer(
    results: list[RetrievalResult],
    embeddings: dict[str, list[float]],
) -> list[RetrievalResult]:
    """Rank a newer statement of the same thing at or above the older one.

    A newer note takes the older one's score, and so goes first, when the two are
    alike, about equally relevant, and feedback has not rated the older higher.
    Returns the results sorted by score, newest first among equal scores.
    """
    units: dict[str, np.ndarray] = {}
    for note_id, vector in embeddings.items():
        array = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(array)
        units[note_id] = array / norm if norm > 0 else array

    def _age(result: RetrievalResult) -> tuple[str, str]:
        """Sort key, oldest first."""
        return result.note.created_at, result.note.id

    # Oldest first, so a chain of updates carries the score all the way forward.
    ranked: list[RetrievalResult] = []
    for result in sorted(results, key=_age):
        unit = units.get(result.note.id)
        score = result.score
        if unit is not None:
            for older in ranked:
                other = units.get(older.note.id)
                if (
                    other is not None
                    and older.score > score
                    and float(np.dot(unit, other)) >= RECENCY_SIMILARITY_THRESHOLD
                    and result.q_value_boost >= older.q_value_boost
                    and _as_relevant(result, older)
                ):
                    score = older.score
        ranked.append(result.model_copy(update={"score": score}))

    ranked.sort(key=lambda r: (r.score, *_age(r)), reverse=True)
    return ranked


def content_dedup(
    scored_ids: list[str],
    contents: dict[str, str],
    threshold: float = 0.80,
) -> list[str]:
    """Fast near-duplicate removal using token overlap.

    Approximates cosine similarity > 0.90 by checking Jaccard word overlap.
    No embedding computation required — runs in microseconds.

    Walks scored_ids in order (assumed pre-sorted by score descending).
    IDs without content are auto-accepted.

    Returns filtered list preserving insertion order.
    """
    selected: list[str] = []
    selected_tokens: list[set[str]] = []

    for item_id in scored_ids:
        text = contents.get(item_id)
        if text is None:
            selected.append(item_id)
            continue

        tokens = set(text.lower().split())
        if not tokens:
            selected.append(item_id)
            continue

        is_dup = False
        for sel_tokens in selected_tokens:
            intersection = len(tokens & sel_tokens)
            union = len(tokens | sel_tokens)
            if union > 0 and intersection / union > threshold:
                is_dup = True
                break

        if not is_dup:
            selected.append(item_id)
            selected_tokens.append(tokens)

    return selected
