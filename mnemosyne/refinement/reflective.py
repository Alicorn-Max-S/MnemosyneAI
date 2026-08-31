"""MemR3 reflective retrieval — a retrieve/reflect/answer loop for complex queries.

Simple queries pass straight through the standard pipeline. Complex ones enter a
bounded loop that gathers evidence, asks DeepSeek V3.2 what is still missing, and
re-queries against the gaps. Every step is best-effort: an LLM failure breaks the
loop and returns whatever evidence was gathered, never an error.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mnemosyne.config import (
    MEMR3_ACTION_ANSWER,
    MEMR3_ACTION_RETRIEVE,
    MEMR3_MASK_THRESHOLD,
    MEMR3_MAX_ITERATIONS,
    MEMR3_REFLECT_MAX_RETRIES,
    MEMR3_REFLECT_RETRY_DELAYS,
    MEMR3_REFLECT_TEMPERATURE,
    ROUTER_COMPLEX,
)
from mnemosyne.models import ReflectiveResult, RetrievalResult
from mnemosyne.refinement.router import RetrievalRouter
from mnemosyne.vectors.embedder import Embedder

if TYPE_CHECKING:
    # Imported for typing only: the retriever imports the anti-sycophancy guards
    # from this package, so a runtime import here would close the cycle.
    from mnemosyne.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

REFLECT_SYSTEM_PROMPT = """\
You are analyzing retrieved memories to answer a question.

You are given the original question, the evidence gathered so far, and the gaps
that remain. Decide whether the evidence is sufficient to answer, or whether one
more targeted retrieval is needed.

Rules:
- "evidence" maps a note_id to the fact it confirms. Only include note_ids that
  appear in the evidence you were given.
- "gaps" lists what is still missing. Return an empty list when nothing is.
- "action" is "answer" when the evidence suffices, otherwise "retrieve".
- "refined_query" is the next search query, required when action is "retrieve".

Respond with JSON only:
{"evidence": {"note_id": "confirmed fact"}, "gaps": ["what is still missing"], \
"action": "retrieve" | "answer", "refined_query": "next search query"}
"""


@dataclass
class _Reflection:
    """One parsed reflect-step response."""

    evidence: dict[str, str]
    gaps: list[str]
    action: str
    refined_query: str | None


class ReflectiveRetriever:
    """Wraps the standard Retriever with MemR3 evidence-gap tracking."""

    def __init__(
        self,
        retriever: Retriever,
        router: RetrievalRouter,
        deriver_client=None,
        embedder: Embedder | None = None,
    ) -> None:
        """Initialize with the retriever, router, reflect client, and embedder.

        `deriver_client` is the existing Deriver (DeepSeek V3.2 via NousResearch);
        with None, complex queries still gather evidence but cannot reflect, so
        the loop stops after its first pass.
        """
        self._retriever = retriever
        self._router = router
        self._deriver = deriver_client
        self._embedder = embedder

    # ── Entry point ─────────────────────────────────────────────────

    async def retrieve(
        self, query: str, peer_id: str, limit: int = 10
    ) -> ReflectiveResult:
        """Retrieve for a query, escalating to the reflective loop when complex.

        Simple queries cost exactly one standard retrieval. Complex ones run up
        to MEMR3_MAX_ITERATIONS retrieve/reflect rounds, masking notes already
        seen so each round contributes new evidence.
        """
        started = time.perf_counter()
        results = await self._retriever.retrieve(query, peer_id, limit=limit)

        if self._router.classify(query, results, self._embedder) != ROUTER_COMPLEX:
            return ReflectiveResult(
                results=results,
                is_complex=False,
                iterations=0,
                latency_ms=_elapsed_ms(started),
            )

        logger.info("Query routed as complex, entering reflective loop")
        return await self._run_loop(query, peer_id, limit, results, started)

    # ── Loop ────────────────────────────────────────────────────────

    async def _run_loop(
        self,
        query: str,
        peer_id: str,
        limit: int,
        seed_results: list[RetrievalResult],
        started: float,
    ) -> ReflectiveResult:
        """Run the bounded retrieve/reflect/answer loop over an initial result set."""
        evidence: dict[str, str] = {}
        gaps: list[str] = [query]
        mask_ids: set[str] = set()
        mask_vectors: list[np.ndarray] = []
        gathered: dict[str, RetrievalResult] = {}
        refined_query = query
        iterations = 0

        for iteration in range(1, MEMR3_MAX_ITERATIONS + 1):
            # 1. RETRIEVE — the first pass reuses the results already in hand.
            if iteration == 1:
                batch = seed_results
            else:
                batch = await self._retriever.retrieve(
                    refined_query, peer_id, limit=limit
                )

            for result in await self._select_unmasked(batch, mask_ids, mask_vectors):
                gathered[result.note.id] = result
                evidence.setdefault(result.note.id, result.note.content)
            iterations = iteration

            # 2. REFLECT
            reflection = await self._reflect(query, evidence, gaps)
            if reflection is None:
                logger.warning(
                    "Reflect step failed at iteration %d, returning gathered evidence",
                    iteration,
                )
                break

            evidence.update(reflection.evidence)
            gaps = reflection.gaps

            # 3. ROUTE
            if (
                reflection.action == MEMR3_ACTION_ANSWER
                or not gaps
                or iteration >= MEMR3_MAX_ITERATIONS
            ):
                logger.debug(
                    "Stopping reflective loop after iteration %d (action=%s, gaps=%d)",
                    iteration, reflection.action, len(gaps),
                )
                break

            refined_query = reflection.refined_query or " ".join(gaps)
            logger.debug("Reflective iteration %d refined query: %s", iteration, refined_query)

        ordered = sorted(gathered.values(), key=lambda r: r.score, reverse=True)
        return ReflectiveResult(
            results=ordered[:limit],
            is_complex=True,
            iterations=iterations,
            evidence=evidence,
            gaps=gaps,
            latency_ms=_elapsed_ms(started),
        )

    # ── Masking ─────────────────────────────────────────────────────

    async def _select_unmasked(
        self,
        batch: list[RetrievalResult],
        mask_ids: set[str],
        mask_vectors: list[np.ndarray],
    ) -> list[RetrievalResult]:
        """Return results that are neither already retrieved nor near-duplicates.

        Notes seen in an earlier iteration are dropped by ID; the rest are
        dropped when their cosine similarity to an accepted note exceeds
        MEMR3_MASK_THRESHOLD. Every inspected ID joins the mask, so a note is
        never embedded twice. Mutates `mask_ids` and `mask_vectors` in place.
        """
        fresh = [r for r in batch if r.note.id not in mask_ids]
        if not fresh:
            return []

        vectors = await self._embed(fresh)
        if vectors is None:
            # No embeddings available — fall back to ID-only masking.
            mask_ids.update(r.note.id for r in fresh)
            return fresh

        accepted: list[RetrievalResult] = []
        for result, vector in zip(fresh, vectors):
            mask_ids.add(result.note.id)
            unit = _unit(vector)
            if any(float(np.dot(unit, seen)) > MEMR3_MASK_THRESHOLD for seen in mask_vectors):
                logger.debug("Masked near-duplicate note %s", result.note.id)
                continue
            mask_vectors.append(unit)
            accepted.append(result)
        return accepted

    async def _embed(self, results: list[RetrievalResult]) -> list[list[float]] | None:
        """Embed result contents for masking, or None if embedding is unavailable."""
        if self._embedder is None:
            return None
        try:
            return await asyncio.to_thread(
                self._embedder.embed_documents, [r.note.content for r in results]
            )
        except Exception:
            logger.warning("Mask embedding failed, masking by note ID only")
            return None

    # ── Reflect step ────────────────────────────────────────────────

    async def _reflect(
        self, query: str, evidence: dict[str, str], gaps: list[str]
    ) -> _Reflection | None:
        """Ask the LLM what is confirmed and what is missing.

        Returns None on any failure — a missing client, an API error, or an
        unparseable response — which breaks the loop.
        """
        if self._deriver is None:
            logger.warning("No reflect client configured, ending reflective loop")
            return None

        messages = [
            {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
            {"role": "user", "content": _format_reflect_input(query, evidence, gaps)},
        ]
        try:
            payload = await self._deriver.call_json(
                messages,
                MEMR3_REFLECT_TEMPERATURE,
                max_retries=MEMR3_REFLECT_MAX_RETRIES,
                retry_delays=MEMR3_REFLECT_RETRY_DELAYS,
            )
        except Exception as exc:
            logger.warning("Reflect call failed: %s", exc)
            return None

        return _parse_reflection(payload)


# ── Module helpers ──────────────────────────────────────────────────


def _format_reflect_input(
    query: str, evidence: dict[str, str], gaps: list[str]
) -> str:
    """Render the question, gathered evidence, and open gaps for the reflect prompt."""
    evidence_text = (
        "\n".join(f"- {note_id}: {content}" for note_id, content in evidence.items())
        or "(none)"
    )
    gaps_text = "\n".join(f"- {gap}" for gap in gaps) or "(none)"
    return (
        f"Question: {query}\n\n"
        f"Evidence gathered so far:\n{evidence_text}\n\n"
        f"Gaps (information still needed):\n{gaps_text}"
    )


def _parse_reflection(payload: object) -> _Reflection | None:
    """Coerce a reflect response into a _Reflection, or None if malformed."""
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            logger.warning("Reflect response was not valid JSON")
            return None

    if not isinstance(payload, dict):
        logger.warning("Reflect response was not a JSON object")
        return None

    raw_evidence = payload.get("evidence") or {}
    evidence = (
        {str(k): str(v) for k, v in raw_evidence.items()}
        if isinstance(raw_evidence, dict)
        else {}
    )

    raw_gaps = payload.get("gaps") or []
    gaps = [str(g) for g in raw_gaps if g] if isinstance(raw_gaps, list) else []

    # Anything but an explicit "retrieve" stops the loop — the cheap direction.
    action = (
        MEMR3_ACTION_RETRIEVE
        if str(payload.get("action", "")).strip().lower() == MEMR3_ACTION_RETRIEVE
        else MEMR3_ACTION_ANSWER
    )

    refined = payload.get("refined_query")
    refined_query = str(refined).strip() if refined else None

    return _Reflection(
        evidence=evidence, gaps=gaps, action=action, refined_query=refined_query or None
    )


def _elapsed_ms(started: float) -> float:
    """Return milliseconds elapsed since a perf_counter timestamp."""
    return (time.perf_counter() - started) * 1000.0


def _unit(vector: list[float]) -> np.ndarray:
    """Return the L2-normalized form of a vector (zero vectors pass through)."""
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    return array / norm if norm > 0 else array
