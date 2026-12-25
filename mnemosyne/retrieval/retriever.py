"""8-step retrieval pipeline for Mnemosyne with link expansion and ColBERT reranking."""

import asyncio
import logging
import re
from datetime import datetime, timezone

from mnemosyne.config import (
    COLBERT_RERANK_CANDIDATES,
    LINK_EXPANSION_DEPTH,
    LINK_EXPANSION_MAX,
    LINK_EXPANSION_TOP_SEEDS,
    RETRIEVAL_FTS_LIMIT,
    RETRIEVAL_VECTOR_LIMIT,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.models import Note, RetrievalResult
from mnemosyne.refinement.antisycophancy import (
    apply_epsilon_exploration,
    enforce_topic_diversity,
)
from mnemosyne.retrieval.fusion import mmr_dedup, prefer_newer, rrf_fuse
from mnemosyne.retrieval.scorer import (
    compute_agent_topic_penalty,
    compute_composite_score,
    compute_decay_strength,
    compute_final_score,
    compute_importance,
    compute_inference_discount,
    compute_provenance_weight,
    compute_surfacing_fatigue,
    scale_by_max,
    scale_colbert,
)
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

# Max FTS-only notes to embed on-the-fly for MMR dedup
_MMR_EMBED_CAP = 10


class Retriever:
    """Coordinates parallel search, fusion, scoring, MMR dedup, and access recording."""

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        zvec_store: ZvecStore,
        embedder: Embedder,
        colbert_reranker=None,
        qvalue_tracker=None,
        agent_topic_tracker=None,
        enable_antisycophancy: bool = True,
    ) -> None:
        """Initialize with store and embedder references.

        `agent_topic_tracker` supplies the note IDs on agent-introduced topics
        flagged for decay. `enable_antisycophancy` turns off the topic-diversity
        cap and epsilon exploration — useful when a caller needs retrieval to be
        deterministic; the provenance weighting in the scorer stays on either way.
        """
        self._db = sqlite_store
        self._zvec = zvec_store
        self._embedder = embedder
        self._reranker = colbert_reranker
        self._qvalue = qvalue_tracker
        self._agent_topics = agent_topic_tracker
        self._antisycophancy = enable_antisycophancy
        # Note IDs on agent-introduced topics flagged for decay.  Populated by
        # the AgentTopicTracker; empty means no note is penalized.
        self._flagged_note_ids: set[str] = set()

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        """Strip characters that are special in FTS5 query syntax."""
        cleaned = re.sub(r"[^\w\s]", " ", query)
        tokens = cleaned.split()
        return " ".join(tokens) if tokens else ""

    async def _mmr_dedup_results(
        self,
        results: list[RetrievalResult],
        vec_set: set[str],
    ) -> list[RetrievalResult]:
        """Apply MMR dedup using embeddings, embedding FTS-only notes on the fly."""
        sorted_ids = [r.note.id for r in results]

        # Collect embeddings: vector-sourced notes already have them in Zvec,
        # but we need to re-embed for MMR.  Batch-embed all candidate texts,
        # capping FTS-only notes to _MMR_EMBED_CAP to limit latency.
        fts_only_ids = [nid for nid in sorted_ids if nid not in vec_set]
        ids_to_embed = list(vec_set & set(sorted_ids)) + fts_only_ids[:_MMR_EMBED_CAP]

        texts = []
        id_order = []
        result_map = {r.note.id: r for r in results}
        for nid in ids_to_embed:
            r = result_map.get(nid)
            if r is not None:
                texts.append(r.note.content)
                id_order.append(nid)

        embeddings: dict[str, list[float]] = {}
        if texts:
            vecs = await asyncio.to_thread(self._embedder.embed_documents, texts)
            for nid, vec in zip(id_order, vecs):
                embeddings[nid] = vec

        deduped_ids = mmr_dedup(sorted_ids, embeddings)
        deduped_set = set(deduped_ids)
        return [r for r in results if r.note.id in deduped_set]

    async def _newest_first(
        self, results: list[RetrievalResult]
    ) -> list[RetrievalResult]:
        """Order statements of the same thing newest first. Best-effort."""
        if len(results) < 2:
            return results
        try:
            vectors = await asyncio.to_thread(
                self._embedder.embed_documents, [r.note.content for r in results]
            )
            return prefer_newer(
                results, {r.note.id: v for r, v in zip(results, vectors)}
            )
        except Exception:
            logger.warning("Recency ordering failed, keeping the relevance order")
            return results

    async def _colbert_scores(self, query: str, notes: list[Note]) -> dict[str, float]:
        """Return raw ColBERT scores for the notes that could be scored.

        Notes without stored tokens are encoded first, once, so a note written
        without them competes on equal terms. Returns an empty dict when
        ColBERT is unavailable.
        """
        note_ids = [n.id for n in notes]
        try:
            stored = await self._db.get_note_ids_with_colbert_tokens(note_ids)
            await store_note_tokens(
                self._db, self._reranker, [n for n in notes if n.id not in stored]
            )
            reranked = await self._reranker.rerank(
                query, note_ids, self._db, len(note_ids)
            )
        except Exception:
            logger.warning("ColBERT reranking failed, falling back to MMR dedup")
            return {}
        # The reranker reports notes it could not score as 0.0.
        return {nid: score for nid, score in reranked if score > 0.0}

    async def retrieve(
        self,
        query: str,
        peer_id: str,
        limit: int = 10,
    ) -> list[RetrievalResult]:
        """Execute the full retrieval pipeline with link expansion and optional ColBERT reranking."""
        # 1. Sanitize query
        sanitized = self._sanitize_fts_query(query)
        if not sanitized:
            return []

        # 2. Embed query
        query_embedding = await asyncio.to_thread(
            self._embedder.embed_query, query
        )

        # 3. Parallel search with graceful degradation
        async def _safe_fts_search() -> list[str]:
            try:
                return await self._db.fts_search_ranked(
                    sanitized, peer_id, limit=RETRIEVAL_FTS_LIMIT
                )
            except Exception:
                logger.warning("FTS search failed, degrading to vector-only")
                return []

        async def _safe_vec_search() -> list[str]:
            try:
                results = await asyncio.to_thread(
                    self._zvec.search, query_embedding, RETRIEVAL_VECTOR_LIMIT
                )
                return [r["id"] for r in results]
            except Exception:
                logger.warning("Vector search failed, degrading to FTS-only")
                return []

        fts_ids, vec_ids = await asyncio.gather(
            _safe_fts_search(), _safe_vec_search()
        )

        if not fts_ids and not vec_ids:
            return []

        # 4. Combine — build source map
        source_map: dict[str, str] = {}
        fts_set = set(fts_ids)
        vec_set = set(vec_ids)
        all_ids = list(dict.fromkeys(fts_ids + vec_ids))  # preserve order, dedup
        for nid in all_ids:
            in_fts = nid in fts_set
            in_vec = nid in vec_set
            if in_fts and in_vec:
                source_map[nid] = "both"
            elif in_fts:
                source_map[nid] = "fts"
            else:
                source_map[nid] = "vector"

        # 5. Hydrate — batch fetch, filter by peer_id, drop invalidated notes
        notes_map = await self._db.get_notes_by_ids(all_ids)
        notes_map = {
            nid: note
            for nid, note in notes_map.items()
            if note.peer_id == peer_id and not note.is_invalidated
        }

        if not notes_map:
            return []

        # 6. Preliminary RRF for seed selection
        preliminary_rrf = rrf_fuse([fts_ids, vec_ids])
        seed_candidates = sorted(
            notes_map.keys(), key=lambda nid: preliminary_rrf.get(nid, 0.0), reverse=True
        )
        seed_ids = seed_candidates[:LINK_EXPANSION_TOP_SEEDS]

        # 7. Link expansion via get_linked_notes()
        link_ids: list[str] = []
        try:
            linked_notes = await self._db.get_linked_notes(
                seed_ids, depth=LINK_EXPANSION_DEPTH, max_per_seed=LINK_EXPANSION_MAX
            )
            for note in linked_notes:
                if note.peer_id != peer_id or note.is_invalidated:
                    continue
                if note.id in notes_map:
                    continue
                notes_map[note.id] = note
                base = source_map.get(note.id, "")
                source_map[note.id] = f"{base}+link" if base else "link"
                link_ids.append(note.id)
        except Exception:
            logger.warning("Link expansion failed, using 2-list RRF")
            link_ids = []

        # 8. Full RRF fusion with 2 or 3 lists
        rrf_lists = [fts_ids, vec_ids]
        if link_ids:
            rrf_lists.append(link_ids)
        rrf_scores = rrf_fuse(rrf_lists)

        # Get total memories once for decay formula
        total_memories = await self._db.count_notes(peer_id)

        # Notes on agent-introduced topics the user never picked up.  Best-effort:
        # a tracker failure scores those notes without the penalty.
        flagged_ids: set[str] = self._flagged_note_ids
        if self._agent_topics is not None:
            try:
                flagged_ids = set(await self._agent_topics.get_flagged_notes(peer_id))
            except Exception:
                logger.warning("Agent-topic lookup failed, scoring without the penalty")
                flagged_ids = self._flagged_note_ids

        # Q-value boosts — one normalization pass for all candidates
        q_boosts: dict[str, float] = {}
        if self._qvalue is not None:
            try:
                q_boosts = await self._qvalue.get_qvalue_boosts(
                    peer_id, {nid: n.q_value for nid, n in notes_map.items()}
                )
                q_boosts = await self._qvalue.get_query_boosts(
                    peer_id, q_boosts, query_embedding, self._embedder.embed_query
                )
            except Exception:
                logger.warning("Q-value boost failed, scoring without learned utility")
                q_boosts = {}

        # 9. Composite score
        now = datetime.now(timezone.utc)
        results: list[RetrievalResult] = []
        base_scores: dict[str, float] = {}  # composite without the Q-value boost
        for nid, note in notes_map.items():
            rrf = rrf_scores.get(nid, 0.0)

            # Parse last_accessed_at or fall back to created_at
            ts_str = note.last_accessed_at or note.created_at
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            days_since_access = max((now - ts).total_seconds() / 86400.0, 0.0)

            # Notes from before importance was set on write still hold 0.0, which
            # would zero their composite; score them as a first-time mention.
            importance = note.importance or compute_importance(note.emotional_weight)
            decay = compute_decay_strength(
                importance, days_since_access, note.access_count, total_memories
            )
            prov = compute_provenance_weight(
                note.provenance, is_correction=note.correction_of is not None
            )
            fatigue = compute_surfacing_fatigue(note.times_surfaced)
            inf_disc = compute_inference_discount(note.note_type)
            q_boost = q_boosts.get(nid, 0.0)
            topic_penalty = compute_agent_topic_penalty(nid, flagged_ids)
            composite = compute_composite_score(
                rrf, decay, prov, fatigue, inf_disc,
                q_boost=q_boost,
                agent_topic_penalty=topic_penalty,
            )
            base_scores[nid] = composite - q_boost

            results.append(
                RetrievalResult(
                    note=note,
                    score=composite,
                    composite_score=composite,
                    rrf_score=rrf,
                    decay_strength=decay,
                    provenance_weight=prov,
                    fatigue_factor=fatigue,
                    inference_discount=inf_disc,
                    colbert_score=None,
                    q_value_boost=q_boost,
                    agent_topic_penalty=topic_penalty,
                    source=source_map.get(nid, "fts"),
                )
            )

        # 10. Order by composite without the Q-value boost. The boost lives on the
        #     [0, 1] scale of the final score, so on raw fused ranks (~0.03) it
        #     would alone decide which candidates get reranked.
        results.sort(key=lambda r: base_scores[r.note.id], reverse=True)

        # 11. ColBERT reranking OR MMR dedup
        colbert_scores: dict[str, float] = {}
        if self._reranker is not None:
            colbert_scores = await self._colbert_scores(
                query, [r.note for r in results[:COLBERT_RERANK_CANDIDATES]]
            )
        if colbert_scores:
            results = results[:COLBERT_RERANK_CANDIDATES]
        else:
            # Before dedup, which keeps whichever of two near-duplicates is first.
            results = await self._newest_first(results)
            results = await self._mmr_dedup_results(results, vec_set)

        # Final score: ColBERT relevance blended with the composite, plus the
        # Q-value boost. A note ColBERT could not score keeps its composite.
        scaled_base = scale_by_max({r.note.id: base_scores[r.note.id] for r in results})
        scaled_colbert = scale_colbert(colbert_scores)
        results = [
            r.model_copy(update={
                "score": compute_final_score(
                    scaled_base[r.note.id],
                    scaled_colbert.get(r.note.id),
                    r.q_value_boost,
                ),
                "colbert_score": colbert_scores.get(r.note.id),
            })
            for r in results
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        if colbert_scores:
            results = await self._newest_first(results)

        # 12. Anti-sycophancy — topic diversity cap, then epsilon exploration.
        #     Both are enhancements layered on top of a result set that is
        #     already correct, so each runs under its own guard: if one throws,
        #     the user still gets their memories.
        if self._antisycophancy:
            try:
                results = await enforce_topic_diversity(results, self._embedder)
            except Exception:
                logger.warning("Topic diversity cap failed, skipping it")

        # 13. Truncate.  This runs before exploration so the injected note lands
        #     inside the window the caller actually receives — swapping the
        #     lowest of 30 candidates when only 10 are returned would be a no-op.
        results = results[:limit]

        if self._antisycophancy:
            try:
                results = await apply_epsilon_exploration(results, peer_id, self._db)
            except Exception:
                logger.warning("Epsilon exploration failed, skipping it")

        # 14. Record access
        returned_ids = [r.note.id for r in results]
        if returned_ids:
            await self._db.record_access(returned_ids)

        return results
