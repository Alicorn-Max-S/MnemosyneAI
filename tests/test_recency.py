"""A newer statement of the same thing must not hide behind the older one."""

import numpy as np
import pytest

from mnemosyne.dreamer.dedup import DedupProcessor
from mnemosyne.models import Note, RetrievalResult
from mnemosyne.refinement.feedback import FeedbackProcessor
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.retrieval.fusion import prefer_newer
from mnemosyne.retrieval.retriever import Retriever
from tests.fakes import FakeEmbedder, FakeZvec

_ALIKE = {"old": [1.0, 0.0], "new": [0.9, float(np.sqrt(1 - 0.81))]}


def _result(
    note_id: str, day: int, score: float, colbert: float | None = 31.0, boost: float = 0.0
) -> RetrievalResult:
    """Build one result saved on the given day of January."""
    ts = f"2026-01-{day:02d}T00:00:00.000Z"
    return RetrievalResult(
        note=Note(id=note_id, peer_id="p", content=note_id, created_at=ts, updated_at=ts),
        score=score, rrf_score=score, decay_strength=1.0, provenance_weight=1.0,
        fatigue_factor=1.0, inference_discount=1.0, source="both",
        colbert_score=colbert, q_value_boost=boost,
    )


def _order(results: list[RetrievalResult], embeddings: dict = _ALIKE) -> list[str]:
    """Return the IDs after recency ordering."""
    return [r.note.id for r in prefer_newer(results, embeddings)]


def test_newer_goes_first_when_alike_and_as_relevant():
    assert _order([_result("old", 1, 1.0), _result("new", 2, 0.98, 30.95)]) == ["new", "old"]


def test_less_relevant_newer_note_stays_below():
    assert _order([_result("old", 1, 1.0), _result("new", 2, 0.5, 30.0)]) == ["old", "new"]


def test_unrelated_newer_note_stays_below():
    apart = {"old": [1.0, 0.0], "new": [0.0, 1.0]}
    assert _order([_result("old", 1, 1.0), _result("new", 2, 0.98)], apart) == ["old", "new"]


def test_feedback_outranks_recency():
    results = [_result("old", 1, 1.0, boost=0.015), _result("new", 2, 0.98)]
    assert _order(results) == ["old", "new"]


def test_a_chain_of_updates_ends_newest_first():
    vectors = {name: [1.0, 0.0] for name in ("a", "b", "c")}
    results = [_result("a", 1, 1.0), _result("b", 2, 0.99), _result("c", 3, 0.98)]
    assert _order(results, vectors) == ["c", "b", "a"]


def test_without_reranker_scores_must_be_close():
    close = [_result("old", 1, 1.0, None), _result("new", 2, 0.97, None)]
    far = [_result("old", 1, 1.0, None), _result("new", 2, 0.5, None)]
    assert _order(close) == ["new", "old"]
    assert _order(far) == ["old", "new"]


async def test_dedup_keeps_the_newest_wording_as_canonical(store):
    peer = await store.create_peer("me")
    dedup = DedupProcessor(store, FakeEmbedder())
    text = "on vacation this week with the whole family in"
    old = await store.create_note(peer.id, f"{text} Miami", is_buffered=True)
    await dedup.run(peer.id)
    new = await store.create_note(peer.id, f"{text} Cuba", is_buffered=True)
    await dedup.run(peer.id)

    assert [n.id for n in await store.get_canonical_notes(peer.id)] == [new.id]
    assert (await store.get_note(old.id)).canonical_note_id == new.id


@pytest.mark.parametrize("memories", [2, 12])
async def test_a_rating_counts_only_for_questions_like_the_rated_one(store, memories):
    embedder, zvec = FakeEmbedder(), FakeZvec()
    tracker = QValueTracker(store)
    feedback = FeedbackProcessor(store, tracker, embedder, zvec)
    retriever = Retriever(
        store, zvec, embedder, qvalue_tracker=tracker, enable_antisycophancy=False
    )
    peer = await store.create_peer("me")
    ids = []
    for i in range(memories):
        note = await store.create_note(peer.id, f"holiday{i} trip{i} memory")
        zvec.insert(note.id, embedder.embed_document(note.content))
        ids.append(note.id)

    async def boosts(query: str) -> dict[str, float]:
        results = await retriever.retrieve(query, peer.id, limit=memories)
        return {r.note.id: r.q_value_boost for r in results}

    rated = "where was my holiday0 trip0"
    await feedback.record_thumbs_up(peer.id, None, [ids[0]], rated)

    assert (await boosts(rated))[ids[0]] == pytest.approx(0.15)
    assert (await boosts("what does my sister do"))[ids[0]] == 0.0
    assert (await store.get_note(ids[0])).q_value == 0.0

    await feedback.record_thumbs_down(peer.id, None, [ids[0]], rated)
    assert (await boosts(rated))[ids[0]] == pytest.approx(0.075)
