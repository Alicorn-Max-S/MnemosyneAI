"""Tests for mnemosyne.refinement.router — adaptive simple/complex routing."""

import pytest

from mnemosyne.config import ROUTER_COMPLEX, ROUTER_MIN_CANDIDATES, ROUTER_SIMPLE
from mnemosyne.models import Note, RetrievalResult
from mnemosyne.refinement.router import RetrievalRouter

_TS = "2026-01-01T00:00:00.000Z"

# Score sets that isolate the spread signal. Both hold the candidate count at
# ROUTER_MIN_CANDIDATES so only the spread differs between them.
_WIDE_SPREAD = [0.90, 0.50, 0.20]   # spread 0.70 — above ROUTER_SIMPLE_THRESHOLD
_NARROW_SPREAD = [0.30, 0.29, 0.28]  # spread 0.02 — below it

# Queries chosen so exactly one structural verdict applies to each.
_MULTI_HOP_QUERY = "how many projects did I ship between January and June"
_SINGLE_ENTITY_QUERY = "what is my favorite programming language"
_NEUTRAL_QUERY = "the deployment pipeline configuration for staging environments changed"


# ── Helpers ──────────────────────────────────────────────────────


def _results(scores: list[float], contents: list[str] | None = None) -> list[RetrievalResult]:
    """Build RetrievalResults carrying the given scores."""
    out: list[RetrievalResult] = []
    for i, score in enumerate(scores):
        content = contents[i] if contents else f"note number {i}"
        note = Note(
            id=f"note-{i}",
            peer_id="peer-1",
            content=content,
            created_at=_TS,
            updated_at=_TS,
        )
        out.append(
            RetrievalResult(
                note=note,
                score=score,
                rrf_score=score,
                decay_strength=1.0,
                provenance_weight=1.0,
                fatigue_factor=1.0,
                inference_discount=1.0,
                source="both",
            )
        )
    return out


class _StubEmbedder:
    """Embedder returning fixed query and document vectors."""

    def __init__(self, query_vec: list[float], doc_vec: list[float]) -> None:
        self._query_vec = query_vec
        self._doc_vec = doc_vec

    def embed_query(self, text: str) -> list[float]:
        return self._query_vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._doc_vec for _ in texts]


class _ExplodingEmbedder:
    """Embedder that raises, to exercise the classification error path."""

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("embedding backend unavailable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding backend unavailable")


# Cosine distance 0.0 — the query sits on top of its results.
_NEAR_EMBEDDER = _StubEmbedder([1.0, 0.0], [1.0, 0.0])
# Cosine distance 1.0 — the query is unlike anything retrieved.
_FAR_EMBEDDER = _StubEmbedder([1.0, 0.0], [0.0, 1.0])


@pytest.fixture
def router() -> RetrievalRouter:
    """Router with no embedder, so the distance signal abstains."""
    return RetrievalRouter()


# ── TestScoreSpreadSignal ────────────────────────────────────────


class TestScoreSpreadSignal:
    """Score spread, isolated by holding the structure signal fired."""

    def test_high_spread_routes_simple(self, router):
        """One signal (structure) is not enough to escalate."""
        verdict = router.classify(_MULTI_HOP_QUERY, _results(_WIDE_SPREAD))
        assert verdict == ROUTER_SIMPLE

    def test_low_spread_routes_complex(self, router):
        """Spread joins structure as a second signal."""
        verdict = router.classify(_MULTI_HOP_QUERY, _results(_NARROW_SPREAD))
        assert verdict == ROUTER_COMPLEX

    def test_signal_fires_only_below_the_threshold(self, router):
        assert router._score_spread_signal(_results([1.0, 0.2])) is False  # spread 0.8
        assert router._score_spread_signal(_results([0.5, 0.2])) is True   # spread 0.3


# ── TestQueryStructureSignal ─────────────────────────────────────


class TestQueryStructureSignal:
    """Query shape, isolated by holding the spread signal fired."""

    def test_multi_hop_routes_complex(self, router):
        assert router.classify(_MULTI_HOP_QUERY, _results(_NARROW_SPREAD)) == ROUTER_COMPLEX

    def test_single_entity_routes_simple(self, router):
        assert router.classify(_SINGLE_ENTITY_QUERY, _results(_NARROW_SPREAD)) == ROUTER_SIMPLE

    def test_neutral_structure_withholds_its_vote(self, router):
        assert router.classify(_NEUTRAL_QUERY, _results(_NARROW_SPREAD)) == ROUTER_SIMPLE

    @pytest.mark.parametrize(
        "query",
        [
            "how many times did I visit Berlin",
            "compare my Rust and Python projects",
            "what is the difference between the two proposals",
            "when did I start at Acme and when did I leave",
            "tell me about both of my mentors",
            "what happened across all of our sessions last year",
            "who runs infra? who owns deploys?",
        ],
    )
    def test_multi_hop_patterns(self, router, query):
        assert router._structure(query) == ROUTER_COMPLEX

    @pytest.mark.parametrize(
        "query",
        [
            "what is my dog's name",
            "who is my manager",
            "where was I born",
            "my birthday",
            "tell me about Acme Corp",
            "favorite restaurant",
        ],
    )
    def test_single_entity_patterns(self, router, query):
        assert router._structure(query) == ROUTER_SIMPLE


# ── TestCandidateCountSignal ─────────────────────────────────────


class TestCandidateCountSignal:
    """Too little evidence to work with, isolated against a wide spread."""

    def test_few_candidates_routes_complex(self, router):
        """Two candidates plus a multi-hop query is two signals."""
        scores = _WIDE_SPREAD[: ROUTER_MIN_CANDIDATES - 1]
        assert router.classify(_MULTI_HOP_QUERY, _results(scores)) == ROUTER_COMPLEX

    def test_enough_candidates_withholds_its_vote(self, router):
        """The same query with the full candidate set stays simple."""
        assert router.classify(_MULTI_HOP_QUERY, _results(_WIDE_SPREAD)) == ROUTER_SIMPLE

    def test_zero_scored_candidates_do_not_count(self, router):
        """A candidate must score above the minimum to count as evidence."""
        assert router.classify(_MULTI_HOP_QUERY, _results([0.9, 0.5, 0.0])) == ROUTER_COMPLEX

    def test_empty_candidates_routes_complex(self, router):
        """No results at all fires both the spread and the count signals."""
        assert router.classify(_NEUTRAL_QUERY, []) == ROUTER_COMPLEX


# ── TestEmbeddingDistanceSignal ──────────────────────────────────


class TestEmbeddingDistanceSignal:
    """Distance between the query and its own top results."""

    def test_far_results_route_complex(self, router):
        """Distance joins the spread signal."""
        verdict = router.classify(_NEUTRAL_QUERY, _results(_NARROW_SPREAD), _FAR_EMBEDDER)
        assert verdict == ROUTER_COMPLEX

    def test_near_results_withhold_the_vote(self, router):
        verdict = router.classify(_NEUTRAL_QUERY, _results(_NARROW_SPREAD), _NEAR_EMBEDDER)
        assert verdict == ROUTER_SIMPLE

    def test_no_embedder_abstains(self, router):
        """Without an embedder the signal cannot fire, so one signal remains."""
        assert router.classify(_NEUTRAL_QUERY, _results(_NARROW_SPREAD)) == ROUTER_SIMPLE

    def test_instance_embedder_used_when_none_passed(self):
        instance_router = RetrievalRouter(embedder=_FAR_EMBEDDER)
        verdict = instance_router.classify(_NEUTRAL_QUERY, _results(_NARROW_SPREAD))
        assert verdict == ROUTER_COMPLEX

    def test_argument_embedder_overrides_instance(self):
        instance_router = RetrievalRouter(embedder=_FAR_EMBEDDER)
        verdict = instance_router.classify(
            _NEUTRAL_QUERY, _results(_NARROW_SPREAD), _NEAR_EMBEDDER
        )
        assert verdict == ROUTER_SIMPLE


# ── TestSignalThreshold ──────────────────────────────────────────


class TestSignalThreshold:
    """Two signals escalate; one never does."""

    @pytest.mark.parametrize(
        "query,scores,embedder,expected",
        [
            # 0 signals
            (_SINGLE_ENTITY_QUERY, _WIDE_SPREAD, _NEAR_EMBEDDER, ROUTER_SIMPLE),
            # 1 signal — spread only
            (_SINGLE_ENTITY_QUERY, _NARROW_SPREAD, _NEAR_EMBEDDER, ROUTER_SIMPLE),
            # 1 signal — structure only
            (_MULTI_HOP_QUERY, _WIDE_SPREAD, _NEAR_EMBEDDER, ROUTER_SIMPLE),
            # 1 signal — distance only
            (_SINGLE_ENTITY_QUERY, _WIDE_SPREAD, _FAR_EMBEDDER, ROUTER_SIMPLE),
            # 2 signals — spread + structure
            (_MULTI_HOP_QUERY, _NARROW_SPREAD, _NEAR_EMBEDDER, ROUTER_COMPLEX),
            # 2 signals — spread + distance
            (_SINGLE_ENTITY_QUERY, _NARROW_SPREAD, _FAR_EMBEDDER, ROUTER_COMPLEX),
            # 3 signals — spread + structure + distance
            (_MULTI_HOP_QUERY, _NARROW_SPREAD, _FAR_EMBEDDER, ROUTER_COMPLEX),
        ],
    )
    def test_two_signals_required(self, router, query, scores, embedder, expected):
        assert router.classify(query, _results(scores), embedder) == expected


# ── TestErrorHandling ────────────────────────────────────────────


class TestErrorHandling:
    """Classification failures never cost an LLM round trip."""

    def test_embedder_failure_defaults_to_simple(self, router):
        """Even with two other signals fired, an error routes simple."""
        verdict = router.classify(
            _MULTI_HOP_QUERY, _results(_NARROW_SPREAD), _ExplodingEmbedder()
        )
        assert verdict == ROUTER_SIMPLE

    def test_malformed_candidates_default_to_simple(self, router):
        class _Broken:
            @property
            def score(self) -> float:
                raise RuntimeError("no score on this candidate")

        assert router.classify(_MULTI_HOP_QUERY, [_Broken()]) == ROUTER_SIMPLE

    def test_non_string_query_defaults_to_simple(self, router):
        assert router.classify(None, _results(_NARROW_SPREAD)) == ROUTER_SIMPLE

    def test_empty_query_routes_simple(self, router):
        """An empty query is structurally simple, leaving one signal."""
        assert router.classify("", _results(_NARROW_SPREAD)) == ROUTER_SIMPLE


def test_distance_signal_reads_stored_vectors():
    """Notes in the vector store are not embedded again."""
    from tests.fakes import FakeEmbedder, FakeZvec

    embedder, zvec = FakeEmbedder(), FakeZvec()
    note = Note(id="n", peer_id="p", content="cats", created_at="2026-01-01", updated_at="2026-01-01")
    result = RetrievalResult(
        note=note, score=1.0, rrf_score=1.0, decay_strength=1.0, provenance_weight=1.0,
        fatigue_factor=1.0, inference_discount=1.0, source="both",
    )
    # The stored vector is far from the query, the text itself is not.
    zvec.insert("n", embedder.embed_document("something else entirely"))
    assert RetrievalRouter(embedder)._distance_signal("cats", [result], embedder) is False
    assert RetrievalRouter(embedder, zvec)._distance_signal("cats", [result], embedder) is True
