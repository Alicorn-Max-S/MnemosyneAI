"""Tests for mnemosyne.refinement.reflective — the MemR3 retrieve/reflect loop."""

import pytest

from mnemosyne.config import (
    MEMR3_MAX_ITERATIONS,
    MEMR3_REFLECT_MAX_RETRIES,
    MEMR3_REFLECT_TEMPERATURE,
    ROUTER_COMPLEX,
    ROUTER_SIMPLE,
)
from mnemosyne.models import MessageResult, Note, ReflectiveResult, RetrievalResult
from mnemosyne.refinement.reflective import ReflectiveRetriever

_TS = "2026-01-01T00:00:00.000Z"


# ── Test doubles ─────────────────────────────────────────────────


def _result(note_id: str, content: str, score: float = 0.5) -> RetrievalResult:
    """Build one RetrievalResult with the given identity and score."""
    note = Note(
        id=note_id, peer_id="peer-1", content=content, created_at=_TS, updated_at=_TS
    )
    return RetrievalResult(
        note=note,
        score=score,
        rrf_score=score,
        decay_strength=1.0,
        provenance_weight=1.0,
        fatigue_factor=1.0,
        inference_discount=1.0,
        source="both",
    )


class _StubRetriever:
    """Serves queued result batches, repeating the last one when exhausted."""

    def __init__(self, batches: list[list[RetrievalResult]]) -> None:
        self._batches = batches
        self.queries: list[str] = []

    async def retrieve(
        self, query: str, peer_id: str, limit: int = 10
    ) -> list[RetrievalResult]:
        self.queries.append(query)
        index = min(len(self.queries) - 1, len(self._batches) - 1)
        return self._batches[index][:limit]

    async def arrange(
        self, results: list[RetrievalResult], limit: int | None = None
    ) -> list[RetrievalResult]:
        return results[:limit]

    @property
    def call_count(self) -> int:
        return len(self.queries)


class _StubRouter:
    """Router returning a fixed verdict, recording what it was asked to judge."""

    def __init__(self, verdict: str) -> None:
        self._verdict = verdict
        self.calls: list[tuple[str, int]] = []

    def classify(self, query, candidates, embedder=None) -> str:
        self.calls.append((query, len(candidates)))
        return self._verdict


class _StubDeriver:
    """Reflect client serving queued payloads; an Exception instance is raised."""

    def __init__(self, payloads: list) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict] = []

    async def call_json(
        self, messages, temperature, max_retries=None, retry_delays=None
    ):
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_retries": max_retries,
                "retry_delays": retry_delays,
            }
        )
        payload = (
            self._payloads.pop(0) if self._payloads else {"action": "answer", "gaps": []}
        )
        if isinstance(payload, Exception):
            raise payload
        return payload

    @property
    def call_count(self) -> int:
        return len(self.calls)


class _StubEmbedder:
    """Gives each distinct content its own orthogonal unit vector."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim
        self._slots: dict[str, int] = {}

    def _vector(self, text: str) -> list[float]:
        slot = self._slots.setdefault(text, len(self._slots) % self._dim)
        vector = [0.0] * self._dim
        vector[slot] = 1.0
        return vector

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


def _build(
    batches: list[list[RetrievalResult]],
    verdict: str = ROUTER_COMPLEX,
    payloads: list | None = None,
    deriver: object | None = _StubDeriver,
) -> tuple[ReflectiveRetriever, _StubRetriever, _StubRouter, _StubDeriver | None]:
    """Wire a ReflectiveRetriever over stubs, returning it with its collaborators."""
    retriever = _StubRetriever(batches)
    router = _StubRouter(verdict)
    client = None if deriver is None else _StubDeriver(payloads or [])
    reflective = ReflectiveRetriever(
        retriever=retriever,
        router=router,
        deriver_client=client,
        embedder=_StubEmbedder(),
    )
    return reflective, retriever, router, client


_ANSWER_NOW = {"evidence": {}, "gaps": [], "action": "answer", "refined_query": None}


def _retrieve_more(refined: str, gaps: list[str] | None = None) -> dict:
    """A reflect payload asking for one more retrieval."""
    return {
        "evidence": {},
        "gaps": gaps or ["still missing something"],
        "action": "retrieve",
        "refined_query": refined,
    }


# ── TestSimpleQueries ────────────────────────────────────────────


class TestSimpleQueries:
    """A simple verdict costs exactly one retrieval and no LLM call."""

    @pytest.mark.asyncio
    async def test_simple_query_skips_loop(self):
        batch = [_result("n1", "alpha"), _result("n2", "beta")]
        reflective, retriever, _, client = _build([batch], verdict=ROUTER_SIMPLE)

        result = await reflective.retrieve("what is my dog's name", "peer-1")

        assert isinstance(result, ReflectiveResult)
        assert result.is_complex is False
        assert result.iterations == 0
        assert [r.note.id for r in result.results] == ["n1", "n2"]
        assert retriever.call_count == 1
        assert client.call_count == 0

    @pytest.mark.asyncio
    async def test_router_judges_the_initial_results(self):
        batch = [_result("n1", "alpha"), _result("n2", "beta")]
        reflective, _, router, _ = _build([batch], verdict=ROUTER_SIMPLE)

        await reflective.retrieve("a query", "peer-1")

        assert router.calls == [("a query", 2)]

    @pytest.mark.asyncio
    async def test_simple_query_tracks_latency(self):
        reflective, _, _, _ = _build([[_result("n1", "alpha")]], verdict=ROUTER_SIMPLE)
        result = await reflective.retrieve("a query", "peer-1")
        assert result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_limit_passed_through(self):
        batch = [_result(f"n{i}", f"note {i}") for i in range(5)]
        reflective, _, _, _ = _build([batch], verdict=ROUTER_SIMPLE)

        result = await reflective.retrieve("a query", "peer-1", limit=2)

        assert len(result.results) == 2


# ── TestComplexQueries ───────────────────────────────────────────


class TestComplexQueries:
    """A complex verdict enters the bounded loop."""

    @pytest.mark.asyncio
    async def test_complex_query_enters_loop(self):
        batch = [_result("n1", "alpha")]
        reflective, retriever, _, client = _build([batch], payloads=[_ANSWER_NOW])

        result = await reflective.retrieve("how many and what", "peer-1")

        assert result.is_complex is True
        assert result.iterations == 1
        assert client.call_count == 1
        # The first iteration reuses the initial retrieval rather than repeating it.
        assert retriever.call_count == 1
        assert [r.note.id for r in result.results] == ["n1"]

    @pytest.mark.asyncio
    async def test_reflect_uses_memr3_settings(self):
        reflective, _, _, client = _build([[_result("n1", "alpha")]], payloads=[_ANSWER_NOW])

        await reflective.retrieve("a complex query", "peer-1")

        call = client.calls[0]
        assert call["temperature"] == MEMR3_REFLECT_TEMPERATURE
        assert call["max_retries"] == MEMR3_REFLECT_MAX_RETRIES
        assert call["messages"][0]["role"] == "system"
        assert "JSON only" in call["messages"][0]["content"]
        assert "a complex query" in call["messages"][1]["content"]

    @pytest.mark.asyncio
    async def test_latency_tracked_for_complex_queries(self):
        reflective, _, _, _ = _build([[_result("n1", "alpha")]], payloads=[_ANSWER_NOW])
        result = await reflective.retrieve("a complex query", "peer-1")
        assert result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_refined_query_drives_the_next_retrieval(self):
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        reflective, retriever, _, _ = _build(
            batches, payloads=[_retrieve_more("when did I move to Oslo"), _ANSWER_NOW]
        )

        await reflective.retrieve("original question", "peer-1")

        assert retriever.queries == ["original question", "when did I move to Oslo"]

    @pytest.mark.asyncio
    async def test_gaps_reformulate_query_without_refined_query(self):
        """A missing refined_query falls back to joining the gaps."""
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        payload = _retrieve_more("", gaps=["where Oslo", "when moved"])
        reflective, retriever, _, _ = _build(batches, payloads=[payload, _ANSWER_NOW])

        await reflective.retrieve("original question", "peer-1")

        assert retriever.queries[1] == "where Oslo when moved"

    @pytest.mark.asyncio
    async def test_results_sorted_by_score_and_truncated(self):
        batches = [
            [_result("n1", "alpha", score=0.2)],
            [_result("n2", "beta", score=0.9), _result("n3", "gamma", score=0.5)],
        ]
        reflective, _, _, _ = _build(
            batches, payloads=[_retrieve_more("more"), _ANSWER_NOW]
        )

        result = await reflective.retrieve("a complex query", "peer-1", limit=2)

        assert [r.note.id for r in result.results] == ["n2", "n3"]


# ── TestEvidenceAccumulation ─────────────────────────────────────


class TestEvidenceAccumulation:
    """Evidence gathers across iterations and carries LLM confirmations."""

    @pytest.mark.asyncio
    async def test_evidence_accumulates_across_iterations(self):
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        reflective, _, _, _ = _build(
            batches, payloads=[_retrieve_more("second query"), _ANSWER_NOW]
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 2
        assert result.evidence == {"n1": "alpha", "n2": "beta"}
        assert {r.note.id for r in result.results} == {"n1", "n2"}

    @pytest.mark.asyncio
    async def test_llm_confirmations_override_raw_content(self):
        batch = [_result("n1", "alpha")]
        confirmed = {
            "evidence": {"n1": "confirmed: the user moved in 2019"},
            "gaps": [],
            "action": "answer",
        }
        reflective, _, _, _ = _build([batch], payloads=[confirmed])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.evidence["n1"] == "confirmed: the user moved in 2019"

    @pytest.mark.asyncio
    async def test_gaps_reported_from_the_last_reflection(self):
        batch = [_result("n1", "alpha")]
        payload = {"evidence": {}, "gaps": ["the move date"], "action": "answer"}
        reflective, _, _, _ = _build([batch], payloads=[payload])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.gaps == ["the move date"]


# ── TestMasking ──────────────────────────────────────────────────


class TestMasking:
    """Notes already gathered are not gathered again."""

    @pytest.mark.asyncio
    async def test_mask_prevents_re_retrieval_of_same_note(self):
        batches = [
            [_result("n1", "alpha")],
            [_result("n1", "alpha"), _result("n2", "beta")],
        ]
        reflective, _, _, _ = _build(
            batches, payloads=[_retrieve_more("second query"), _ANSWER_NOW]
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        ids = [r.note.id for r in result.results]
        assert sorted(ids) == ["n1", "n2"]
        assert len(ids) == len(set(ids))

    @pytest.mark.asyncio
    async def test_mask_drops_near_duplicate_content(self):
        """A different note ID carrying identical content is masked out."""
        batches = [
            [_result("n1", "alpha")],
            [_result("n2", "alpha"), _result("n3", "gamma")],
        ]
        reflective, _, _, _ = _build(
            batches, payloads=[_retrieve_more("second query"), _ANSWER_NOW]
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        ids = {r.note.id for r in result.results}
        assert ids == {"n1", "n3"}
        assert "n2" not in result.evidence

    @pytest.mark.asyncio
    async def test_an_update_is_not_masked_as_a_repeat(self):
        batches = [[
            _result("n1", "I am on vacation in Miami"),
            _result("n2", "I am on vacation in Cuba"),
        ]]
        reflective, _, _, _ = _build(batches, payloads=[_ANSWER_NOW])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert {r.note.id for r in result.results} == {"n1", "n2"}

    @pytest.mark.asyncio
    async def test_distinct_content_is_not_masked(self):
        batches = [
            [_result("n1", "alpha")],
            [_result("n2", "beta"), _result("n3", "gamma")],
        ]
        reflective, _, _, _ = _build(
            batches, payloads=[_retrieve_more("second query"), _ANSWER_NOW]
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        assert {r.note.id for r in result.results} == {"n1", "n2", "n3"}

    @pytest.mark.asyncio
    async def test_masking_does_not_need_an_embedder(self):
        batches = [
            [_result("n1", "alpha")],
            [_result("n1", "alpha"), _result("n2", "Alpha.")],
        ]
        retriever = _StubRetriever(batches)
        reflective = ReflectiveRetriever(
            retriever=retriever,
            router=_StubRouter(ROUTER_COMPLEX),
            deriver_client=_StubDeriver([_retrieve_more("second"), _ANSWER_NOW]),
            embedder=None,
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        # n1 is masked by ID; n2 says the same word for word.
        assert {r.note.id for r in result.results} == {"n1"}


# ── TestEarlyStopping ────────────────────────────────────────────


class TestEarlyStopping:
    """The loop exits as soon as more retrieval cannot help."""

    @pytest.mark.asyncio
    async def test_stops_when_action_is_answer(self):
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        reflective, retriever, _, client = _build(batches, payloads=[_ANSWER_NOW])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 1
        assert retriever.call_count == 1
        assert client.call_count == 1

    @pytest.mark.asyncio
    async def test_stops_when_gaps_empty(self):
        """An empty gap list ends the loop even when the action says retrieve."""
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        payload = {
            "evidence": {},
            "gaps": [],
            "action": "retrieve",
            "refined_query": "another try",
        }
        reflective, retriever, _, _ = _build(batches, payloads=[payload])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 1
        assert retriever.call_count == 1

    @pytest.mark.asyncio
    async def test_stops_at_max_iterations(self):
        """A client that always asks for more is capped by the iteration budget."""
        batches = [[_result(f"n{i}", f"note {i}")] for i in range(6)]
        payloads = [_retrieve_more(f"query {i}") for i in range(6)]
        reflective, retriever, _, client = _build(batches, payloads=payloads)

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == MEMR3_MAX_ITERATIONS
        assert retriever.call_count == MEMR3_MAX_ITERATIONS
        assert client.call_count == MEMR3_MAX_ITERATIONS


# ── TestFailureHandling ──────────────────────────────────────────


class TestFailureHandling:
    """Reflect failures degrade to whatever was already gathered."""

    @pytest.mark.asyncio
    async def test_reflect_exception_returns_partial_results(self):
        batch = [_result("n1", "alpha"), _result("n2", "beta")]
        reflective, _, _, _ = _build(
            [batch], payloads=[RuntimeError("nousresearch is down")]
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.is_complex is True
        assert result.iterations == 1
        assert {r.note.id for r in result.results} == {"n1", "n2"}
        assert result.evidence == {"n1": "alpha", "n2": "beta"}

    @pytest.mark.asyncio
    async def test_failure_on_later_iteration_keeps_earlier_evidence(self):
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        reflective, _, _, _ = _build(
            batches,
            payloads=[_retrieve_more("second query"), RuntimeError("timeout")],
        )

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 2
        assert result.evidence == {"n1": "alpha", "n2": "beta"}

    @pytest.mark.asyncio
    async def test_malformed_json_breaks_the_loop(self):
        batch = [_result("n1", "alpha")]
        reflective, retriever, _, _ = _build([batch], payloads=["not valid json {{"])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 1
        assert retriever.call_count == 1
        assert [r.note.id for r in result.results] == ["n1"]

    @pytest.mark.asyncio
    async def test_non_object_response_breaks_the_loop(self):
        reflective, _, _, _ = _build([[_result("n1", "alpha")]], payloads=[["a", "list"]])
        result = await reflective.retrieve("a complex query", "peer-1")
        assert result.iterations == 1

    @pytest.mark.asyncio
    async def test_json_string_payload_is_parsed(self):
        """A client returning raw JSON text is parsed rather than rejected."""
        batches = [[_result("n1", "alpha")], [_result("n2", "beta")]]
        payload = '{"evidence": {}, "gaps": ["more"], "action": "retrieve", "refined_query": "next"}'
        reflective, retriever, _, _ = _build(batches, payloads=[payload, _ANSWER_NOW])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.iterations == 2
        assert retriever.queries[1] == "next"

    @pytest.mark.asyncio
    async def test_no_reflect_client_stops_after_first_pass(self):
        batch = [_result("n1", "alpha")]
        reflective, retriever, _, _ = _build([batch], deriver=None)

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.is_complex is True
        assert result.iterations == 1
        assert retriever.call_count == 1
        assert [r.note.id for r in result.results] == ["n1"]

    @pytest.mark.asyncio
    async def test_complex_query_with_no_results(self):
        reflective, _, _, _ = _build([[]], payloads=[_ANSWER_NOW])

        result = await reflective.retrieve("a complex query", "peer-1")

        assert result.results == []
        assert result.is_complex is True
        assert result.evidence == {}


# ── Nothing answers it ──────────────────────────────────────────────


def _not_found(evidence: dict | None = None, refined: str | None = "other words") -> dict:
    """A reflect payload saying that nothing answers the question."""
    return {"evidence": evidence or {}, "gaps": [], "action": "not_found", "refined_query": refined}


class TestNotFound:
    async def test_takes_two_searches(self):
        batches = [[_result("n1", "a")], [_result("n2", "b")]]
        reflective, retriever, _, client = _build(batches, payloads=[_not_found(), _not_found()])
        result = await reflective.retrieve("q", "p")
        assert result.not_found and result.iterations == 2
        assert retriever.queries == ["q", "other words"]
        assert {r.note.id for r in result.results} == {"n1", "n2"}  # still listed

    async def test_the_second_search_can_find_the_answer(self):
        batches = [[_result("n1", "a")], [_result("n2", "b")]]
        reflective, *_ = _build(batches, payloads=[_not_found(), _ANSWER_NOW])
        assert not (await reflective.retrieve("q", "p")).not_found

    async def test_not_when_the_reply_names_an_answer(self):
        reflective, *_ = _build(
            [[_result("n1", "a")]], payloads=[_not_found({"n1": "a fact"})]
        )
        result = await reflective.retrieve("q", "p")
        assert not result.not_found and result.iterations == 1

    async def test_an_invented_id_is_no_answer(self):
        payload = _not_found({"made-up": "a fact"})
        reflective, *_ = _build([[_result("n1", "a")]], payloads=[payload, payload])
        assert (await reflective.retrieve("q", "p")).not_found

    async def test_not_when_the_searches_found_nothing_at_all(self):
        reflective, *_ = _build([[]], payloads=[_not_found(refined=None)] * 3)
        assert not (await reflective.retrieve("q", "p")).not_found

    async def test_not_for_a_simple_question_or_after_a_failure(self):
        reflective, *_ = _build([[_result("n1", "a")]], verdict=ROUTER_SIMPLE)
        assert not (await reflective.retrieve("q", "p")).not_found
        reflective, *_ = _build([[_result("n1", "a")]], payloads=[_not_found(), RuntimeError()])
        assert not (await reflective.retrieve("q", "p")).not_found

    async def test_the_last_round_is_told_that_it_is(self):
        reflective, _, _, client = _build(
            [[_result("n1", "a")]], payloads=[_retrieve_more("x"), _retrieve_more("y")]
        )
        await reflective.retrieve("q", "p")
        prompts = [c["messages"][1]["content"] for c in client.calls]
        assert ["No search is left" in p for p in prompts] == [False, False, True]
        assert "- q\n- x\n- y" in prompts[2]


class TestMessages:
    async def test_messages_are_a_list_of_their_own_with_the_cited_ones_first(self):
        reflective, _, _, client = _build(
            [[_result("n1", "a")]],
            payloads=[_retrieve_more("x"), {**_ANSWER_NOW, "evidence": {"m5": "it"}}],
        )

        class _Search:
            """Finds three more messages each time."""

            async def search(self, query, peer_id, limit, exclude):
                assert [n.id for n in exclude] == ["n1"]
                return [MessageResult(message_id=f"m{i}", created_at="2026-01-01T00:00:00Z",
                                      trust="user", excerpt=f"text {i}", score=1)
                        for i in range(limit)]

        reflective._messages = _Search()
        result = await reflective.retrieve("q", "p")
        assert [m.message_id for m in result.messages] == ["m5", "m0", "m1"]
        prompt = client.calls[1]["messages"][1]["content"]
        assert 'Messages:\n- m0: 2026-01-01, message: "text 0"' in prompt and "- m5: " in prompt
