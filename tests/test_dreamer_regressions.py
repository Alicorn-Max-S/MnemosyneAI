"""Regression tests: the Dreamer against the real google-genai SDK, and its retries."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock, MagicMock

import pytest
from google import genai
from google.genai import types

from mnemosyne.config import DREAMER_POLL_MAX_ERRORS
from mnemosyne.dreamer import DreamerOrchestrator, GeminiBatchError, GeminiClient, GeminiError
from mnemosyne.dreamer.relations import Pair
from mnemosyne.dreamer.task_builder import build_relation_requests
from mnemosyne.models import NewNote, Note
from mnemosyne.pipeline.note_writer import NoteWriter
from tests.fakes import FakeColBERT, FakeEmbedder, FakeZvec


def _answer(payload: object) -> dict:
    """Return an inlined batch response carrying a JSON answer, in wire format."""
    return {"response": {"candidates": [
        {"content": {"role": "model", "parts": [{"text": json.dumps(payload)}]}}
    ]}}


class _FakeGemini:
    """A local HTTP server speaking the Gemini batch endpoints."""

    def __init__(self) -> None:
        """Start serving on a free port."""
        self.submitted: list[dict] = []
        self.answers: list[dict] = []
        self.state = "BATCH_STATE_SUCCEEDED"
        self.failing_polls = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            """Answers batch creation and polling."""

            def _send(self, status: int, body: dict) -> None:
                """Send a JSON response."""
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                """Accept a batch."""
                length = int(self.headers["Content-Length"])
                outer.submitted.append(json.loads(self.rfile.read(length)))
                self._send(200, {"name": "batches/1", "metadata": {"state": "BATCH_STATE_PENDING"}})

            def do_GET(self) -> None:
                """Report the batch's state and results."""
                if outer.failing_polls > 0:
                    outer.failing_polls -= 1
                    self._send(500, {"error": {"code": 500, "message": "boom"}})
                    return
                self._send(200, {
                    "name": "batches/1",
                    "metadata": {
                        "state": outer.state,
                        "output": {"inlinedResponses": {"inlinedResponses": (
                            [_answer(_SUPPORTED)] if len(outer.submitted) > 1 else outer.answers
                        )}},
                    },
                })

            def log_message(self, *args: object) -> None:
                """Stay quiet."""

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def close(self) -> None:
        """Stop serving."""
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server() -> Iterator[_FakeGemini]:
    """A running fake Gemini server."""
    fake = _FakeGemini()
    yield fake
    fake.close()


@pytest.fixture
def gemini(server, monkeypatch) -> GeminiClient:
    """A GeminiClient whose real SDK client talks to the fake server."""
    monkeypatch.setattr("mnemosyne.dreamer.gemini_client.DREAMER_POLL_INTERVAL", 0.0)
    client = GeminiClient(api_key="test")
    client._client = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            base_url=server.url, retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
    return client


def _orchestrator(store, backend) -> DreamerOrchestrator:
    """Wire an orchestrator to fakes."""
    embedder, zvec = FakeEmbedder(), FakeZvec()
    return DreamerOrchestrator(
        store, embedder, zvec, backend, deriver=None,
        note_writer=NoteWriter(store, embedder, zvec, colbert_reranker=FakeColBERT()),
    )


async def _two_notes(store):
    """Create a peer with two unrelated buffered notes."""
    peer = await store.create_peer("Max")
    a = await store.create_note(peer.id, "cats sleep all day")
    b = await store.create_note(peer.id, "quantum computing research")
    return peer, a, b


_STATEMENT = {
    "kind": "fact", "content": "The user has cats that sleep all day.", "about": "user",
    "when": "Matters when talking about pets.", "section": None, "keywords": ["cats"],
    "evidence": [{"n": 1, "quote": "cats sleep all day"}],
}
_SUPPORTED = {"verdicts": [{"n": 1, "about": "user", "meant": True, "over": False,
                            "adds": None, "verdict": "supported", "same_as": None}]}


def _good_answers(a: str, b: str) -> list[dict]:
    """Answers for a cycle of two unrelated notes: links, statements."""
    return [
        _answer({"links": [{"source_id": a, "target_id": b, "link_type": "semantic"}]}),
        _answer({"statements": [_STATEMENT]}),
    ]


class TestRealSDK:
    async def test_full_cycle(self, store, server, gemini):
        peer, a, b = await _two_notes(store)
        server.answers = _good_answers(a.id, b.id)

        result = await _orchestrator(store, gemini).run_cycle(peer.id)

        assert (result.links_created, result.statements_found) == (1, 1)
        assert (result.requests_sent, result.requests_failed) == (3, 0)
        batch, check, _ = server.submitted  # the last one looks for missed limits
        shown = json.loads(check["batch"]["inputConfig"]["requests"]["requests"][0]
                           ["request"]["contents"][0]["parts"][0]["text"])
        assert shown["statements"][0]["statement"] == _STATEMENT["content"]
        request = batch["batch"]["inputConfig"]["requests"]["requests"][0]["request"]
        assert request["systemInstruction"]["parts"][0]["text"]
        assert request["generationConfig"]["temperature"] == 0.3
        assert request["generationConfig"]["responseMimeType"] == "application/json"

        (inference,) = await store.list_notes(peer.id, note_type="inference")
        assert inference.importance > 0
        assert await store.get_note_ids_with_colbert_tokens([inference.id])

    async def test_failed_request_keeps_later_results_in_place(self, store, server, gemini):
        """One failed request used to shift every later result onto the wrong task."""
        peer, a, b = await _two_notes(store)
        server.answers = _good_answers(a.id, b.id)
        server.answers[0] = {"error": {"code": 13, "message": "internal"}}

        result = await _orchestrator(store, gemini).run_cycle(peer.id)

        assert (result.links_created, result.statements_found) == (0, 1)
        assert result.requests_failed == 1

    async def test_polling_survives_passing_server_errors(self, server, gemini):
        server.failing_polls = DREAMER_POLL_MAX_ERRORS - 1
        job = await gemini.poll_until_done("batches/1", poll_interval=0.0)
        assert job.name == "batches/1"

        server.failing_polls = DREAMER_POLL_MAX_ERRORS
        with pytest.raises(GeminiError, match="Polling"):
            await gemini.poll_until_done("batches/1", poll_interval=0.0)

    async def test_failed_job(self, server, gemini):
        server.state = "BATCH_STATE_FAILED"
        with pytest.raises(GeminiBatchError):
            await gemini.poll_until_done("batches/1", poll_interval=0.0)

    async def test_partial_success_is_terminal(self, gemini):
        gemini._client = MagicMock()
        gemini._client.batches.get.return_value = types.BatchJob(
            name="batches/1", state=types.JobState.JOB_STATE_PARTIALLY_SUCCEEDED
        )
        assert (await gemini.poll_until_done("batches/1", max_time=0.0)).name == "batches/1"

    async def test_thoughts_and_blocked_answers(self, gemini):
        part = types.Part
        job = types.BatchJob(dest=types.BatchJobDestination(inlined_responses=[
            types.InlinedResponse(response=types.GenerateContentResponse(candidates=[
                types.Candidate(content=types.Content(parts=[
                    part(text="let me think {", thought=True), part(text='{"a":'), part(text=" 1}"),
                ]))
            ])),
            types.InlinedResponse(response=types.GenerateContentResponse(candidates=[
                types.Candidate(finish_reason=types.FinishReason.SAFETY)
            ])),
            types.InlinedResponse(),
        ]))
        assert await gemini.get_results(job) == [{"a": 1}, None, None]


class TestCycles:
    @staticmethod
    def _backend(results: list) -> AsyncMock:
        """A backend that returns the given results."""
        backend = AsyncMock(spec=["submit_batch", "poll_until_done", "get_results"])
        backend.submit_batch = AsyncMock(return_value="job")
        backend.poll_until_done = AsyncMock()
        backend.get_results = AsyncMock(return_value=results)
        return backend

    @pytest.mark.parametrize("failure", ["raises", "no_results"])
    async def test_failed_batch_is_retried_next_cycle(self, store, failure):
        peer, a, b = await _two_notes(store)
        backend = self._backend([None, None])
        if failure == "raises":
            backend.submit_batch.side_effect = GeminiError("down")
        orchestrator = _orchestrator(store, backend)
        assert (await orchestrator.run_cycle(peer.id)).links_created == 0
        assert not await store.get_buffered_notes(peer.id)

        backend.submit_batch.side_effect = None
        backend.get_results.return_value = [
            {"links": [{"source_id": a.id, "target_id": b.id, "link_type": "causal"}]},
            {"statements": []},
        ]
        assert (await orchestrator.run_cycle(peer.id)).links_created == 1

        backend.submit_batch.reset_mock()
        await orchestrator.run_cycle(peer.id)
        backend.submit_batch.assert_not_called()

    async def test_new_note_is_checked_against_earlier_ones(self, store):
        """Conflicts must be found between notes from different cycles."""
        peer = await store.create_peer("Max")
        backend = self._backend([{"links": []}, {"statements": []}])
        orchestrator = _orchestrator(store, backend)
        writer = orchestrator._statements._writer
        await writer.save(peer.id, [NewNote(content="I always eat red meat daily")])
        await orchestrator.run_cycle(peer.id)

        await writer.save(peer.id, [NewNote(content="I never eat red meat daily")])
        backend.get_results.return_value = None
        backend.get_results.side_effect = [
            [{"relations": [{"pair": 1, "relation": "conflict", "quote_a": "always eat red meat",
                             "quote_b": "never eat red meat"}]}],
            [{"links": []}, {"statements": []}],
        ]
        result = await orchestrator.run_cycle(peer.id)
        assert result.contradictions_found == 1

    async def test_malformed_items_are_skipped(self, store):
        peer, a, b = await _two_notes(store)
        good = {"source_id": a.id, "target_id": b.id, "link_type": "causal"}
        backend = self._backend([
            {"links": ["x", None, good]},
            {"statements": [7, {"content": 3}, _STATEMENT | {"keywords": None, "evidence": [
                5, {"n": "x", "quote": "cats"}, {"quote": 3}, *_STATEMENT["evidence"],
            ]}], "supported": [None, {"id": "S9"}, 4]},
        ])
        backend.get_results.side_effect = [
            backend.get_results.return_value, [{"verdicts": [None, {"n": "x"}, *_SUPPORTED["verdicts"]]}],
        ]
        result = await _orchestrator(store, backend).run_cycle(peer.id)
        assert (result.links_created, result.statements_found) == (1, 1)


async def test_the_real_sdk_takes_a_relation_request(server, gemini):
    pair = Pair(*[Note(id=i, peer_id="p", content=i, created_at="x", updated_at="x") for i in "ab"])
    await gemini.submit_batch(build_relation_requests([pair]), "relations")
    request = server.submitted[0]["batch"]["inputConfig"]["requests"]["requests"][0]["request"]
    assert request["generationConfig"]["thinkingConfig"] == {"thinking_level": "MINIMAL"}
