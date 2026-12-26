"""Tests for Gemini client, Dreamer prompts, and task builder."""

import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types

from mnemosyne.config import (
    DREAMER_LINK_TEMPERATURE,
    DREAMER_MAX_OUTPUT_TOKENS,
    DREAMER_RELATION_TEMPERATURE,
    DREAMER_STATEMENT_TEMPERATURE,
    DREAMER_VERIFY_TEMPERATURE,
    LINK_NOTES_PER_REQUEST,
    GEMINI_MODEL,
    LIMIT_KINDS,
    PROFILE_LIMIT_SECTIONS,
    PROFILE_SECTIONS,
    RELATION_PAIRS_PER_REQUEST,
    STATEMENT_MAX_CHARS,
)
from mnemosyne.dreamer.gemini_client import (
    GeminiBatchError,
    GeminiClient,
    GeminiTimeoutError,
)
from mnemosyne.dreamer.prompts import (
    LINK_GENERATION_PROMPT,
    RELATION_PROMPT,
    STATEMENT_PROMPT,
    VERIFY_PROMPT,
)
from mnemosyne.dreamer.relations import Pair
from mnemosyne.dreamer.statements import Group
from mnemosyne.dreamer.task_builder import (
    build_link_requests,
    build_relation_requests,
    build_statement_requests,
    build_verify_requests,
)
from mnemosyne.models import Link, Note


# ── Helpers ───────────────────────────────────────────────────────


def _make_note(note_id: str = "note_1", peer_id: str = "peer_1",
               content: str = "Some fact", **kwargs) -> Note:
    """Create a minimal Note for testing."""
    defaults = {
        "id": note_id,
        "peer_id": peer_id,
        "content": content,
        "created_at": "2026-01-01T00:00:00.000Z",
        "updated_at": "2026-01-01T00:00:00.000Z",
    }
    defaults.update(kwargs)
    return Note(**defaults)


def _make_link(source: str = "n1", target: str = "n2",
               link_type: str = "semantic") -> Link:
    """Create a minimal Link for testing."""
    return Link(
        id="link_1",
        source_note_id=source,
        target_note_id=target,
        link_type=link_type,
        created_at="2026-01-01T00:00:00.000Z",
    )


def _mock_state(name: str) -> MagicMock:
    """Create a mock job state with a .name attribute."""
    state = MagicMock()
    state.name = name
    return state


def _mock_job(name: str = "batches/123", state: str = "JOB_STATE_SUCCEEDED") -> MagicMock:
    """Create a mock batch job object."""
    job = MagicMock()
    job.name = name
    job.state = _mock_state(state)
    return job


def _mock_response(text: str) -> types.InlinedResponse:
    """Create an inlined batch response, in the SDK's own types, with text content."""
    return types.InlinedResponse(
        response=types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))]
        )
    )


@pytest.fixture
def gemini_client():
    """GeminiClient with fully mocked google.genai.Client."""
    mock_sdk = MagicMock()
    with patch("mnemosyne.dreamer.gemini_client.genai.Client", return_value=mock_sdk):
        client = GeminiClient(api_key="test-key")
    return client, mock_sdk


# ── GeminiClient Tests ────────────────────────────────────────────


class TestGeminiClientSubmit:
    async def test_submit_batch_returns_job_name(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.create.return_value = _mock_job("batches/abc")

        result = await client.submit_batch([{"test": "req"}], "test-batch")

        assert result == "batches/abc"

    async def test_submit_batch_passes_correct_args(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.create.return_value = _mock_job()
        requests = [{"contents": "test"}]

        await client.submit_batch(requests, "my-batch")

        mock_sdk.batches.create.assert_called_once_with(
            model=GEMINI_MODEL,
            src=requests,
            config={"display_name": "my-batch"},
        )


class TestGeminiClientPoll:
    async def test_poll_succeeds_immediately(self, gemini_client):
        client, mock_sdk = gemini_client
        job = _mock_job(state="JOB_STATE_SUCCEEDED")
        mock_sdk.batches.get.return_value = job

        result = await client.poll_until_done("batches/123", poll_interval=0.01)

        assert result is job

    async def test_poll_waits_then_succeeds(self, gemini_client):
        client, mock_sdk = gemini_client
        running_job = _mock_job(state="JOB_STATE_RUNNING")
        done_job = _mock_job(state="JOB_STATE_SUCCEEDED")
        mock_sdk.batches.get.side_effect = [running_job, done_job]

        with patch("mnemosyne.dreamer.gemini_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await client.poll_until_done("batches/123", poll_interval=5.0)

        assert result is done_job
        mock_sleep.assert_called_once_with(5.0)

    async def test_poll_raises_on_failed(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.get.return_value = _mock_job(state="JOB_STATE_FAILED")

        with pytest.raises(GeminiBatchError, match="FAILED"):
            await client.poll_until_done("batches/123", poll_interval=0.01)

    async def test_poll_raises_on_cancelled(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.get.return_value = _mock_job(state="JOB_STATE_CANCELLED")

        with pytest.raises(GeminiBatchError, match="CANCELLED"):
            await client.poll_until_done("batches/123", poll_interval=0.01)

    async def test_poll_raises_on_expired(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.get.return_value = _mock_job(state="JOB_STATE_EXPIRED")

        with pytest.raises(GeminiBatchError, match="EXPIRED"):
            await client.poll_until_done("batches/123", poll_interval=0.01)

    async def test_poll_raises_on_timeout(self, gemini_client):
        client, mock_sdk = gemini_client
        mock_sdk.batches.get.return_value = _mock_job(state="JOB_STATE_RUNNING")

        # max_time=0 ensures the first elapsed check triggers timeout
        with patch("mnemosyne.dreamer.gemini_client.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(GeminiTimeoutError, match="still in state"):
                await client.poll_until_done("batches/123", poll_interval=0.01, max_time=0.0)


class TestGeminiClientResults:
    async def test_get_results_parses_inline(self, gemini_client):
        client, _ = gemini_client
        job = MagicMock()
        job.dest.inlined_responses = [
            _mock_response('{"links": []}'),
            _mock_response('{"patterns": [{"content": "test"}]}'),
        ]

        results = await client.get_results(job)

        assert len(results) == 2
        assert results[0] == {"links": []}
        assert results[1] == {"patterns": [{"content": "test"}]}

    async def test_get_results_keeps_slot_of_unparseable(self, gemini_client):
        client, _ = gemini_client
        job = MagicMock()
        job.dest.inlined_responses = [
            _mock_response('{"valid": true}'),
            _mock_response("not json at all"),
            _mock_response('{"also_valid": true}'),
        ]

        results = await client.get_results(job)

        assert results == [{"valid": True}, None, {"also_valid": True}]

    async def test_get_results_empty_responses(self, gemini_client):
        client, _ = gemini_client
        job = MagicMock()
        job.dest.inlined_responses = []

        results = await client.get_results(job)

        assert results == []

    async def test_get_results_no_dest(self, gemini_client):
        client, _ = gemini_client
        job = MagicMock(spec=[])  # No attributes at all

        results = await client.get_results(job)

        assert results == []


# ── Prompt Tests ──────────────────────────────────────────────────


class TestPrompts:
    def test_link_prompt_is_nonempty(self):
        assert isinstance(LINK_GENERATION_PROMPT, str)
        assert len(LINK_GENERATION_PROMPT) > 50

    def test_link_prompt_specifies_json_format(self):
        assert "source_id" in LINK_GENERATION_PROMPT
        assert "target_id" in LINK_GENERATION_PROMPT
        assert "link_type" in LINK_GENERATION_PROMPT
        assert "strength" in LINK_GENERATION_PROMPT

    def test_link_prompt_mentions_link_types(self):
        assert "semantic" in LINK_GENERATION_PROMPT
        assert "causal" in LINK_GENERATION_PROMPT
        assert "temporal" in LINK_GENERATION_PROMPT

    def test_relation_prompt_names_every_answer(self):
        for word in ("same", "update", "conflict", "separate", "quote_a", "quote_b", "still"):
            assert f'"{word}"' in RELATION_PROMPT

    def test_statement_prompts_name_what_code_reads(self):
        for word in ("kind", "content", "about", "when", "section", "keywords", "evidence",
                     "limit", "talk", "disputed_by", "replaces", "supported", "refused",
                     *(s for s in PROFILE_SECTIONS if s not in PROFILE_LIMIT_SECTIONS)):
            assert f'"{word}"' in STATEMENT_PROMPT
        for word in ("about", "meant", "over", "adds", "verdict", "same_as", "clear", "lasts", "harm",
                     "limit", "keeps", "kind"):
            assert f'"{word}"' in VERIFY_PROMPT
        for word in LIMIT_KINDS:
            assert f'"{word}"' in STATEMENT_PROMPT and f'"{word}"' in VERIFY_PROMPT
        assert str(STATEMENT_MAX_CHARS) in STATEMENT_PROMPT

    def test_only_checked_code_creates_replacements_and_conflicts(self):
        assert "contradicts" not in LINK_GENERATION_PROMPT
        assert "supersedes" not in LINK_GENERATION_PROMPT

# ── Task Builder Tests ────────────────────────────────────────────


def _assert_request_structure(req: dict, expected_temp: float) -> None:
    """Verify the SDK accepts a request dict and that it carries the right settings."""
    parsed = types.InlinedRequest.model_validate(req)

    assert len(parsed.contents) == 1
    assert parsed.contents[0].role == "user"
    assert parsed.contents[0].parts[0].text

    assert parsed.config.system_instruction.parts[0].text
    assert parsed.config.temperature == expected_temp
    assert parsed.config.response_mime_type == "application/json"


class TestBuildLinkRequests:
    def test_structure(self):
        notes = [_make_note(f"n{i}") for i in range(3)]
        requests = build_link_requests(notes, [])

        assert len(requests) == 1
        _assert_request_structure(requests[0], DREAMER_LINK_TEMPERATURE)

    def test_batching(self):
        notes = [_make_note(f"n{i}") for i in range(25)]
        requests = build_link_requests(notes, [])

        assert len(requests) == 2

    def test_includes_existing_links(self):
        notes = [_make_note("n1"), _make_note("n2")]
        existing = [_make_link("n1", "n2")]
        requests = build_link_requests(notes, existing)

        user_text = requests[0]["contents"][0]["parts"][0]["text"]
        payload = json.loads(user_text)
        assert len(payload["existing_links_to_skip"]) > 0

    def test_empty_notes(self):
        requests = build_link_requests([], [])
        assert requests == []


class TestBuildRelationRequests:
    @staticmethod
    def _pairs(count: int) -> list[Pair]:
        return [
            Pair(_make_note(f"a{i}"), _make_note(f"b{i}"),
                 older_text={"words": f"fact {i}"}, newer_text={"words": "é"})
            for i in range(count)
        ]

    def test_structure(self):
        request, = build_relation_requests(self._pairs(1))
        # Both backends know what to make of it; see ChatBatchClient.
        assert request["config"].pop("thinking_config") == {"thinking_level": "minimal"}
        assert request["config"]["max_output_tokens"] == DREAMER_MAX_OUTPUT_TOKENS
        _assert_request_structure(request, DREAMER_RELATION_TEMPERATURE)

    def test_batches_are_numbered_from_one(self):
        requests = build_relation_requests(self._pairs(RELATION_PAIRS_PER_REQUEST + 1))
        texts = [r["contents"][0]["parts"][0]["text"] for r in requests]
        assert json.loads(texts[1])["pairs"] == [
            {"pair": 1, "a": {"words": f"fact {RELATION_PAIRS_PER_REQUEST}"}, "b": {"words": "é"}}
        ]
        assert len(json.loads(texts[0])["pairs"]) == RELATION_PAIRS_PER_REQUEST

    def test_empty_pairs(self):
        assert build_relation_requests([]) == []


class TestBuildStatementRequests:
    def test_structure(self):
        note = _make_note("n1")
        group = Group({1: note}, {"n1"}, [{"n": 1, "words": "é"}], {"S1": note})
        plain, again = build_statement_requests(
            [group, replace(group, refused=[{"content": "x", "why": "y"}])]
        )
        assert plain["config"].pop("thinking_config") == {"thinking_level": "minimal"}
        _assert_request_structure(plain, DREAMER_STATEMENT_TEMPERATURE)
        shown = json.loads(plain["contents"][0]["parts"][0]["text"])
        assert shown.pop("today")
        assert shown == {
            "notes": [{"n": 1, "words": "é"}], "statements": [{"id": "S1", "content": "Some fact"}],
        }
        assert "refused" in json.loads(again["contents"][0]["parts"][0]["text"])

    def test_the_check_reasons_and_is_numbered_per_request(self):
        requests = build_verify_requests([{"statement": str(i)} for i in range(11)])
        assert "thinking_config" not in requests[0]["config"]
        _assert_request_structure(requests[0], DREAMER_VERIFY_TEMPERATURE)
        last = json.loads(requests[1]["contents"][0]["parts"][0]["text"])
        assert last["statements"] == [{"n": 1, "statement": "10"}]
        assert build_verify_requests([]) == []
