"""Gemini Batch API wrapper for Dreamer background processing."""

import asyncio
import logging
import time

import httpx
from google import genai
from google.genai import errors as genai_errors

from mnemosyne.config import (
    DREAMER_MAX_POLL_TIME,
    DREAMER_POLL_INTERVAL,
    DREAMER_POLL_MAX_ERRORS,
    GEMINI_MODEL,
)
from mnemosyne.utils.jsonparse import parse_json_object

logger = logging.getLogger(__name__)


class GeminiError(Exception):
    """Base exception for Gemini Batch API failures."""


class GeminiTimeoutError(GeminiError):
    """Raised when polling exceeds the maximum allowed time."""


class GeminiBatchError(GeminiError):
    """Raised when a batch job ends in FAILED, CANCELLED, or EXPIRED state."""


_TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}

_FAILURE_STATES = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


_SDK_ERRORS = (genai_errors.APIError, httpx.HTTPError)


def _is_transient(exc: Exception) -> bool:
    """Return whether an SDK error is worth retrying (network, 429, or 5xx)."""
    if isinstance(exc, genai_errors.APIError):
        return exc.code == 429 or exc.code >= 500
    return True


def _response_text(item: object) -> str:
    """Return the answer text of one inlined batch response.

    The SDK wraps each answer: ``item.response`` is a GenerateContentResponse
    and ``item.error`` is set instead when that request failed.

    Raises:
        ValueError: If the request failed or its response holds no text.
    """
    if item.error is not None:
        raise ValueError(f"request failed: {item.error}")
    candidates = item.response.candidates if item.response is not None else None
    if not candidates:
        raise ValueError("response has no candidates")
    content = candidates[0].content
    parts = (content.parts if content is not None else None) or []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    if not text:
        raise ValueError(f"response has no text ({candidates[0].finish_reason})")
    return text


class GeminiClient:
    """Thin async wrapper around the google-genai SDK for batch operations."""

    def __init__(self, api_key: str | None = None, model: str = GEMINI_MODEL) -> None:
        """Initialize the Gemini client.

        Args:
            api_key: Gemini API key. If None, the SDK reads from GEMINI_API_KEY env var.
            model: Gemini model that runs the batches.
        """
        self._model = model
        if api_key is not None:
            self._client = genai.Client(api_key=api_key)
        else:
            self._client = genai.Client()
        logger.info("GeminiClient initialized")

    async def submit_batch(self, requests: list[dict], display_name: str) -> str:
        """Submit a batch of requests to the Gemini Batch API.

        Args:
            requests: List of request dicts in Gemini batch format.
            display_name: Human-readable name for the batch job.

        Returns:
            The batch job name string.

        Raises:
            GeminiError: If the batch cannot be submitted.
        """
        try:
            job = await asyncio.to_thread(
                self._client.batches.create,
                model=self._model,
                src=requests,
                config={"display_name": display_name},
            )
        except _SDK_ERRORS as exc:
            raise GeminiError(f"Batch submission failed: {exc}") from exc
        logger.info("Submitted batch '%s' with %d requests: %s", display_name, len(requests), job.name)
        return job.name

    async def poll_until_done(
        self,
        job_name: str,
        poll_interval: float = DREAMER_POLL_INTERVAL,
        max_time: float = DREAMER_MAX_POLL_TIME,
    ) -> object:
        """Poll a batch job until it reaches a terminal state.

        Args:
            job_name: The batch job name returned by submit_batch.
            poll_interval: Seconds between poll attempts.
            max_time: Maximum total seconds to wait before raising timeout.

        Returns:
            The completed batch job object.

        Raises:
            GeminiTimeoutError: If max_time is exceeded.
            GeminiBatchError: If the job ends in a failure state.
            GeminiError: If the job's state cannot be read.
        """
        start = time.monotonic()
        state = None
        poll_errors = 0

        while True:
            # A batch can run for hours, so a passing network or server error
            # must not abandon a job that is already paid for.
            try:
                job = await asyncio.to_thread(self._client.batches.get, name=job_name)
            except _SDK_ERRORS as exc:
                poll_errors += 1
                if not _is_transient(exc) or poll_errors >= DREAMER_POLL_MAX_ERRORS:
                    raise GeminiError(f"Polling batch {job_name} failed: {exc}") from exc
                logger.warning("Poll %d of batch %s failed: %s", poll_errors, job_name, exc)
            else:
                poll_errors = 0
                state = job.state.name if hasattr(job.state, "name") else str(job.state)
                logger.debug("Batch %s state: %s", job_name, state)
                if state in _TERMINAL_STATES:
                    break

            elapsed = time.monotonic() - start
            if elapsed >= max_time:
                raise GeminiTimeoutError(
                    f"Batch {job_name} still in state {state} after {elapsed:.0f}s"
                )

            await asyncio.sleep(poll_interval)

        if state in _FAILURE_STATES:
            raise GeminiBatchError(f"Batch {job_name} ended in state: {state}")

        logger.info("Batch %s finished in state %s", job_name, state)
        return job

    async def get_results(self, job: object) -> list[dict | None]:
        """Extract and parse results from a completed batch job.

        Args:
            job: A completed batch job object from poll_until_done.

        Returns:
            One entry per request, in request order: the parsed JSON object, or
            None where that request failed or its reply was unusable. Callers
            match results to requests by position, so failures keep their slot.
        """
        responses = getattr(getattr(job, "dest", None), "inlined_responses", None)

        if not responses:
            logger.warning("No inlined responses found in batch job")
            return []

        results: list[dict | None] = []
        for idx, item in enumerate(responses):
            try:
                results.append(parse_json_object(_response_text(item)))
            except ValueError as exc:
                logger.warning("No usable result for batch request %d: %s", idx, exc)
                results.append(None)

        logger.info(
            "Parsed %d/%d batch responses",
            sum(r is not None for r in results), len(responses),
        )
        return results
