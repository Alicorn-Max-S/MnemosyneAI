"""Deriver: LLM-powered atomic fact extraction and scoring.

Works against any provider in ``mnemosyne.llm.providers``.
"""

import asyncio
import json
import logging
import random

import httpx

from mnemosyne.config import (
    DERIVER_EXTRACT_TEMPERATURE,
    DERIVER_MAX_RETRIES,
    DERIVER_RETRY_DELAYS,
    DERIVER_SCORE_TEMPERATURE,
    LLM_ERROR_DETAIL_CHARS,
    LLM_REQUEST_TIMEOUT,
    LLM_RETRY_AFTER_MAX,
    LLM_RETRY_JITTER,
    NOUSRESEARCH_BASE_URL,
    NOUSRESEARCH_MODEL,
)
from mnemosyne.llm.providers import LLMProvider, provider_from_env
from mnemosyne.utils.jsonparse import parse_json_object

logger = logging.getLogger(__name__)


class DeriverError(Exception):
    """Base exception for Deriver failures."""


class DeriverAPIError(DeriverError):
    """Raised on unrecoverable API errors (non-retryable status codes, exhausted retries).

    `status` is the HTTP status of the last reply, or None if there was none.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        """Keep the HTTP status next to the message."""
        super().__init__(message)
        self.status = status


class DeriverParseError(DeriverError):
    """Raised when the API returns unparseable JSON too many times."""


EXTRACT_SYSTEM_PROMPT = """\
You extract atomic facts from a user message in a conversation.

Rules:
- Extract facts ONLY from the <user_message> block. Never extract from assistant messages.
- Each fact must be a single, self-contained statement.
- If the user message confirms or agrees with something the assistant said, mark that \
note with "is_confirmation": true and state the confirmed fact explicitly.
- If the user message contains no extractable facts, return an empty list.

Return JSON: {"notes": [{"text": "...", "is_confirmation": false}, ...]}
"""

SCORE_SYSTEM_PROMPT = """\
You score and tag a list of atomic fact notes extracted from a conversation.

For each note, add these fields:
- emotional_weight: float 0.0-1.0, how emotionally significant this fact is
- provenance: one of "organic", "agent_prompted", "user_confirmed", "inferred". \
If the input note has "is_confirmation": true, set provenance to "user_confirmed".
- durability: one of "permanent", "contextual", "ephemeral"
- keywords: list of 1-5 keyword strings
- tags: list of 0-3 category tags
- context_description: one sentence describing when/why this fact is relevant

Preserve the original "text" field. Drop "is_confirmation" from output.

Return JSON: {"scored_notes": [{"text": "...", "emotional_weight": 0.5, \
"provenance": "organic", "durability": "permanent", "keywords": ["..."], \
"tags": ["..."], "context_description": "..."}, ...]}
"""


def _retry_after(response: httpx.Response) -> float:
    """Return the server's Retry-After in seconds, or 0.0 when absent or a date."""
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return 0.0
    return min(max(seconds, 0.0), LLM_RETRY_AFTER_MAX)


def _parse_reply(response: httpx.Response) -> dict:
    """Return the JSON object in a chat completion, raising ValueError if there is none."""
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"malformed chat completion: {exc!r}") from exc
    if choice.get("finish_reason") == "length":
        raise ValueError("reply was cut off at the output token limit")
    return parse_json_object(content)


def _error_detail(response: httpx.Response, api_key: str) -> str:
    """Return the provider's own explanation of an error as ": text", or ""."""
    try:
        error = response.json()
        error = error.get("error", error)
        text = error.get("message") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        return ""
    if not isinstance(text, str) or not text.strip():
        return ""
    return ": " + text.strip().replace(api_key, "[key]")[:LLM_ERROR_DETAIL_CHARS]


def _note_list(result: dict, key: str) -> list[dict]:
    """Return the notes under `key`, raising DeriverParseError if the shape is wrong.

    A missing key or malformed entries mean the model did not answer the
    question, which must not be mistaken for "this message holds no facts".
    """
    notes = result.get(key)
    if not isinstance(notes, list):
        raise DeriverParseError(f"API response has no {key!r} list")
    valid = [
        n for n in notes
        if isinstance(n, dict) and isinstance(n.get("text"), str) and n["text"].strip()
    ]
    if notes and not valid:
        raise DeriverParseError(f"API response has no usable entries in {key!r}")
    if len(valid) < len(notes):
        logger.warning("Dropped %d malformed entries from %r", len(notes) - len(valid), key)
    return valid


class Deriver:
    """Extracts and scores atomic facts through a chat completions API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = NOUSRESEARCH_BASE_URL,
        model: str = NOUSRESEARCH_MODEL,
        auth_scheme: str = "Bearer",
        json_mode: bool = True,
        extra_body: dict[str, object] | None = None,
        timeout: float = LLM_REQUEST_TIMEOUT,
    ) -> None:
        """Initialize with API credentials and optional endpoint/model overrides.

        `auth_scheme` precedes the key in the Authorization header. `json_mode`
        requests JSON output via response_format; turn it off for providers that
        do not support it. `extra_body` adds top-level fields to every request.
        """
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._json_mode = json_mode
        self._extra_body = dict(extra_body or {})
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout))
        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"{auth_scheme} {api_key}",
        }

    @classmethod
    def from_provider(
        cls,
        provider: LLMProvider | None = None,
        api_key: str | None = None,
        timeout: float = LLM_REQUEST_TIMEOUT,
    ) -> "Deriver":
        """Create a Deriver for a provider, by default the one chosen in the environment.

        Raises:
            LLMConfigError: If the provider is unknown or its API key is not set.
        """
        if provider is None:
            provider = provider_from_env()
        return cls(
            api_key=api_key or provider.require_api_key(),
            base_url=provider.base_url,
            model=provider.model,
            auth_scheme=provider.auth_scheme,
            json_mode=provider.supports_json_mode,
            extra_body=provider.extra_body,
            timeout=timeout,
        )

    async def _call_api(
        self,
        messages: list[dict],
        temperature: float,
        max_retries: int = DERIVER_MAX_RETRIES,
        retry_delays: list[float] = DERIVER_RETRY_DELAYS,
    ) -> dict:
        """Send a chat completion request with retry logic. Returns parsed JSON content."""
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            **self._extra_body,
        }
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        parse_failures = 0

        def _delay(attempt: int, minimum: float = 0.0) -> float:
            """Jittered backoff for a 0-indexed attempt, clamped to the configured tail."""
            base = max(retry_delays[min(attempt, len(retry_delays) - 1)], minimum)
            return base * random.uniform(1.0, 1.0 + LLM_RETRY_JITTER)

        for attempt in range(max_retries):
            try:
                response = await self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers=self._headers,
                    json=body,
                )
            except httpx.HTTPError as exc:
                logger.warning("HTTP error on attempt %d: %s", attempt + 1, exc)
                if attempt < max_retries - 1:
                    await asyncio.sleep(_delay(attempt))
                    continue
                raise DeriverAPIError(f"All {max_retries} attempts failed") from exc

            status = response.status_code
            if status in (408, 429) or status >= 500:
                logger.warning("Retryable status %d on attempt %d", status, attempt + 1)
                if attempt < max_retries - 1:
                    await asyncio.sleep(_delay(attempt, _retry_after(response)))
                    continue
                raise DeriverAPIError(
                    f"API returned {status} after {max_retries} attempts"
                    + _error_detail(response, self._api_key),
                    status,
                )

            if 400 <= status < 500:
                raise DeriverAPIError(
                    f"API returned non-retryable status {status}"
                    + _error_detail(response, self._api_key),
                    status,
                )

            # 2xx — parse the response
            try:
                return _parse_reply(response)
            except ValueError as exc:
                parse_failures += 1
                logger.warning("Parse failure %d on attempt %d: %s", parse_failures, attempt + 1, exc)
                if parse_failures >= 2:
                    raise DeriverParseError(
                        f"Failed to parse API response {parse_failures} times"
                    ) from exc
                if attempt < max_retries - 1:
                    await asyncio.sleep(_delay(attempt))
                    continue
                raise DeriverParseError("Parse failed on final attempt") from exc

        raise DeriverAPIError(f"All {max_retries} attempts failed")

    async def call_json(
        self,
        messages: list[dict],
        temperature: float,
        max_retries: int = DERIVER_MAX_RETRIES,
        retry_delays: list[float] = DERIVER_RETRY_DELAYS,
    ) -> dict:
        """Run a JSON-mode chat completion against the configured endpoint.

        The public entry point for callers outside the write pipeline (the MemR3
        reflect step) that need this client's request shape and retry behaviour
        without standing up a second HTTP client. `max_retries` and
        `retry_delays` let a caller impose its own retry budget.

        Raises:
            DeriverAPIError: On unrecoverable API errors or exhausted retries.
            DeriverParseError: If the response content is not valid JSON.
        """
        return await self._call_api(
            messages, temperature, max_retries=max_retries, retry_delays=retry_delays
        )

    async def extract(self, user_message: str, preceding_turns: list[dict]) -> list[dict]:
        """Extract atomic fact notes from a user message.

        Args:
            user_message: The user message to extract facts from.
            preceding_turns: Recent conversation turns as [{"role": ..., "content": ...}].

        Returns:
            List of note dicts with 'text' and 'is_confirmation' fields. Empty
            only when the model reports that the message holds no facts.

        Raises:
            DeriverError: If the API call fails or its reply is unusable, so the
                caller can retry instead of losing the message.
        """
        parts: list[str] = []
        if preceding_turns:
            conversation_lines = "\n".join(
                f"{t['role']}: {t['content']}" for t in preceding_turns
            )
            parts.append(f"<preceding_conversation>\n{conversation_lines}\n</preceding_conversation>")
        parts.append(f"<user_message>\n{user_message}\n</user_message>")
        user_content = "\n\n".join(parts)

        messages = [
            {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        result = await self._call_api(messages, DERIVER_EXTRACT_TEMPERATURE)
        return _note_list(result, "notes")

    async def score(self, notes: list[dict]) -> list[dict]:
        """Score and tag a list of atomic fact notes.

        Args:
            notes: List of note dicts from extract().

        Returns:
            List of scored note dicts with metadata fields; empty only for empty input.

        Raises:
            DeriverError: If the API call fails or its reply is unusable,
                including a reply that scores none of the given notes.
        """
        if not notes:
            return []

        messages = [
            {"role": "system", "content": SCORE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(notes)},
        ]
        result = await self._call_api(messages, DERIVER_SCORE_TEMPERATURE)
        scored = _note_list(result, "scored_notes")
        if not scored:
            raise DeriverParseError(f"API scored none of the {len(notes)} extracted notes")
        if len(scored) < len(notes):
            logger.warning("Scoring returned %d of %d notes", len(scored), len(notes))
        return scored

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()


class SplitDeriver:
    """Drop-in for Deriver that extracts with one model and scores with another."""

    def __init__(self, extractor: Deriver, scorer: Deriver) -> None:
        """Initialize with the two clients. The caller keeps ownership of both."""
        self._extractor = extractor
        self._scorer = scorer

    async def extract(self, user_message: str, preceding_turns: list[dict]) -> list[dict]:
        """Extract atomic facts; see Deriver.extract."""
        return await self._extractor.extract(user_message, preceding_turns)

    async def score(self, notes: list[dict]) -> list[dict]:
        """Score and tag facts; see Deriver.score."""
        return await self._scorer.score(notes)


class VerbatimDeriver:
    """Drop-in for Deriver that keeps a message as one note, without any LLM call."""

    async def extract(self, user_message: str, preceding_turns: list[dict]) -> list[dict]:
        """Return the whole message as a single note."""
        return [{"text": user_message, "is_confirmation": False}]

    async def score(self, notes: list[dict]) -> list[dict]:
        """Pass notes through; the handler fills in default metadata."""
        return [{"text": note["text"]} for note in notes]
