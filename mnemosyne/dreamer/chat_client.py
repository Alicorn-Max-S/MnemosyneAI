"""Dreamer backend for providers that have no batch API."""

import asyncio
import logging
from dataclasses import dataclass, field

from mnemosyne.pipeline.deriver import Deriver, DeriverError
from mnemosyne.utils.ids import generate_id

logger = logging.getLogger(__name__)


@dataclass
class ChatBatchJob:
    """A set of Dreamer requests and, once they have run, their results."""

    name: str
    requests: list[dict]
    results: list[dict | None] = field(default_factory=list)


def _to_messages(request: dict) -> list[dict]:
    """Convert a Dreamer request to chat completion messages."""
    def _text(content: dict) -> str:
        """Join the text parts of a content dict."""
        return "".join(part["text"] for part in content["parts"])

    return [
        {"role": "system", "content": _text(request["config"]["system_instruction"])},
        *({"role": c["role"], "content": _text(c)} for c in request["contents"]),
    ]


class ChatBatchClient:
    """Runs Dreamer requests as ordinary chat completions, a few at a time.

    Drop-in replacement for GeminiClient. Neither Inworld nor Tinker offers a
    batch API for LLM calls, so these requests are billed at the normal rate
    and finish in minutes rather than hours.
    """

    def __init__(self, client: Deriver, max_concurrency: int) -> None:
        """Initialize with a chat client and the most requests to run at once.

        The ChatBatchClient takes ownership of `client` and closes it in close().
        """
        self._client = client
        self._max_concurrency = max_concurrency
        self._jobs: dict[str, ChatBatchJob] = {}

    async def submit_batch(self, requests: list[dict], display_name: str) -> str:
        """Register a set of requests and return the job name.

        The requests are sent by poll_until_done().
        """
        job = ChatBatchJob(name=f"{display_name}-{generate_id()}", requests=requests)
        self._jobs[job.name] = job
        return job.name

    async def poll_until_done(self, job_name: str) -> ChatBatchJob:
        """Send the job's requests and return the job once all have finished.

        A request that fails after its retries leaves None in its slot.

        Raises:
            KeyError: If the job name is unknown or the job already ran.
        """
        job = self._jobs.pop(job_name)
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _run(idx: int, request: dict) -> dict | None:
            """Send one request, turning a failure into None."""
            async with semaphore:
                try:
                    return await self._client.call_json(
                        _to_messages(request), request["config"]["temperature"]
                    )
                except DeriverError as exc:
                    logger.warning("Dreamer request %d failed: %s", idx, exc)
                    return None

        job.results = list(await asyncio.gather(
            *(_run(i, request) for i, request in enumerate(job.requests))
        ))
        logger.info(
            "Dreamer job %s: %d/%d requests succeeded",
            job.name, sum(r is not None for r in job.results), len(job.requests),
        )
        return job

    async def get_results(self, job: ChatBatchJob) -> list[dict | None]:
        """Return the job's results in request order, None where a request failed."""
        return job.results

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()
