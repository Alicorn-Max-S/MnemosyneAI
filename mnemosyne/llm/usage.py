"""Counts the tokens that model calls use, for one line in the log. Nothing is stored.

What a run costs can then be added up from the logs, at the prices of the models.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class TokenCount:
    """The tokens used by each job: calls, tokens sent, tokens received."""

    def __init__(self) -> None:
        """Start with nothing used."""
        self.jobs: dict[str, list[int]] = {}

    def add(self, job: str, usage: object) -> None:
        """Count one reply, by the "usage" the provider sent with it, if it did."""
        usage = usage if isinstance(usage, dict) else {}
        used = self.jobs.setdefault(job, [0, 0, 0])
        for i, tokens in enumerate((1, usage.get("prompt_tokens"), usage.get("completion_tokens"))):
            used[i] += tokens if isinstance(tokens, int) else 0

    def __str__(self) -> str:
        """Return the counts, as in "extract 1 call 3400 in 120 out, score 1 call 900 in 80 out"."""
        return ", ".join(
            f"{job} {calls} {'call' if calls == 1 else 'calls'} {sent} in {received} out"
            for job, (calls, sent, received) in self.jobs.items()
        ) or "none"


_current: ContextVar[TokenCount | None] = ContextVar("token_count", default=None)


@contextmanager
def count_tokens() -> Iterator[TokenCount]:
    """Count what is used until the block ends, also by the tasks started in it."""
    count = TokenCount()
    before = _current.set(count)
    try:
        yield count
    finally:
        _current.reset(before)


def add_usage(job: str, reply: object) -> None:
    """Count a chat completion where somebody counts."""
    count = _current.get()
    if count is not None:
        count.add(job, reply.get("usage") if isinstance(reply, dict) else None)
