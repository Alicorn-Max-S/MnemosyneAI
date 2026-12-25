"""Shares a provider's limit on simultaneous requests between messages and the Dreamer."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class RequestGate:
    """Lets at most `limit` requests run at once, messages before the Dreamer.

    A Dreamer request can take minutes and comes with dozens more. So it leaves
    one place free, if there is more than one, and waits behind every message.
    """

    def __init__(self, limit: int) -> None:
        """Initialize with the provider's limit."""
        self._limit = max(limit, 1)
        self._background_limit = max(self._limit - 1, 1)
        self._running = 0
        self._background = 0
        self._waiting: deque[asyncio.Future[None]] = deque()
        self._background_waiting: deque[asyncio.Future[None]] = deque()

    @asynccontextmanager
    async def message(self) -> AsyncIterator[None]:
        """Hold a place for one request about a message."""
        async with self._place(self._waiting, 0):
            yield

    @asynccontextmanager
    async def background(self) -> AsyncIterator[None]:
        """Hold a place for one request that nobody waits for."""
        async with self._place(self._background_waiting, 1):
            yield

    @asynccontextmanager
    async def _place(
        self, queue: deque[asyncio.Future[None]], background: int
    ) -> AsyncIterator[None]:
        """Wait in a queue for a place, and give it back at the end."""
        turn = asyncio.get_running_loop().create_future()
        queue.append(turn)
        self._admit()
        try:
            await turn
            yield
        finally:
            if turn.done() and not turn.cancelled():
                self._running -= 1
                self._background -= background
            elif turn in queue:
                queue.remove(turn)
            self._admit()

    def _admit(self) -> None:
        """Give free places to those waiting, messages first."""
        while self._running < self._limit and (turn := self._next(self._waiting)):
            self._running += 1
            turn.set_result(None)
        while (
            self._running < self._limit and self._background < self._background_limit
            and (turn := self._next(self._background_waiting))
        ):
            self._running += 1
            self._background += 1
            turn.set_result(None)

    @staticmethod
    def _next(queue: deque[asyncio.Future[None]]) -> asyncio.Future[None] | None:
        """Take the first in a queue that has not given up."""
        while queue:
            turn = queue.popleft()
            if not turn.cancelled():
                return turn
        return None
