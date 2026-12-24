"""Runs the Dreamer once a day, or when asked, and remembers how the last run went."""

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import WEB_DREAM_CHECK_SECONDS, WEB_DREAM_INTERVAL_HOURS

logger = logging.getLogger(__name__)


class DreamRunner:
    """At most one Dreamer cycle at a time, for one peer."""

    def __init__(self, api: MemoryAPI, peer_id: str, state_file: Path) -> None:
        """Initialize, reading the outcome of the last run from `state_file`."""
        self._api = api
        self._peer_id = peer_id
        self._state_file = state_file
        self._task: asyncio.Task | None = None
        self.last: dict | None = (
            json.loads(state_file.read_text()) if state_file.exists() else None
        )

    @property
    def running(self) -> bool:
        """Whether a cycle is under way."""
        return self._task is not None and not self._task.done()

    def start(self) -> bool:
        """Start a cycle in the background. Returns False if one is already running."""
        if self.running:
            return False
        self._task = asyncio.create_task(self._run())
        return True

    def is_due(self) -> bool:
        """Whether a day has passed since the last run, or there was none."""
        if self.last is None:
            return True
        age = datetime.now(UTC) - datetime.fromisoformat(self.last["finished_at"])
        return age >= timedelta(hours=WEB_DREAM_INTERVAL_HOURS)

    async def run_daily(self, enabled: Callable[[], bool]) -> None:
        """Start a cycle whenever one is due, until cancelled."""
        while True:
            if enabled() and self._api.can_dream and self.is_due():
                self.start()
            await asyncio.sleep(WEB_DREAM_CHECK_SECONDS)

    async def stop(self) -> None:
        """Cancel a running cycle. The next one takes up its notes again."""
        if self.running:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        """Run one cycle and store its outcome."""
        try:
            result = await self._api.run_dreamer_cycle(self._peer_id)
            outcome = asdict(result)
        except Exception as exc:
            logger.exception("Dreamer cycle failed")
            outcome = {"error": str(exc) or type(exc).__name__}
        self.last = {"finished_at": datetime.now(UTC).isoformat(), **outcome}
        self._state_file.write_text(json.dumps(self.last))
