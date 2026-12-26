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
from mnemosyne.config import (
    WEB_DREAM_AFTER_CORRECTION_SECONDS,
    WEB_DREAM_CHECK_SECONDS,
    WEB_DREAM_INTERVAL_HOURS,
)

logger = logging.getLogger(__name__)

# What a run reports as the last cycle left it. Everything else is added up.
_AS_IT_IS_NOW = (
    "notes_waiting", "sessions_waiting", "behaviors_waiting", "guidelines", "stopped", "stopped_status", "stopped_provider",
)


class DreamRunner:
    """At most one Dreamer run at a time, for one peer. A run is as many cycles as it takes."""

    def __init__(self, api: MemoryAPI, peer_id: str, state_file: Path) -> None:
        """Initialize, reading the outcome of the last run from `state_file`."""
        self._api = api
        self._peer_id = peer_id
        self._state_file = state_file
        self._task: asyncio.Task | None = None
        self._soon: asyncio.Task | None = None  # waits to start a run
        self.last: dict | None = None
        self.reload()

    def reload(self) -> None:
        """Read the outcome of the last run again. Forgetting takes words out of the file."""
        self.last = json.loads(self._state_file.read_text()) if self._state_file.exists() else None

    @property
    def running(self) -> bool:
        """Whether a run is under way."""
        return self._task is not None and not self._task.done()

    def start(self) -> bool:
        """Start a run in the background. Returns False if one is already under way."""
        if self.running:
            return False
        self._task = asyncio.create_task(self._run())
        return True

    def start_soon(self, enabled: Callable[[], bool]) -> None:
        """Start a run a few minutes after the last call, if it is still wanted then.

        A correction can take a limit off the Peer Card that part of its evidence still
        shows. The next daily run could be a day away.
        """
        async def _wait() -> None:
            """Let a burst of corrections and a run under way end first."""
            await asyncio.sleep(WEB_DREAM_AFTER_CORRECTION_SECONDS)
            if self.running:
                await asyncio.wait([self._task])
            if enabled() and self._api.can_dream:
                self.start()

        if self._soon is not None:
            self._soon.cancel()
        self._soon = asyncio.create_task(_wait())

    def is_due(self) -> bool:
        """Whether a day has passed since the last run, or there was none."""
        if self.last is None:
            return True
        age = datetime.now(UTC) - datetime.fromisoformat(self.last["finished_at"])
        return age >= timedelta(hours=WEB_DREAM_INTERVAL_HOURS)

    async def run_daily(self, enabled: Callable[[], bool]) -> None:
        """Start a run whenever one is due, until cancelled."""
        while True:
            if enabled() and self._api.can_dream and self.is_due():
                self.start()
            await asyncio.sleep(WEB_DREAM_CHECK_SECONDS)

    async def stop(self) -> None:
        """Cancel a run. The next one takes up its notes again."""
        if self._soon is not None:
            self._soon.cancel()
        if self.running:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        """Run cycles until nothing is left to do, and store the outcome."""
        try:
            outcome = await self._run_cycles()
        except Exception as exc:
            logger.exception("Dreamer cycle failed")
            outcome = {"error": str(exc) or type(exc).__name__}
        self.last = {"finished_at": datetime.now(UTC).isoformat(), **outcome}
        self._state_file.write_text(json.dumps(self.last))

    async def _run_cycles(self) -> dict:
        """Repeat cycles while each gets something done. Returns the totals.

        A note, conversation or reaction is tried once per run. One whose request failed is left out
        of the cycles that follow: it would be paid for again and again, and as the first
        in line it would stand in the way of the rest. A run ends at once when the provider
        refuses the account or a whole batch about notes fails.
        """
        total: dict = {}
        failed_notes: set[str] = set()
        failed_sessions: set[str] = set()
        failed_behaviors: set[str] = set()
        while True:
            result = await self._api.run_dreamer_cycle(
                self._peer_id, skip=failed_notes | failed_sessions | failed_behaviors
            )
            for name, value in asdict(result).items():
                if name in ("failed_note_ids", "failed_session_ids", "failed_behavior_ids"):
                    continue
                if name in _AS_IT_IS_NOW:
                    total[name] = value
                elif isinstance(value, bool):
                    total[name] = total.get(name, False) or value
                else:
                    total[name] = total.get(name, 0) + value
            newly_failed = (
                {*result.failed_note_ids, *result.failed_session_ids, *result.failed_behavior_ids}
                - failed_notes - failed_sessions - failed_behaviors
            )
            failed_notes |= set(result.failed_note_ids)
            failed_sessions |= set(result.failed_session_ids)
            failed_behaviors |= set(result.failed_behavior_ids)
            is_done = (
                result.notes_waiting <= len(failed_notes)
                and result.sessions_waiting <= len(failed_sessions)
                and result.behaviors_waiting <= len(failed_behaviors)
            )
            has_moved = (
                result.notes_dreamed or result.sessions_reviewed or result.behaviors_distilled
                or newly_failed
            )
            if result.stopped or is_done or not has_moved:
                return total
            logger.info(
                "Dreamer goes on: %d notes, %d conversations and %d reactions wait",
                result.notes_waiting, result.sessions_waiting, result.behaviors_waiting,
            )
