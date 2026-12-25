"""Background worker: polls task queue and dispatches to handlers."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

from mnemosyne.config import (
    LLM_PAUSE_SECONDS,
    LLM_REFUSAL_STATUSES,
    LLM_REFUSED_EXTRA_SECONDS,
    TASK_DERIVE,
    WORKER_POLL_INTERVAL,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import TaskItem
from mnemosyne.pipeline.deriver import DeriverAPIError

logger = logging.getLogger(__name__)

HandlerFn = Callable[[TaskItem], Awaitable[None]]


@dataclass(frozen=True)
class Pause:
    """Why derive tasks wait: a provider refused one for a reason that hits all."""

    status: int
    provider: str | None
    until: float  # on the clock of time.monotonic()


class Worker:
    """Polls the task queue and dispatches tasks to registered handlers.

    Derive tasks spend their time waiting for an LLM, so several run at once.
    All other work is local and runs one task at a time beside them.
    """

    def __init__(
        self,
        db: SQLiteStore,
        handler_map: dict[str, HandlerFn],
        retry_delays: list[float] | None = None,
        llm_slots: int = 1,
    ) -> None:
        """Initialize with a SQLiteStore and a map of task_type -> async handler.

        `retry_delays` is the wait in seconds after the first, second, ... failed
        attempt, the last value repeating. Without it failed tasks are retried
        immediately. `llm_slots` is how many derive tasks run at once.
        """
        self.db = db
        self.handler_map = handler_map
        self._retry_delays = list(retry_delays or [])
        self._llm_slots = llm_slots
        self._running = False
        self._wake = asyncio.Event()

        # A refusal by the provider. Until a derive task gets through again, the
        # pause stays, and after its time only one task at a time is tried.
        self._pause: Pause | None = None
        self._version = 0  # of the handlers: counts calls to update()
        self._make_due = False
        self._refusals = 0
        self._passed = 0  # derive tasks that got through after the latest refusal
        self._refused: dict[str, int] = {}  # task ID -> _passed at its first refusal

    @property
    def pause(self) -> Pause | None:
        """Why derive tasks wait, or None if they do not."""
        return self._pause

    def update(self, handler_map: dict[str, HandlerFn], llm_slots: int) -> None:
        """Switch to other handlers, and try whatever waited for them at once."""
        self.handler_map = handler_map
        self._llm_slots = llm_slots
        self._version += 1
        self._pause = None
        self._refused.clear()
        self._make_due = True
        self._wake.set()

    async def run(self, poll_interval: float = WORKER_POLL_INTERVAL) -> None:
        """Run tasks until stopped, then finish those in hand."""
        self._running = True
        logger.info(
            "Worker started, polling every %.1fs, %d messages at once",
            poll_interval, self._llm_slots,
        )
        derive: set[asyncio.Task] = set()
        local: set[asyncio.Task] = set()
        try:
            while self._running:
                self._wake.clear()
                await self._start_due(derive, local)
                wake = asyncio.create_task(self._wake.wait())
                try:
                    done, _ = await asyncio.wait(
                        {wake, *derive, *local}, timeout=poll_interval,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    wake.cancel()
                derive -= done
                local -= done
                for finished in done - {wake}:
                    finished.result()  # raises what happened outside the handler
            if derive or local:
                await asyncio.gather(*derive, *local)
        finally:
            for task in (*derive, *local):
                task.cancel()
            with suppress(Exception):
                await asyncio.gather(*derive, *local, return_exceptions=True)

    def stop(self) -> None:
        """Signal the worker to take no more tasks."""
        self._running = False
        self._wake.set()

    async def run_once(self) -> bool:
        """Attempt to dequeue and process one task. Returns True if a task was processed."""
        await self._release()
        for task_type in list(self.handler_map):
            if task_type == TASK_DERIVE and not self._free_slots(0):
                continue
            task = await self.db.dequeue_task(task_type)
            if task is not None:
                await self._dispatch(task)
                return True
        return False

    async def _start_due(self, derive: set[asyncio.Task], local: set[asyncio.Task]) -> None:
        """Start as many tasks as there is room for."""
        await self._release()
        while TASK_DERIVE in self.handler_map and self._free_slots(len(derive)):
            task = await self.db.dequeue_task(TASK_DERIVE)
            if task is None:
                break
            derive.add(asyncio.create_task(self._dispatch(task)))
        for task_type in list(self.handler_map):
            if local:
                break
            if task_type != TASK_DERIVE and (task := await self.db.dequeue_task(task_type)):
                local.add(asyncio.create_task(self._dispatch(task)))

    async def _release(self) -> None:
        """After an update, let derive tasks run that wait out a delay."""
        if self._make_due:
            self._make_due = False
            await self.db.make_tasks_due(TASK_DERIVE)

    def _free_slots(self, busy: int) -> int:
        """Return how many more derive tasks may start."""
        if self._pause is None:
            return max(self._llm_slots - busy, 0)
        return int(busy == 0 and time.monotonic() >= self._pause.until)

    def _retry_delay(self, attempts: int) -> float:
        """Return the wait after the given number of attempts has been used."""
        if not self._retry_delays:
            return 0.0
        return self._retry_delays[min(max(attempts, 1), len(self._retry_delays)) - 1]

    async def _dispatch(self, task: TaskItem) -> None:
        """Look up handler for task type, call it, and complete or fail the task."""
        handler = self.handler_map.get(task.task_type)
        if handler is None:
            logger.error("No handler for task type %r, failing task %s", task.task_type, task.id)
            await self.db.fail_task(task.id, f"Unknown task type: {task.task_type}")
            return

        version, refusals = self._version, self._refusals
        try:
            await handler(task)
            await self.db.complete_task(task.id)
            logger.info("Task %s (%s) completed", task.id, task.task_type)
            if task.task_type == TASK_DERIVE:
                self._refused.pop(task.id, None)
                if refusals == self._refusals:
                    self._passed += 1
                    self._pause = None
        except Exception as exc:
            if self._is_refusal(task, exc):
                await self._put_off(task, exc, is_current=version == self._version)
                return
            logger.warning(
                "Task %s (%s) failed on attempt %d of %d: %s",
                task.id, task.task_type, task.attempts, task.max_attempts, exc,
            )
            failed = await self.db.fail_task(
                task.id,
                str(exc) or type(exc).__name__,
                retry_delay=self._retry_delay(task.attempts),
            )
            if failed is not None and failed.status == "dead_letter":
                logger.error(
                    "Task %s (%s) is out of attempts and parked as dead_letter; "
                    "requeue it once the cause is fixed",
                    task.id, task.task_type,
                )

    def _is_refusal(self, task: TaskItem, exc: Exception) -> bool:
        """Whether a failure is about the account and not about this message.

        A 403 can also mean that the provider will not read this very text. That
        is the case when it refuses it again although others got through since.
        """
        if (
            task.task_type != TASK_DERIVE or not isinstance(exc, DeriverAPIError)
            or exc.status not in LLM_REFUSAL_STATUSES
        ):
            return False
        return exc.status != 403 or self._refused.get(task.id, self._passed) == self._passed

    async def _put_off(self, task: TaskItem, exc: DeriverAPIError, is_current: bool) -> None:
        """Give a refused task its attempt back, and pause unless the key is new by now."""
        if not is_current:
            await self.db.postpone_task(task.id, str(exc), 0.0)
            return
        self._refusals += 1
        self._refused.setdefault(task.id, self._passed)
        self._pause = Pause(exc.status, exc.provider, time.monotonic() + LLM_PAUSE_SECONDS)
        logger.warning(
            "Extraction pauses for %.0f s, because the provider refused task %s: %s",
            LLM_PAUSE_SECONDS, task.id, exc,
        )
        # Others go first after the pause, in case it is this message alone.
        await self.db.postpone_task(
            task.id, str(exc), LLM_PAUSE_SECONDS + LLM_REFUSED_EXTRA_SECONDS
        )
