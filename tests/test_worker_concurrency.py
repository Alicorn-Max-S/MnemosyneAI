"""Several messages at once, a shared limit, and a pause when the provider refuses."""

import asyncio
import time

import pytest

from mnemosyne.llm.gate import RequestGate
from mnemosyne.pipeline import worker as worker_module
from mnemosyne.pipeline.deriver import DeriverAPIError
from mnemosyne.pipeline.worker import Worker


async def _until(condition, seconds: float = 5.0) -> None:
    """Wait until a condition holds."""
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it never happened"
        await asyncio.sleep(0.005)


async def _task(store, name: str) -> dict:
    cursor = await store._db.execute(
        "SELECT * FROM task_queue WHERE json_extract(payload, '$.name') = ?", (name,)
    )
    return dict(await cursor.fetchone())


class _Llm:
    """Stands in for a provider: some messages hang, some are refused."""

    def __init__(self) -> None:
        self.status: dict[str, int] = {}
        self.everyone: int | None = None
        self.hold = asyncio.Event()
        self.hold.set()
        self.calls: list[str] = []
        self.running = self.most = 0

    async def handle(self, task) -> None:
        name = task.payload["name"]
        self.calls.append(name)
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await self.hold.wait()
            await asyncio.sleep(0.01)
            status = self.everyone or self.status.get(name)
            if status:
                raise DeriverAPIError(f"API returned {status}", status, "inworld")
        finally:
            self.running -= 1


@pytest.fixture
async def llm() -> _Llm:
    return _Llm()


@pytest.fixture
async def start(store):
    """Run workers in the background, and stop them at the end."""
    running = []

    def _start(worker: Worker) -> Worker:
        running.append((worker, asyncio.create_task(worker.run(poll_interval=0.02))))
        return worker
    yield _start
    for worker, task in running:
        worker.stop()
        await asyncio.wait_for(task, 5)


async def _queue(store, *names: str, task_type: str = "derive") -> None:
    for name in names:
        await store.enqueue_task(task_type, {"name": name}, max_attempts=3)


# ── Several at once ─────────────────────────────────────────────────


async def test_messages_run_side_by_side_up_to_the_limit(store, start, llm):
    await _queue(store, *"abcdef")
    start(Worker(store, {"derive": llm.handle}, llm_slots=3))
    await _until(lambda: llm.calls == list("abcdef") and llm.running == 0)
    assert llm.most == 3


async def test_local_work_goes_on_beside_them_one_at_a_time(store, start, llm):
    local = _Llm()
    llm.hold.clear()
    await _queue(store, "a")
    await _queue(store, "x", "y", task_type="index_message")
    start(Worker(store, {"derive": llm.handle, "index_message": local.handle}, llm_slots=2))
    await _until(lambda: local.calls == ["x", "y"] and local.running == 0)
    assert llm.running == 1 and local.most == 1
    llm.hold.set()


async def test_stopping_finishes_what_is_in_hand(store, llm):
    llm.hold.clear()
    await _queue(store, "a", "b")
    worker = Worker(store, {"derive": llm.handle}, llm_slots=1)
    run = asyncio.create_task(worker.run(poll_interval=0.02))
    await _until(lambda: llm.running == 1)
    worker.stop()
    await asyncio.sleep(0.05)
    assert not run.done()
    llm.hold.set()
    await asyncio.wait_for(run, 5)
    assert (await _task(store, "a"))["status"] == "completed"
    assert (await _task(store, "b"))["status"] == "pending"


async def test_cancelling_leaves_no_task_running(store, llm):
    llm.hold.clear()
    await _queue(store, "a", "b")
    run = asyncio.create_task(Worker(store, {"derive": llm.handle}, llm_slots=2).run(0.02))
    await _until(lambda: llm.running == 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert llm.running == 0


# ── Refused by the provider ─────────────────────────────────────────


@pytest.mark.parametrize("status", [401, 402, 403, 429])
async def test_a_refusal_pauses_and_a_new_key_resumes(store, start, llm, status):
    llm.everyone = status
    await _queue(store, "a", "b")
    await _queue(store, "x", task_type="index_message")
    local = _Llm()
    worker = start(Worker(store, {"derive": llm.handle, "index_message": local.handle}))
    await _until(lambda: worker.pause is not None and local.calls == ["x"])
    await asyncio.sleep(0.1)
    assert llm.calls == ["a"]  # nothing else is tried
    assert (worker.pause.status, worker.pause.provider) == (status, "inworld")
    task = await _task(store, "a")
    assert (task["status"], task["attempts"]) == ("pending", 0) and str(status) in task["error"]

    llm.everyone = None
    worker.update(worker.handler_map, 1)
    assert worker.pause is None
    await _until(lambda: sorted(llm.calls) == ["a", "a", "b"] and llm.running == 0)


async def test_a_refusal_under_the_old_key_does_not_pause_the_new_one(store, start, llm):
    llm.hold.clear()
    llm.everyone = 401
    await _queue(store, "a")
    worker = start(Worker(store, {"derive": llm.handle}))
    await _until(lambda: llm.running == 1)
    new = _Llm()
    worker.update({"derive": new.handle}, 1)
    llm.hold.set()
    await _until(lambda: new.calls == ["a"])
    assert worker.pause is None


async def test_after_the_pause_one_message_goes_first(store, start, llm, monkeypatch):
    monkeypatch.setattr(worker_module, "LLM_PAUSE_SECONDS", 0.15)
    monkeypatch.setattr(worker_module, "LLM_REFUSED_EXTRA_SECONDS", 0.1)
    llm.everyone = 402
    await _queue(store, "a")
    worker = start(Worker(store, {"derive": llm.handle}, llm_slots=3))
    await _until(lambda: worker.pause is not None)
    await _queue(store, "b", "c", "d")
    await _until(lambda: len(llm.calls) == 2)
    assert llm.calls == ["a", "b"] and llm.most == 1
    llm.everyone = None
    await _until(lambda: worker.pause is None and len(set(llm.calls)) == 4 and not llm.running, 3)


async def _alone(store, start, llm, monkeypatch, status: int) -> tuple[Worker, dict]:
    """One message is refused again and again while the others get through."""
    monkeypatch.setattr(worker_module, "LLM_PAUSE_SECONDS", 0.05)
    monkeypatch.setattr(worker_module, "LLM_REFUSED_EXTRA_SECONDS", 0.05)
    llm.status["bad"] = status
    await _queue(store, "bad", "b", "c")
    worker = start(Worker(store, {"derive": llm.handle}))
    await _until(lambda: llm.calls.count("bad") >= 4 and not llm.running)
    await asyncio.sleep(0.03)
    assert {"b", "c"} <= set(llm.calls)
    return worker, await _task(store, "bad")


async def test_a_text_the_provider_will_not_read_blocks_no_other(store, start, llm, monkeypatch):
    worker, task = await _alone(store, start, llm, monkeypatch, 403)
    assert task["status"] == "dead_letter" and worker.pause is None


@pytest.mark.parametrize("status", [401, 402, 429])
async def test_other_refusals_never_use_up_attempts(store, start, llm, monkeypatch, status):
    _, task = await _alone(store, start, llm, monkeypatch, status)
    assert task["status"] in ("pending", "processing") and task["attempts"] <= 1


async def test_other_errors_do_not_pause(store, llm):
    llm.everyone = 500
    await _queue(store, "a")
    worker = Worker(store, {"derive": llm.handle})
    await worker.run_once()
    assert worker.pause is None and (await _task(store, "a"))["attempts"] == 1


# ── The shared limit ────────────────────────────────────────────────


class _Traffic:
    """Requests through a gate that finish when told to."""

    def __init__(self, gate: RequestGate) -> None:
        self.gate, self.running, self.done = gate, [], {}
        self.tasks: list[asyncio.Task] = []

    def send(self, name: str, background: bool = False) -> asyncio.Task:
        async def _request() -> None:
            async with (self.gate.background if background else self.gate.message)():
                self.running.append(name)
                await self.done.setdefault(name, asyncio.Event()).wait()
                self.running.remove(name)
        self.tasks.append(asyncio.create_task(_request()))
        return self.tasks[-1]

    async def finish(self, name: str) -> None:
        self.done.setdefault(name, asyncio.Event()).set()
        await asyncio.sleep(0.01)


async def test_the_dreamer_leaves_a_place_and_waits_behind_messages():
    traffic = _Traffic(RequestGate(2))
    for name in ("d1", "d2", "d3"):
        traffic.send(name, background=True)
    await asyncio.sleep(0.01)
    assert traffic.running == ["d1"]
    traffic.send("m1")
    traffic.send("m2")
    await asyncio.sleep(0.01)
    assert traffic.running == ["d1", "m1"]
    await traffic.finish("d1")
    assert traffic.running == ["m1", "m2"]  # before d2, which has waited longer
    await traffic.finish("m1")
    assert traffic.running == ["m2", "d2"]
    for name in ("m2", "d2", "d3"):
        await traffic.finish(name)
    assert traffic.running == [] and all(t.done() for t in traffic.tasks)


async def test_with_one_place_the_dreamer_still_gets_its_turn():
    traffic = _Traffic(RequestGate(1))
    traffic.send("d1", background=True)
    traffic.send("d2", background=True)
    traffic.send("m1")
    await asyncio.sleep(0.01)
    assert len(traffic.running) == 1
    for name in ("d1", "m1", "d2"):
        assert traffic.running == [name]
        await traffic.finish(name)


async def test_giving_up_frees_the_place():
    traffic = _Traffic(RequestGate(1))
    first, waiting = traffic.send("m1"), traffic.send("m2")
    traffic.send("m3")
    await asyncio.sleep(0.01)
    waiting.cancel()
    first.cancel()
    await asyncio.sleep(0.01)
    assert traffic.running == ["m1", "m3"] or traffic.running[-1] == "m3"
    await traffic.finish("m3")
    traffic.send("m4")
    await asyncio.sleep(0.01)
    assert traffic.running[-1] == "m4"
    await traffic.finish("m4")
