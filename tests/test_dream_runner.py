"""A Dreamer run goes on until nothing is left to do, and never pays twice for a failure."""

import asyncio
import json

import httpx
import pytest

from mnemosyne.dreamer.chat_client import ChatBatchClient
from mnemosyne.dreamer.orchestrator import CycleResult
from mnemosyne.pipeline.deriver import Deriver
from mnemosyne.web.dreams import DreamRunner


class _API:
    """Works through notes two at a time. Some always fail."""

    can_dream = True

    def __init__(self, waiting: int, bad: set[str] = frozenset(), stop_at: int = 0) -> None:
        self.waiting = [f"n{i}" for i in range(waiting)]
        self.bad, self.stop_at, self.cycles = bad, stop_at, 0

    async def run_dreamer_cycle(self, peer_id: str, skip=()) -> CycleResult:
        self.cycles += 1
        taken = [n for n in self.waiting if n not in skip][:2]
        if self.cycles == self.stop_at:
            return CycleResult(notes_waiting=len(self.waiting), requests_sent=1, requests_failed=1,
                               stopped="no credits", stopped_status=402, stopped_provider="inworld")
        done = [n for n in taken if n not in self.bad]
        self.waiting = [n for n in self.waiting if n not in done]
        return CycleResult(
            notes_dreamed=len(done), notes_waiting=len(self.waiting), links_created=1,
            requests_sent=1, failed_note_ids=[n for n in taken if n in self.bad],
        )


async def _run(tmp_path, api: _API) -> dict:
    runner = DreamRunner(api, "p", tmp_path / "last.json")
    runner.start()
    await runner._task
    assert json.loads((tmp_path / "last.json").read_text()) == runner.last
    return runner.last


@pytest.mark.parametrize(("api", "cycles", "waiting", "dreamed"), [
    (_API(0), 1, 0, 0),
    (_API(5), 3, 0, 5),
    (_API(6, bad={"n0", "n1"}), 3, 2, 4),    # the oldest fail and block nobody
    (_API(3, bad={"n0", "n1", "n2"}), 2, 3, 0),
    (_API(9, stop_at=2), 2, 7, 2),
])
async def test_repeats_until_nothing_is_left_to_try(tmp_path, api, cycles, waiting, dreamed):
    last = await _run(tmp_path, api)
    assert (api.cycles, last["notes_waiting"], last["notes_dreamed"]) == (cycles, waiting, dreamed)
    assert last["requests_sent"] == cycles and "failed_note_ids" not in last


async def test_goes_on_while_conversations_wait(tmp_path):
    class _Sessions(_API):
        sessions = ["s1", "s2", "bad", "s3"]

        async def run_dreamer_cycle(self, peer_id: str, skip=()) -> CycleResult:
            self.cycles += 1
            taken = [s for s in self.sessions if s not in skip][:1]
            done = [s for s in taken if s != "bad"]
            self.sessions = [s for s in self.sessions if s not in done]
            return CycleResult(
                sessions_reviewed=len(done), sessions_waiting=len(self.sessions),
                failed_session_ids=[s for s in taken if s == "bad"],
            )

    api = _Sessions(0)
    last = await _run(tmp_path, api)
    assert (api.cycles, last["sessions_reviewed"], last["sessions_waiting"]) == (4, 3, 1)
    assert "failed_session_ids" not in last


class _Reactions(_API):
    """Nothing but reactions, a hundred at a time. Some always fail."""

    def __init__(self, count: int, bad: int = 0) -> None:
        super().__init__(0)
        self.unseen = [f"b{i}" for i in range(count)]
        self.never = set(self.unseen[:bad])

    async def run_dreamer_cycle(self, peer_id: str, skip=()) -> CycleResult:
        self.cycles += 1
        taken = [b for b in self.unseen if b not in skip][:100]
        self.unseen = [b for b in self.unseen if b not in taken or b in self.never]
        failed = [b for b in taken if b in self.never]
        return CycleResult(
            behaviors_distilled=len(taken) - len(failed), behaviors_waiting=len(self.unseen),
            failed_behavior_ids=failed, guidelines=2,
        )


@pytest.mark.parametrize(("api", "cycles", "waiting"), [
    (_Reactions(250), 3, 0), (_Reactions(250, bad=30), 3, 30), (_Reactions(5, bad=5), 1, 5),
])
async def test_goes_on_while_reactions_wait(tmp_path, api, cycles, waiting):
    last = await _run(tmp_path, api)
    assert (api.cycles, last["behaviors_waiting"], last["guidelines"]) == (cycles, waiting, 2)
    assert "failed_behavior_ids" not in last


async def test_says_why_it_stopped(tmp_path):
    last = await _run(tmp_path, _API(9, stop_at=2))
    assert (last["stopped_status"], last["stopped_provider"]) == (402, "inworld")


async def test_no_progress_ends_the_run(tmp_path):
    class _Stuck(_API):
        async def run_dreamer_cycle(self, peer_id: str, skip=()) -> CycleResult:
            self.cycles += 1
            return CycleResult(notes_waiting=5)

    api = _Stuck(5)
    await _run(tmp_path, api)
    assert api.cycles == 1


# ── The chat backend stops when the account is refused ──────────────


@pytest.mark.parametrize(("statuses", "sent", "refused"), [
    ([402, 200, 200, 200], 1, 402),
    ([200, 401, 200, 200], 2, 401),
    ([429, 429, 200, 200], 2, 429),        # two tries of the first request
    ([403, 200, 403, 403], 4, None),       # about those texts, as others get through
    ([403, 403, 200, 200], 2, 403),
    ([500, 500, 200, 200, 200], 5, None),  # a passing fault, tried twice
])
async def test_stops_sending(monkeypatch, statuses, sent, refused):
    monkeypatch.setattr("mnemosyne.pipeline.deriver.DERIVER_RETRY_DELAYS", [0.0])
    monkeypatch.setattr("mnemosyne.pipeline.deriver.asyncio.sleep", _no_wait)
    seen: list[dict] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(statuses[len(seen) - 1], json={
            "choices": [{"message": {"content": '{"ok": 1}'}}], "error": {"message": "no"},
        })

    deriver = Deriver("k", name="inworld")
    deriver._client = httpx.AsyncClient(transport=httpx.MockTransport(_answer))
    call = deriver.call_json
    monkeypatch.setattr(deriver, "call_json",
                        lambda *a, **k: call(*a, **{**k, "max_retries": 2}))
    client = ChatBatchClient(deriver, max_concurrency=1)
    request = {"contents": [{"role": "user", "parts": [{"text": "x"}]}], "config": {
        "system_instruction": {"parts": [{"text": "s"}]}, "temperature": 0,
        "thinking_config": {"thinking_level": "minimal"},
    }}
    job = await client.poll_until_done(await client.submit_batch([request] * 4, "t"))
    assert len(seen) == sent and len(job.results) == 4
    assert (job.refusal and job.refusal.status) == refused
    assert {body["reasoning_effort"] for body in seen} == {"none"}
    if refused:
        assert job.refusal.provider == "inworld"
        assert job.refusal.unsent == job.results.count(None) - (2 if refused == 403 else 1)
    await client.close()


async def _no_wait(_: float) -> None:
    """Stand in for asyncio.sleep()."""


def test_little_reasoning_is_a_level_the_model_has():
    model = "zai-org/GLM-5.3-Flash:peft:262144:serving"
    assert Deriver("k", name="tinker", model=model)._least_effort == "low"
    assert Deriver("k", name="nousresearch")._least_effort is None


@pytest.mark.parametrize(("enabled", "runs"), [(True, 1), (False, 0)])
async def test_a_burst_of_corrections_starts_one_run(tmp_path, monkeypatch, enabled, runs):
    monkeypatch.setattr("mnemosyne.web.dreams.WEB_DREAM_AFTER_CORRECTION_SECONDS", 0.05)
    api = _API(0)
    runner = DreamRunner(api, "p", tmp_path / "last.json")
    for _ in range(3):
        runner.start_soon(lambda: enabled)
        await asyncio.sleep(0.02)
    assert api.cycles == 0
    await asyncio.sleep(0.2)
    assert api.cycles == runs
    runner.start_soon(lambda: enabled)
    await runner.stop()
    await asyncio.sleep(0.1)
    assert api.cycles == runs
