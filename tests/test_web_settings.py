"""Tests for the Settings tab: keys, model per job, and the daily Dreamer run."""

import json
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from mnemosyne.config import LLM_JOB_MODELS
from mnemosyne.llm import LLMConfigError, LLMSettings
from mnemosyne.llm.settings import provider_for_job
from tests.fake_provider import FakeProvider, fake_provider
from tests.test_web import _remember, _stand_ins, _wait_for, make_client  # noqa: F401

DEEPSEEK = LLM_JOB_MODELS["extract"]["inworld"]
QWEN = LLM_JOB_MODELS["score"]["inworld"]


@pytest.fixture
def fake(monkeypatch) -> Iterator[FakeProvider]:
    with fake_provider(monkeypatch) as provider:
        yield provider


def _set_key(client: TestClient, provider: str, key: str | None):
    return client.post("/api/settings/key", json={"provider": provider, "key": key})


def _wait_for_dream(client: TestClient) -> dict:
    """Wait until the Dreamer has finished a run and return its outcome."""
    for _ in range(100):
        dream = client.get("/api/settings").json()["dream"]
        if dream["last"] and not dream["running"]:
            return dream["last"]
        time.sleep(0.1)
    raise AssertionError("the Dreamer never finished")


def test_a_key_works_at_once_and_after_a_restart(make_client, fake, tmp_path):  # noqa: F811
    with make_client() as client:
        assert client.get("/api/status").json() == {"can_extract": False}
        res = _set_key(client, "inworld", "  Basic inworld-good\n")
        assert res.status_code == 200, res.text
        assert res.json()["keys"] == {"inworld": True, "tinker": False}
        assert len(_remember(client, "I moved to Oslo and I adopted a cat")["notes"]) == 2
        assert fake.models_used("You extract") == [DEEPSEEK]
        assert fake.models_used("You score") == [QWEN]

    path = tmp_path / "llm_settings.json"
    assert path.stat().st_mode & 0o077 == 0
    with make_client() as client:
        assert client.get("/api/status").json() == {"can_extract": True}
        shown = client.get("/api/settings").text + client.get("/api/settings/models").text
        assert "inworld-good" in path.read_text() and "inworld-good" not in shown


def test_a_wrong_key_is_not_saved_or_echoed(make_client, fake):  # noqa: F811
    with make_client() as client:
        res = _set_key(client, "tinker", "tinker-secret-but-wrong")
        assert res.status_code == 422
        assert "didn't accept" in res.json()["detail"]
        assert "tinker-secret-but-wrong" not in res.text
        for junk in ("", "two words", "schlüssel"):
            assert _set_key(client, "tinker", junk).status_code == 422
        assert client.get("/api/settings").json()["keys"]["tinker"] is False


def test_each_job_can_use_its_own_model(make_client, fake):  # noqa: F811
    with make_client() as client:
        _set_key(client, "inworld", "inworld-good")
        choice = {"job": "score", "provider": "tinker", "model": "org/T-1:serving"}
        res = client.post("/api/settings/job", json=choice)
        assert res.status_code == 422 and "key first" in res.json()["detail"]

        _set_key(client, "tinker", "tinker-good")
        res = client.post("/api/settings/job", json=choice).json()
        assert res["jobs"]["score"]["using"] == {"provider": "tinker", "model": "org/T-1:serving"}
        _remember(client, "I moved to Oslo")
        assert fake.models_used("You extract") == [DEEPSEEK]
        assert fake.models_used("You score") == ["org/T-1:serving"]

        fake.broken_models.add("lab/zeta")
        res = client.post("/api/settings/job", json={**choice, "provider": "inworld", "model": "lab/zeta"})
        assert res.status_code == 422 and "no such model" in res.json()["detail"]
        assert client.get("/api/settings").json()["jobs"]["score"]["using"]["provider"] == "tinker"

        res = _set_key(client, "tinker", None).json()
        assert res["jobs"]["score"]["using"] == {"provider": "inworld", "model": QWEN}
        res = client.post("/api/settings/job", json={"job": "score"}).json()
        assert res["jobs"]["score"]["choice"] is None


def test_model_lists_carry_prices(make_client, fake):  # noqa: F811
    with make_client() as client:
        assert client.get("/api/settings/models").json() == {}
        _set_key(client, "inworld", "inworld-good")
        _set_key(client, "tinker", "tinker-good")
        assert client.get("/api/settings/models").json() == {
            "inworld": [
                {"id": "lab/alpha", "input": None, "output": None},
                {"id": "lab/zeta", "input": 0.3, "output": 1.2},
            ],
            "tinker": [{"id": "org/T-1:serving", "input": 0.12, "output": 0.96}],
        }


def test_a_new_key_retries_what_the_old_one_failed(make_client, fake, tmp_path):  # noqa: F811
    LLMSettings(keys={"inworld": "revoked"}).save(tmp_path / "llm_settings.json")
    with make_client() as client:
        message_id = client.post("/api/remember", json={"text": "I moved to Oslo"}).json()["message_id"]
        for _ in range(100):
            out = client.get(f"/api/remember/{message_id}").json()
            if out["paused"]:
                break
            time.sleep(0.1)
        assert out["status"] == "pending" and out["notes"] == []
        assert (out["paused"]["status"], out["paused"]["provider"]) == (401, "inworld")
        assert "401" in out["error"] and "revoked" not in out["error"]
        shown = client.get("/api/settings").json()["extraction"]
        assert shown["waiting"] == 1 and shown["paused"]["status"] == 401
        assert _remember(client, "Word for word", verbatim=True)["status"] == "completed"
        _set_key(client, "inworld", "inworld-good")
        for _ in range(100):
            out = client.get(f"/api/remember/{message_id}").json()
            if out["status"] == "completed":
                break
            time.sleep(0.1)
        assert [n["content"] for n in out["notes"]] == ["I moved to Oslo"]
        assert client.get("/api/settings").json()["extraction"] == {"paused": None, "waiting": 0}


def test_the_dreamer_runs_on_request_and_reasons(make_client, fake, tmp_path):  # noqa: F811
    with make_client() as client:
        assert client.post("/api/dream").status_code == 422
        client.post("/api/settings/nightly", json={"on": False})
        _set_key(client, "inworld", "inworld-good")
        _remember(client, "I moved to Oslo")
        fake.requests.clear()
        assert client.post("/api/dream").status_code == 202
        last = _wait_for_dream(client)
        assert "error" not in last and last["requests_sent"] > 0 and last["requests_failed"] == 0
        assert {r["model"] for r in fake.requests} == {DEEPSEEK}
        # Only the check of what the Dreamer concluded needs to think.
        assert {r["messages"][0]["content"][:9]: r["reasoning_effort"] for r in fake.requests} == {
            "You analy": "none", "You turn ": "none", "You check": "high",
        }
        assert last["statements_found"] == 1
        # And only what does not think is kept from going on forever.
        assert all(("max_tokens" in r) == (r["reasoning_effort"] == "none") for r in fake.requests)
    with make_client() as client:
        settings = client.get("/api/settings").json()
        assert settings["dream"]["last"] == last and settings["nightly"] is False


@pytest.mark.parametrize("nightly", [True, False])
def test_the_daily_run_starts_only_when_due_and_switched_on(
    make_client, fake, tmp_path, nightly  # noqa: F811
):
    LLMSettings(keys={"inworld": "inworld-good"}, nightly=nightly).save(tmp_path / "llm_settings.json")
    with make_client() as client:
        if nightly:
            _wait_for_dream(client)
        else:
            time.sleep(0.5)
            assert client.get("/api/settings").json()["dream"] == {"running": False, "last": None}
    if nightly:
        before = json.loads((tmp_path / "last_dream.json").read_text())
        with make_client() as client:
            time.sleep(0.5)
            assert client.get("/api/settings").json()["dream"]["last"] == before


def test_reasoning_levels_that_tinker_would_refuse_are_replaced():
    def effort(job: str, model: str) -> object:
        return provider_for_job(job, "tinker", model).extra_body["reasoning_effort"]

    assert effort("extract", "zai-org/GLM-5.3-Flash:peft:262144:serving") == "low"
    assert effort("dream", "Qwen/Qwen3.8-27B:peft:262144:serving") == "xhigh"
    assert effort("extract", LLM_JOB_MODELS["extract"]["tinker"]) == "none"
    with pytest.raises(LLMConfigError):
        provider_for_job("extract", "nousresearch")


def test_settings_do_not_show_keys_when_printed():
    assert "secret" not in repr(LLMSettings(keys={"inworld": "secret"}))


def _conclusion(client: TestClient) -> dict:
    """Return the one statement among the stored memories."""
    found, = [n for n in client.get("/api/notes").json()
              if n["statement_kind"] and not n["is_invalidated"]]
    return found


def test_a_conclusion_shows_its_words_and_goes_with_them(make_client, fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr("mnemosyne.web.dreams.WEB_DREAM_AFTER_CORRECTION_SECONDS", 0.3)
    with make_client() as client:
        assert client.get("/api/card").json()["sections"] == {}
        _set_key(client, "inworld", "inworld-good")
        client.post("/api/settings/nightly", json={"on": True})
        note, = _remember(client, "I can't eat shrimp")["notes"]
        client.post("/api/dream")
        _wait_for_dream(client)

        shown = _conclusion(client)
        assert [e["words"] for e in shown["evidence"]] == ["I can't eat shrimp"]
        line, = client.get("/api/card").json()["sections"]["limits"]
        assert line["content"] == shown["content"] and line["evidence"] == shown["evidence"]
        out = client.post("/api/recall", json={"query": "shrimp"}).json()
        result, = out["results"]  # the quote is not a second result
        assert result["note"]["id"] == shown["id"]
        assert result["evidence"][0]["note_id"] == note["id"]
        assert out["messages"] == []  # nor a third, as a message

        # Thumbs start nothing. A correction takes the line away now and looks again soon.
        before = client.get("/api/settings").json()["dream"]["last"]
        client.post("/api/feedback", json={"note_id": note["id"], "kind": "thumbs_up", "query": "x"})
        time.sleep(0.5)
        assert client.get("/api/settings").json()["dream"]["last"] == before
        client.post("/api/feedback", json={
            "note_id": note["id"], "kind": "correction", "correction": "I can't eat crab",
        })
        assert client.get("/api/card").json()["sections"] == {}
        for _ in range(100):
            if client.get("/api/settings").json()["dream"]["last"] != before:
                break
            time.sleep(0.1)
        assert [e["words"] for e in _conclusion(client)["evidence"]] == ["I can't eat crab"]
