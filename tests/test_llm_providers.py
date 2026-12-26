"""Tests for provider selection and the requests each provider receives."""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import httpx
import pytest

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import INWORLD_MAX_CONCURRENCY, LLM_JOB_MODELS
from mnemosyne.dreamer import ChatBatchClient, GeminiClient, create_dreamer_backend
from mnemosyne.dreamer.task_builder import build_verify_requests
from mnemosyne.llm import LLMConfigError, get_provider, provider_from_env
from mnemosyne.llm.settings import LLMSettings
from mnemosyne.pipeline.deriver import Deriver, SplitDeriver
from mnemosyne.pipeline.extraction import Source
from mnemosyne.utils.jsonparse import parse_json_object
from tests.fakes import FakeEmbedder

_ENV = [
    "MNEMOSYNE_LLM_PROVIDER", "MNEMOSYNE_LLM_MODEL", "MNEMOSYNE_LLM_REASONING_EFFORT",
    "MNEMOSYNE_LLM_MAX_CONCURRENCY",
    "MNEMOSYNE_DREAMER_PROVIDER", "MNEMOSYNE_DREAMER_MODEL",
    "NOUSRESEARCH_API_KEY", "INWORLD_API_KEY", "TINKER_API_KEY", "GEMINI_API_KEY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch) -> None:
    """Keep the developer's own configuration out of these tests."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


SOURCE = Source("hello", datetime(2026, 12, 25, tzinfo=UTC))


async def _sent_request(deriver: Deriver, reply: str = '{"notes": []}') -> httpx.Request:
    """Run one extraction against a mock transport and return the HTTP request."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer with the reply."""
        sent.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    deriver._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await deriver.extract(SOURCE)
    await deriver.close()
    return sent[0]


class TestSelection:
    def test_default_is_unchanged(self):
        assert provider_from_env().name == "nousresearch"

    def test_environment_and_argument(self, monkeypatch):
        monkeypatch.setenv("MNEMOSYNE_LLM_PROVIDER", " Tinker ")
        assert provider_from_env().name == "tinker"
        assert provider_from_env("inworld").name == "inworld"

    def test_unknown_provider(self):
        with pytest.raises(LLMConfigError, match="inworld"):
            get_provider("openai")

    def test_missing_key_names_the_variable(self):
        with pytest.raises(LLMConfigError, match="TINKER_API_KEY"):
            Deriver.from_provider(get_provider("tinker"))

    def test_other_model_drops_the_preset_reasoning_level(self, monkeypatch):
        assert get_provider("tinker").extra_body == {"reasoning_effort": "none"}
        assert get_provider("tinker", model="other").extra_body == {}
        monkeypatch.setenv("MNEMOSYNE_LLM_MODEL", "other")
        monkeypatch.setenv("MNEMOSYNE_LLM_REASONING_EFFORT", "low")
        assert provider_from_env("tinker").extra_body == {"reasoning_effort": "low"}

    @pytest.mark.parametrize("given, expected", [
        ("", INWORLD_MAX_CONCURRENCY), (" 5 ", 5),
        ("0", INWORLD_MAX_CONCURRENCY), ("many", INWORLD_MAX_CONCURRENCY),
    ])
    def test_requests_at_once_depend_on_the_account(self, monkeypatch, given, expected):
        monkeypatch.setenv("MNEMOSYNE_LLM_MAX_CONCURRENCY", given)
        assert get_provider("inworld").max_concurrency == expected
        settings = LLMSettings(keys={"inworld": "key"})
        for job in LLM_JOB_MODELS:
            assert settings.resolve(job)[0].max_concurrency == expected


class TestRequests:
    async def test_inworld(self, monkeypatch):
        monkeypatch.setenv("INWORLD_API_KEY", "YmFzZTY0")
        request = await _sent_request(Deriver.from_provider(get_provider("inworld")))
        body = json.loads(request.content)
        assert str(request.url) == "https://api.inworld.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Basic YmFzZTY0"
        assert body["model"] == "inworld/models/deepseek-v3.2"
        assert body["response_format"] == {"type": "json_object"}
        assert "reasoning_effort" not in body

    async def test_tinker(self, monkeypatch):
        monkeypatch.setenv("TINKER_API_KEY", "tml-key")
        request = await _sent_request(
            Deriver.from_provider(get_provider("tinker")),
            reply='Here you go:\n```json\n{"notes": []}\n```',
        )
        body = json.loads(request.content)
        assert str(request.url) == (
            "https://serving.thinkingmachines.dev/prod/oai/api/v1/chat/completions"
        )
        assert request.headers["authorization"] == "Bearer tml-key"
        assert body["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144:serving"
        assert body["reasoning_effort"] == "none"
        assert "response_format" not in body

    async def test_retry_after_is_honoured(self, monkeypatch):
        sleep = AsyncMock()
        monkeypatch.setattr("mnemosyne.pipeline.deriver.asyncio.sleep", sleep)
        deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
        ok = httpx.Response(200, json={"choices": [{"message": {"content": '{"notes": []}'}}]})
        deriver._client.post = AsyncMock(
            side_effect=[httpx.Response(429, headers={"retry-after": "20"}), ok]
        )
        await deriver.extract(SOURCE)
        assert 20.0 <= sleep.call_args.args[0] <= 25.0


class TestJsonParsing:
    @pytest.mark.parametrize("text", [
        '{"a": 1}', ' \n{"a": 1}\n', '```json\n{"a": 1}\n```', 'Sure {ok}: {"a": 1} done.',
    ])
    def test_finds_the_object(self, text):
        assert parse_json_object(text) == {"a": 1}

    @pytest.mark.parametrize("text", ["", "no json", "[1]", "3", '{"a": ', None, {"a": 1}])
    def test_rejects_anything_else(self, text):
        with pytest.raises(ValueError):
            parse_json_object(text)


class TestDreamerBackend:
    async def test_none_without_keys(self):
        assert create_dreamer_backend(get_provider("inworld")) is None

    async def test_follows_the_llm_provider(self, monkeypatch):
        monkeypatch.setenv("INWORLD_API_KEY", "k")
        backend = create_dreamer_backend(get_provider("inworld"))
        assert isinstance(backend, ChatBatchClient)
        assert backend._client._model == "inworld/models/deepseek-v3.2"
        await backend.close()

    async def test_gemini_is_preferred_for_its_batch_api(self, monkeypatch):
        monkeypatch.setenv("INWORLD_API_KEY", "k")
        monkeypatch.setenv("GEMINI_API_KEY", "g")
        assert isinstance(create_dreamer_backend(get_provider("inworld")), GeminiClient)

    async def test_explicit_choice_wins(self, monkeypatch):
        monkeypatch.setenv("TINKER_API_KEY", "k")
        monkeypatch.setenv("GEMINI_API_KEY", "g")
        monkeypatch.setenv("MNEMOSYNE_DREAMER_PROVIDER", "tinker")
        monkeypatch.setenv("MNEMOSYNE_DREAMER_MODEL", "other-model")
        backend = create_dreamer_backend(get_provider("inworld"))
        assert backend._client._model == "other-model"
        assert backend._client._extra_body == {}
        await backend.close()

    async def test_unknown_choice(self, monkeypatch):
        monkeypatch.setenv("MNEMOSYNE_DREAMER_PROVIDER", "openai")
        with pytest.raises(LLMConfigError, match="gemini"):
            create_dreamer_backend(get_provider("inworld"))

    async def test_results_keep_their_position_and_concurrency_is_capped(self):
        deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
        running = peak = 0

        async def post(url: str, headers: dict, json: dict) -> httpx.Response:
            """Fail the second request and echo the others."""
            nonlocal running, peak
            import asyncio

            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            text = json["messages"][1]["content"]
            if text == "1":
                return httpx.Response(400, json={})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": f'{{"n": {text}}}'}}]
            })

        deriver._client.post = post
        request, = build_verify_requests([{"statement": "x"}])
        requests = [{**request, "contents": [{"role": "user", "parts": [{"text": str(i)}]}]}
                    for i in range(6)]
        client = ChatBatchClient(deriver, max_concurrency=2)
        job = await client.poll_until_done(await client.submit_batch(requests, "t"))
        assert await client.get_results(job) == [
            {"n": 0}, None, {"n": 2}, {"n": 3}, {"n": 4}, {"n": 5}
        ]
        assert peak == 2
        await client.close()


class TestMemoryAPI:
    async def test_constructor_choice_reaches_reflect_and_dreamer(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TINKER_API_KEY", "k")
        api = MemoryAPI(str(tmp_path), embedder=FakeEmbedder(), llm_provider="tinker")
        await api.initialize()
        try:
            # Split also with one model, or what code refused is never looked at again.
            assert isinstance(api._deriver, SplitDeriver)
            assert api._deriver._extractor is api._deriver._scorer
            assert "thinkingmachines" in api._deriver._extractor._base_url
            assert isinstance(api._dreamer_backend, ChatBatchClient)
        finally:
            await api.close()

    async def test_works_without_any_key(self, tmp_path):
        api = MemoryAPI(str(tmp_path), embedder=FakeEmbedder())
        await api.initialize()
        try:
            peer = await api.create_peer("Max")
            with pytest.raises(RuntimeError, match="Dreamer not available"):
                await api.run_dreamer_cycle(peer.id)
        finally:
            await api.close()

    async def test_the_scoring_model_looks_for_missed_limits(self, tmp_path):
        settings = LLMSettings(keys={"inworld": "dummy"})
        api = MemoryAPI(str(tmp_path), embedder=FakeEmbedder(), llm_settings=settings)
        await api.initialize()
        try:
            small, large = api._dreamer._small, api._dreamer._gemini
            assert small._client._model == settings.resolve("score")[0].model
            assert large._client._model == settings.resolve("dream")[0].model
            assert (small._job, large._job) == ("limits", "dream")  # how the tokens are counted
        finally:
            await api.close()
