"""Lists the models a provider offers and tries one out."""

import logging

import httpx

from mnemosyne.config import (
    LLM_CHECK_TIMEOUT,
    LLM_REQUEST_TIMEOUT,
    PROVIDER_INWORLD,
    TINKER_MODELS_URL,
)
from mnemosyne.llm.providers import LLMProvider
from mnemosyne.pipeline.deriver import Deriver

logger = logging.getLogger(__name__)


def _per_million(price: object, tokens: int = 1) -> float | None:
    """Return a price for `tokens` tokens as dollars per million, None if unknown."""
    try:
        return round(float(str(price).lstrip("$")) * 1_000_000 / tokens, 4)
    except ValueError:
        return None


def _inworld_models(payload: dict) -> list[dict]:
    """Read Inworld's OpenRouter-style list, leaving out models that do not write text."""
    models = []
    for entry in payload["data"]:
        outputs = (entry.get("architecture") or {}).get("output_modalities") or ["text"]
        if "text" not in outputs:
            continue
        pricing = entry.get("pricing") or {}
        models.append({
            "id": entry["id"],
            "input": _per_million(pricing.get("prompt")),
            "output": _per_million(pricing.get("completion")),
        })
    return models


def _tinker_models(payload: list[dict]) -> list[dict]:
    """Read the table of served models that Tinker publishes with its docs."""
    return [
        {
            "id": entry["tinker_id"],
            "input": _per_million(entry.get("input"), 1_000_000),
            "output": _per_million(entry.get("output"), 1_000_000),
        }
        for entry in payload
    ]


async def list_models(
    provider: LLMProvider,
    api_key: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[dict]:
    """Return the provider's models as {"id", "input", "output"}, prices per million tokens.

    Raises:
        httpx.HTTPError: If the list cannot be fetched.
        ValueError: If the reply is not the expected list.
    """
    async with httpx.AsyncClient(timeout=LLM_REQUEST_TIMEOUT, transport=transport) as client:
        if provider.name == PROVIDER_INWORLD:
            response = await client.get(
                f"{provider.base_url}/models",
                headers={"Authorization": f"{provider.auth_scheme} {api_key}"},
            )
            parse = _inworld_models
        else:
            # The API's own list holds only the account's fine-tuned models.
            response = await client.get(TINKER_MODELS_URL)
            parse = _tinker_models
        response.raise_for_status()
    try:
        return sorted(parse(response.json()), key=lambda m: m["id"].lower())
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"unexpected model list from {provider.name}: {exc!r}") from exc


async def check_model(provider: LLMProvider, api_key: str) -> None:
    """Send one tiny request in the shape every job uses.

    Raises:
        DeriverAPIError: If the provider refuses the key or the model.
        DeriverParseError: If the model does not answer in JSON.
    """
    client = Deriver.from_provider(provider, api_key=api_key, timeout=LLM_CHECK_TIMEOUT)
    try:
        await client.call_json(
            [{"role": "user", "content": 'Reply with this JSON object only: {"ok": true}'}],
            temperature=0.1,
            max_retries=2,
            retry_delays=[1.0],
        )
    finally:
        await client.close()
    logger.info("Model %s on %s works", provider.model, provider.name)
