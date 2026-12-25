"""Chooses which provider runs the Dreamer's requests."""

import logging
import os
from collections.abc import Callable
from dataclasses import replace

from mnemosyne.config import (
    DREAMER_MODEL_ENV,
    DREAMER_PROVIDER_ENV,
    DREAMER_REQUEST_TIMEOUT,
    GEMINI_MODEL,
    PROVIDER_GEMINI,
)
from mnemosyne.dreamer.chat_client import ChatBatchClient
from mnemosyne.dreamer.gemini_client import GeminiClient
from mnemosyne.llm.providers import LLMConfigError, LLMProvider, get_provider
from mnemosyne.pipeline.deriver import Deriver, Slot

logger = logging.getLogger(__name__)


def create_dreamer_backend(
    llm_provider: LLMProvider,
    slot_for: Callable[[LLMProvider], Slot] | None = None,
) -> GeminiClient | ChatBatchClient | None:
    """Create the Dreamer's backend, or return None when no usable key is set.

    MNEMOSYNE_DREAMER_PROVIDER decides when set. Otherwise Gemini is used if
    GEMINI_API_KEY is present, since it is the only provider with a (half-price)
    batch API, and `llm_provider`, the one chosen for the Deriver, if not.
    MNEMOSYNE_DREAMER_MODEL overrides the model of whichever is used.
    `slot_for` gives a chat provider's requests their share of its limit.

    Raises:
        LLMConfigError: If MNEMOSYNE_DREAMER_PROVIDER names an unknown provider.
    """
    choice = os.environ.get(DREAMER_PROVIDER_ENV, "").strip().lower()
    model = os.environ.get(DREAMER_MODEL_ENV, "").strip() or None
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if choice == PROVIDER_GEMINI or (not choice and gemini_key):
        if not gemini_key:
            logger.warning("Dreamer provider is gemini but GEMINI_API_KEY is not set")
            return None
        logger.info("Dreamer uses the Gemini Batch API")
        return GeminiClient(api_key=gemini_key, model=model or GEMINI_MODEL)

    if choice and choice != llm_provider.name:
        try:
            provider = get_provider(choice, model=model)
        except LLMConfigError as exc:
            raise LLMConfigError(f"{DREAMER_PROVIDER_ENV}: {exc}, or 'gemini'") from exc
    elif model and model != llm_provider.model:
        # The reasoning level was chosen for the other model; drop it.
        extra_body = {
            k: v for k, v in llm_provider.extra_body.items() if k != "reasoning_effort"
        }
        provider = replace(llm_provider, model=model, extra_body=extra_body)
    else:
        provider = llm_provider

    if provider.api_key() is None:
        if choice:
            logger.warning(
                "Dreamer provider is %s but %s is not set", provider.name, provider.api_key_env
            )
        return None
    logger.info("Dreamer uses %s (%s), without batching", provider.name, provider.model)
    return ChatBatchClient(
        Deriver.from_provider(
            provider, timeout=DREAMER_REQUEST_TIMEOUT, slot=slot_for and slot_for(provider)
        ),
        max_concurrency=provider.max_concurrency,
    )
