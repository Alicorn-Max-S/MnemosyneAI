"""OpenAI-compatible LLM providers and how to choose between them.

Every provider here is reached through ``POST {base_url}/chat/completions``.
They differ in credentials, in whether ``response_format`` is honoured, and in
how many requests may be in flight at once; those differences live in
:class:`LLMProvider` so callers never branch on a provider's name.
"""

import logging
import os
from dataclasses import dataclass, field, replace

from mnemosyne.config import (
    INWORLD_BASE_URL,
    INWORLD_MAX_CONCURRENCY,
    INWORLD_MODEL,
    LLM_DEFAULT_PROVIDER,
    LLM_MAX_CONCURRENCY_ENV,
    LLM_MODEL_ENV,
    LLM_PROVIDER_ENV,
    LLM_REASONING_EFFORT_ENV,
    NOUSRESEARCH_BASE_URL,
    NOUSRESEARCH_MAX_CONCURRENCY,
    NOUSRESEARCH_MODEL,
    PROVIDER_INWORLD,
    PROVIDER_NOUSRESEARCH,
    PROVIDER_TINKER,
    TINKER_BASE_URL,
    TINKER_MAX_CONCURRENCY,
    TINKER_MODEL,
    TINKER_REASONING_EFFORT,
    TINKER_REASONING_SUBSTITUTES,
)

logger = logging.getLogger(__name__)


class LLMConfigError(ValueError):
    """Raised when the provider configuration is unusable (unknown name, no key)."""


@dataclass(frozen=True)
class LLMProvider:
    """Connection settings for one OpenAI-compatible provider."""

    name: str
    base_url: str
    api_key_env: str
    model: str
    auth_scheme: str = "Bearer"
    # False when the provider ignores response_format; JSON then comes from the
    # prompt alone and the reply is parsed tolerantly.
    supports_json_mode: bool = True
    max_concurrency: int = 4
    # Extra top-level request fields, e.g. {"reasoning_effort": "none"}.
    extra_body: dict[str, object] = field(default_factory=dict)

    def api_key(self) -> str | None:
        """Return this provider's API key from the environment, or None if unset."""
        return os.environ.get(self.api_key_env, "").strip() or None

    def require_api_key(self) -> str:
        """Return the API key, raising LLMConfigError when it is not set."""
        key = self.api_key()
        if key is None:
            raise LLMConfigError(
                f"LLM provider {self.name!r} needs {self.api_key_env} to be set"
            )
        return key


PROVIDERS: dict[str, LLMProvider] = {
    PROVIDER_NOUSRESEARCH: LLMProvider(
        name=PROVIDER_NOUSRESEARCH,
        base_url=NOUSRESEARCH_BASE_URL,
        api_key_env="NOUSRESEARCH_API_KEY",
        model=NOUSRESEARCH_MODEL,
        max_concurrency=NOUSRESEARCH_MAX_CONCURRENCY,
    ),
    PROVIDER_INWORLD: LLMProvider(
        name=PROVIDER_INWORLD,
        base_url=INWORLD_BASE_URL,
        api_key_env="INWORLD_API_KEY",
        model=INWORLD_MODEL,
        # Inworld issues keys already Base64-encoded for HTTP Basic auth.
        auth_scheme="Basic",
        max_concurrency=INWORLD_MAX_CONCURRENCY,
    ),
    PROVIDER_TINKER: LLMProvider(
        name=PROVIDER_TINKER,
        base_url=TINKER_BASE_URL,
        api_key_env="TINKER_API_KEY",
        model=TINKER_MODEL,
        supports_json_mode=False,
        max_concurrency=TINKER_MAX_CONCURRENCY,
        extra_body={"reasoning_effort": TINKER_REASONING_EFFORT},
    ),
}


def usable_effort(name: str, model: str, effort: str) -> str:
    """Return a reasoning level the model has. Tinker answers 400 to any other."""
    if name == PROVIDER_TINKER:
        for prefix, substitutes in TINKER_REASONING_SUBSTITUTES.items():
            if model.startswith(prefix):
                return substitutes.get(effort, effort)
    return effort


def least_effort(name: str | None, model: str) -> str | None:
    """Return the level for as little reasoning as possible, None if there is no telling."""
    if name not in (PROVIDER_INWORLD, PROVIDER_TINKER):
        return None
    return usable_effort(name, model, "none")


def get_provider(
    name: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> LLMProvider:
    """Return a provider by name, optionally with another model or reasoning level.

    A provider's preset ``reasoning_effort`` is known to suit its default model
    only, and an unsupported level is rejected with HTTP 400. Choosing another
    model therefore drops the preset unless a level is given explicitly.

    Raises:
        LLMConfigError: If the name is not a known provider.
    """
    provider = PROVIDERS.get(name.strip().lower())
    if provider is None:
        raise LLMConfigError(
            f"Unknown LLM provider {name!r}; expected one of {sorted(PROVIDERS)}"
        )

    extra_body = dict(provider.extra_body)
    if model and model != provider.model:
        extra_body.pop("reasoning_effort", None)
    if reasoning_effort:
        extra_body["reasoning_effort"] = reasoning_effort
    return replace(
        provider, model=model or provider.model, extra_body=extra_body,
        max_concurrency=_max_concurrency(provider.max_concurrency),
    )


def _max_concurrency(preset: int) -> int:
    """Return how many requests may run at once. Accounts of one provider differ in that."""
    given = os.environ.get(LLM_MAX_CONCURRENCY_ENV, "").strip()
    if not given:
        return preset
    if given.isdecimal() and int(given) > 0:
        return int(given)
    logger.warning("%s is no number above 0, using %d", LLM_MAX_CONCURRENCY_ENV, preset)
    return preset


def provider_from_env(
    name: str | None = None, model: str | None = None
) -> LLMProvider:
    """Resolve the provider from arguments, then environment, then the default.

    Reads MNEMOSYNE_LLM_PROVIDER, MNEMOSYNE_LLM_MODEL, and
    MNEMOSYNE_LLM_REASONING_EFFORT for whatever the caller leaves out.

    Raises:
        LLMConfigError: If the resolved name is not a known provider.
    """
    return get_provider(
        name or os.environ.get(LLM_PROVIDER_ENV, "").strip() or LLM_DEFAULT_PROVIDER,
        model=model or os.environ.get(LLM_MODEL_ENV, "").strip() or None,
        reasoning_effort=os.environ.get(LLM_REASONING_EFFORT_ENV, "").strip() or None,
    )
