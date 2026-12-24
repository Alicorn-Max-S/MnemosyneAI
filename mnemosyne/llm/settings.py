"""API keys and per-job model choices that can change while the app runs."""

import os
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, Field

from mnemosyne.config import (
    LLM_JOB_MODELS,
    LLM_JOB_REASONING,
    PROVIDER_INWORLD,
    PROVIDER_TINKER,
    TINKER_REASONING_SUBSTITUTES,
)
from mnemosyne.llm.providers import LLMConfigError, LLMProvider, get_provider

# The providers offered for choosing, in the order they are picked automatically.
CHOOSABLE_PROVIDERS = (PROVIDER_INWORLD, PROVIDER_TINKER)


class JobChoice(BaseModel):
    """The provider and model picked for one job."""

    provider: str
    model: str


def provider_for_job(job: str, name: str, model: str | None = None) -> LLMProvider:
    """Return a provider set up for a job, with the job's own model unless given one.

    Raises:
        LLMConfigError: If the job or the provider is unknown.
    """
    if job not in LLM_JOB_MODELS or name not in CHOOSABLE_PROVIDERS:
        raise LLMConfigError(f"Unknown job or provider: {job!r}, {name!r}")
    model = model or LLM_JOB_MODELS[job][name]
    effort = LLM_JOB_REASONING[job]
    if name == PROVIDER_TINKER:
        for prefix, substitutes in TINKER_REASONING_SUBSTITUTES.items():
            if model.startswith(prefix):
                effort = substitutes.get(effort, effort)
    provider = get_provider(name)
    return replace(provider, model=model, extra_body={"reasoning_effort": effort})


class LLMSettings(BaseModel):
    """What the Settings tab stores. Holds secrets: never return it from an endpoint."""

    keys: dict[str, str] = Field(default_factory=dict, repr=False)
    jobs: dict[str, JobChoice] = Field(default_factory=dict)
    nightly: bool = True

    @classmethod
    def load(cls, path: Path) -> "LLMSettings":
        """Read the settings, or return empty ones if nothing was saved yet."""
        return cls.model_validate_json(path.read_text()) if path.exists() else cls()

    def save(self, path: Path) -> None:
        """Write the settings so that only this user can read them, all or nothing."""
        temporary = path.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as file:
            file.write(self.model_dump_json(indent=2))
        temporary.replace(path)

    def key_for(self, provider: str) -> str | None:
        """Return the saved key, or the one in the provider's environment variable."""
        return self.keys.get(provider) or get_provider(provider).api_key()

    def resolve(self, job: str) -> tuple[LLMProvider, str] | None:
        """Return the provider and key that do a job, or None without any key.

        A choice whose provider has no key is passed over until it has one.
        """
        choice = self.jobs.get(job)
        if choice is not None and (key := self.key_for(choice.provider)):
            return provider_for_job(job, choice.provider, choice.model), key
        for name in CHOOSABLE_PROVIDERS:
            if key := self.key_for(name):
                return provider_for_job(job, name), key
        return None
