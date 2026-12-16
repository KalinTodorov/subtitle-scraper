"""The Answerer that the `answerer:` section of libai.yaml describes.

The library keeps the section without reading it (ADR 0005); the server builds
it here. Only `type: openrouter` exists, and it is the default, so the section
may be left out. The API key is never in the section: it comes from
OPENROUTER_API_KEY in the environment, or in `.env`. Without a key there is no
Answerer, and the rest of the UI works as usual.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from libai import ConfigError
from libai_server.answering import Answerer
from libai_server.openrouter import KEY_VARIABLE, OpenRouterConfig, OpenRouterProvider


class _ProviderKeys(BaseSettings):
    """The provider keys, from the environment, then from a `.env` file."""

    model_config = SettingsConfigDict(extra="ignore", case_sensitive=True)

    OPENROUTER_API_KEY: SecretStr | None = None


def build_answerer(
    spec: Mapping[str, Any] | None, env_file: Path | None = Path(".env")
) -> Answerer | None:
    """The Answerer `spec` describes, or None when no API key is set."""
    settings = dict(spec or {})
    kind = settings.get("type", "openrouter")
    if kind != "openrouter":
        raise ConfigError(f"answerer: unknown type {kind!r} (known: openrouter)")
    if "api_key" in settings:
        raise ConfigError(
            f"answerer: no api_key in YAML. Set {KEY_VARIABLE} in the environment or in .env"
        )
    try:
        config = OpenRouterConfig.model_validate(settings)
    except ValidationError as exc:
        # Without the values given: one of them may be a secret written in the wrong place.
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"answerer 'openrouter': {problems}") from None
    key = _ProviderKeys(_env_file=env_file).OPENROUTER_API_KEY
    if key is None or not key.get_secret_value():
        return None
    if not key.get_secret_value().isascii() or not key.get_secret_value().isprintable():
        # It could not go in an HTTP header; the error would hold the whole header.
        raise ConfigError(
            f"{KEY_VARIABLE} holds characters a key cannot have (quotes pasted with it?)"
        )
    models = (config.model, *(m for m in config.models if m != config.model))
    return Answerer(OpenRouterProvider(config, key), models)
