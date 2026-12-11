"""The composition root: YAML config in, a wired Pipeline out.

This is the only module that names concrete components. Everything else
depends on the Protocols, so swapping an implementation means changing one
`type:` line in YAML (and registering the class here once).

Secrets never live in YAML. A value written as `${VAR}` is replaced with the
environment variable VAR, or with VAR from a `.env` file if it is not set.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import (
    Chunker,
    ComponentConfig,
    Connector,
    Embedder,
    Extractor,
    Sink,
    StateStore,
)
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.pymupdf import PyMuPdfExtractor, PyMuPdfExtractorConfig
from libai.extractors.router import ExtractorRouter
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig


class ConfigError(ValueError):
    """The configuration cannot be turned into a Pipeline."""


# -- component registries -----------------------------------------------------


@dataclass(frozen=True)
class _Registration[T]:
    config_model: type[ComponentConfig]
    build: Callable[[Any], T]


class Registry[T]:
    """Maps a YAML `type:` name to a component class and its config model."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, _Registration[T]] = {}

    def register(
        self, name: str, config_model: type[ComponentConfig], build: Callable[[Any], T]
    ) -> None:
        self._entries[name] = _Registration(config_model, build)

    def create(self, spec: Mapping[str, Any]) -> T:
        settings = dict(spec)
        name = settings.pop("type", None)
        if name is None:
            raise ConfigError(f"{self.kind}: missing 'type'")
        entry = self._entries.get(name)
        if entry is None:
            known = ", ".join(sorted(self._entries)) or "none"
            raise ConfigError(f"{self.kind}: unknown type {name!r} (known: {known})")
        try:
            config = entry.config_model.model_validate(settings)
        except ValidationError as exc:
            raise ConfigError(f"{self.kind} {name!r}: {exc}") from exc
        try:
            return entry.build(config)
        except ImportError as exc:  # an optional extra the component needs is not installed
            raise ConfigError(f"{self.kind} {name!r}: {exc}") from exc


CONNECTORS: Registry[Connector] = Registry("connector")
EXTRACTORS: Registry[Extractor] = Registry("extractor")
CHUNKERS: Registry[Chunker] = Registry("chunker")
EMBEDDERS: Registry[Embedder] = Registry("embedder")
SINKS: Registry[Sink] = Registry("sink")
STATE_STORES: Registry[StateStore] = Registry("state")


class ExtractorRouterConfig(ComponentConfig):
    """`routes` maps a MIME type (or `type/*`) to the extractor section for it."""

    routes: dict[str, dict[str, Any]] = Field(min_length=1)


def _build_router(config: ExtractorRouterConfig) -> ExtractorRouter:
    return ExtractorRouter({mime: EXTRACTORS.create(spec) for mime, spec in config.routes.items()})


CONNECTORS.register("files", FileConnectorConfig, FileConnector)
EXTRACTORS.register("text", TextExtractorConfig, TextExtractor)
EXTRACTORS.register("pdf", PdfExtractorConfig, PdfExtractor)
EXTRACTORS.register("pymupdf", PyMuPdfExtractorConfig, PyMuPdfExtractor)
EXTRACTORS.register("router", ExtractorRouterConfig, _build_router)
CHUNKERS.register("fixed", FixedSizeChunkerConfig, FixedSizeChunker)
EMBEDDERS.register("fake", FakeEmbedderConfig, FakeEmbedder)
SINKS.register("memory", MemorySinkConfig, MemorySink)
STATE_STORES.register("memory", MemoryStateStoreConfig, MemoryStateStore)
STATE_STORES.register("sqlite", SqliteStateStoreConfig, SqliteStateStore)


# -- the config file ----------------------------------------------------------

Spec = dict[str, Any]


class PipelineConfig(BaseModel):
    """The shape of the YAML file. Each section's own keys are checked by its component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sources: list[Spec] = Field(min_length=1)
    extractor: Spec
    chunker: Spec
    embedder: Spec
    sinks: list[Spec] = Field(min_length=1)
    state: Spec = Field(default_factory=lambda: {"type": "memory"})


class _DotEnv(BaseSettings):
    """Every key of a `.env` file, kept as-is (extra keys are allowed)."""

    model_config = SettingsConfigDict(extra="allow", case_sensitive=True)


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _interpolate(value: Any, lookup: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda match: lookup(match.group(1)), value)
    if isinstance(value, Mapping):
        return {key: _interpolate(item, lookup) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, lookup) for item in value]
    return value


def resolve_env(data: Any, env_file: Path | None = Path(".env")) -> Any:
    """Replace every `${VAR}` in `data` from the environment, then from `env_file`."""
    dotenv: dict[str, Any] | None = None

    def lookup(name: str) -> str:
        nonlocal dotenv
        if name in os.environ:
            return os.environ[name]
        if dotenv is None:
            dotenv = dict(_DotEnv(_env_file=env_file).model_extra or {}) if env_file else {}
        if name in dotenv:
            return str(dotenv[name])
        raise ConfigError(f"Environment variable {name} is not set (referenced as ${{{name}}})")

    return _interpolate(data, lookup)


def load_config(path: Path, env_file: Path | None = Path(".env")) -> PipelineConfig:
    """Read a YAML config file and resolve its `${VAR}` references.

    Relative `path:` values inside it stay relative to the working directory.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read config {path}: {exc}") from exc
    return parse_config(raw, env_file=env_file)


def parse_config(raw: Any, env_file: Path | None = Path(".env")) -> PipelineConfig:
    """Validate an already-loaded config mapping and resolve its `${VAR}` references."""
    if not isinstance(raw, Mapping):
        raise ConfigError("Config must be a mapping of sections")
    try:
        return PipelineConfig.model_validate(resolve_env(raw, env_file))
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def build_pipeline(config: PipelineConfig | Mapping[str, Any] | Path) -> Pipeline:
    """Build a Pipeline from a config object, a mapping, or a YAML file path."""
    if isinstance(config, Path):
        config = load_config(config)
    elif not isinstance(config, PipelineConfig):
        config = parse_config(config)
    return Pipeline(
        connectors=[CONNECTORS.create(spec) for spec in config.sources],
        extractor=EXTRACTORS.create(config.extractor),
        chunker=CHUNKERS.create(config.chunker),
        embedder=EMBEDDERS.create(config.embedder),
        sinks=[SINKS.create(spec) for spec in config.sinks],
        state=STATE_STORES.create(config.state),
    )
