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
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.chunkers.page_aware import PageAwareChunker, PageAwareChunkerConfig
from libai.chunkers.recursive import RecursiveTokenChunker, RecursiveTokenChunkerConfig
from libai.chunkers.router import ChunkerRouter
from libai.chunkers.whole import WholeRecordChunker, WholeRecordChunkerConfig
from libai.connectors.documents_reports import (
    DocumentsReportsConnector,
    DocumentsReportsConnectorConfig,
)
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.connectors.wdi import WdiIndicatorConnector, WdiIndicatorConnectorConfig
from libai.connectors.web import WebConnector, WebConnectorConfig
from libai.core import (
    Chunker,
    ComponentConfig,
    Connector,
    Embedder,
    Extractor,
    MentionFinder,
    Reranker,
    Sink,
    StateStore,
    Tokenizer,
)
from libai.embedders.batching import BatchingEmbedder
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.embedders.openai import (
    AzureOpenAIEmbedder,
    AzureOpenAIEmbedderConfig,
    OpenAIEmbedder,
    OpenAIEmbedderConfig,
)
from libai.embedders.sentence_transformers import (
    SentenceTransformerEmbedder,
    SentenceTransformerEmbedderConfig,
)
from libai.extractors.fallback import FallbackExtractor
from libai.extractors.html import HtmlExtractor, HtmlExtractorConfig
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.pymupdf import PyMuPdfExtractor, PyMuPdfExtractorConfig
from libai.extractors.router import ExtractorRouter
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.extractors.txturl import TxtUrlExtractor, TxtUrlExtractorConfig
from libai.mentions import IndicatorNameMatcher
from libai.pipeline import Pipeline
from libai.rerankers.cross_encoder import CrossEncoderReranker, CrossEncoderRerankerConfig
from libai.rerankers.fake import FakeReranker, FakeRerankerConfig
from libai.retrieval import RetrievalConfig, Retriever
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.sinks.neo4j import Neo4jSink, Neo4jSinkConfig
from libai.sinks.pgvector import PgVectorSink, PgVectorSinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.state.postgres import PostgresStateStore, PostgresStateStoreConfig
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

    def unregister(self, name: str) -> None:
        """Forget a type, as a test that registered one for itself does afterwards."""
        self._entries.pop(name, None)

    def names(self) -> list[str]:
        """The type names registered, sorted."""
        return sorted(self._entries)

    def config_model(self, name: str) -> type[ComponentConfig] | None:
        """The config model of type `name`, or None for a type not registered."""
        entry = self._entries.get(name)
        return None if entry is None else entry.config_model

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
#: A chunker is built in two steps, because a token chunker counts with the Embedder's
#: tokenizer: its config first, then the Embedder the Pipeline will use.
type ChunkerFactory = Callable[[Embedder], Chunker]

CHUNKERS: Registry[ChunkerFactory] = Registry("chunker")
EMBEDDERS: Registry[Embedder] = Registry("embedder")
SINKS: Registry[Sink] = Registry("sink")
#: What finds the Indicators a Record's text mentions, for a graph Sink.
MENTION_FINDERS: Registry[MentionFinder] = Registry("mentions")
STATE_STORES: Registry[StateStore] = Registry("state")
#: What re-scores search candidates, named in the `retrieval:` section.
RERANKERS: Registry[Reranker] = Registry("reranker")


class ExtractorRouterConfig(ComponentConfig):
    """`routes` maps a MIME type (or `type/*`) to the extractor section for it."""

    routes: dict[str, dict[str, Any]] = Field(min_length=1)


def _build_router(config: ExtractorRouterConfig) -> ExtractorRouter:
    return ExtractorRouter({mime: EXTRACTORS.create(spec) for mime, spec in config.routes.items()})


class FallbackExtractorConfig(ComponentConfig):
    """`primary` is tried first; `secondary` when it raises or finds no text."""

    primary: dict[str, Any]
    secondary: dict[str, Any]


def _build_fallback(config: FallbackExtractorConfig) -> FallbackExtractor:
    return FallbackExtractor(EXTRACTORS.create(config.primary), EXTRACTORS.create(config.secondary))


class ChunkerRouterConfig(ComponentConfig):
    """`routes` maps a MIME type (or `type/*`) to a chunker section; `default` takes the rest."""

    routes: dict[str, dict[str, Any]] = Field(min_length=1)
    default: dict[str, Any] | None = None


def _build_chunker_router(config: ChunkerRouterConfig) -> ChunkerFactory:
    routes = {mime: CHUNKERS.create(spec) for mime, spec in config.routes.items()}
    default = None if config.default is None else CHUNKERS.create(config.default)

    def build(embedder: Embedder) -> Chunker:
        return ChunkerRouter(
            {mime: factory(embedder) for mime, factory in routes.items()},
            default=None if default is None else default(embedder),
        )

    return build


def _tokenizer(embedder: Embedder, chunker: str) -> Tokenizer:
    """The Embedder itself, if it can count its own tokens."""
    if not isinstance(embedder, Tokenizer):
        raise ConfigError(
            f"chunker {chunker!r} sizes Chunks in tokens, but embedder"
            f" {type(embedder).__name__} cannot count tokens; use a character chunker ('fixed')"
        )
    return embedder


class IndicatorNameMatcherConfig(ComponentConfig):
    """`indicators` is the connector section whose Records are the Indicators to match."""

    indicators: dict[str, Any]


def _build_indicator_names(config: IndicatorNameMatcherConfig) -> IndicatorNameMatcher:
    return IndicatorNameMatcher(CONNECTORS.create(config.indicators))


class _Neo4jSinkSection(Neo4jSinkConfig):
    """The `neo4j` sink section: its own config, plus an optional `mentions` section."""

    mentions: dict[str, Any] | None = None


def _build_neo4j(config: _Neo4jSinkSection) -> Neo4jSink:
    mentions = None if config.mentions is None else MENTION_FINDERS.create(config.mentions)
    own = Neo4jSinkConfig.model_validate(config.model_dump(exclude={"mentions"}))
    return Neo4jSink(own, mentions=mentions)


def _build_fixed(config: FixedSizeChunkerConfig) -> ChunkerFactory:
    return lambda embedder: FixedSizeChunker(config)


def _token_chunker[C: ComponentConfig](
    name: str, chunker: Callable[[C, Tokenizer], Chunker]
) -> Callable[[C], ChunkerFactory]:
    """A builder for a chunker that counts with the Embedder's tokenizer."""
    return lambda config: lambda embedder: chunker(config, _tokenizer(embedder, name))


CONNECTORS.register("files", FileConnectorConfig, FileConnector)
CONNECTORS.register("documents_reports", DocumentsReportsConnectorConfig, DocumentsReportsConnector)
CONNECTORS.register("wdi", WdiIndicatorConnectorConfig, WdiIndicatorConnector)
CONNECTORS.register("web", WebConnectorConfig, WebConnector)
EXTRACTORS.register("text", TextExtractorConfig, TextExtractor)
EXTRACTORS.register("html", HtmlExtractorConfig, HtmlExtractor)
EXTRACTORS.register("pdf", PdfExtractorConfig, PdfExtractor)
EXTRACTORS.register("pymupdf", PyMuPdfExtractorConfig, PyMuPdfExtractor)
EXTRACTORS.register("router", ExtractorRouterConfig, _build_router)
EXTRACTORS.register("fallback", FallbackExtractorConfig, _build_fallback)
EXTRACTORS.register("txturl", TxtUrlExtractorConfig, TxtUrlExtractor)
CHUNKERS.register("fixed", FixedSizeChunkerConfig, _build_fixed)
CHUNKERS.register(
    "recursive",
    RecursiveTokenChunkerConfig,
    _token_chunker("recursive", RecursiveTokenChunker),
)
CHUNKERS.register("whole", WholeRecordChunkerConfig, _token_chunker("whole", WholeRecordChunker))
CHUNKERS.register(
    "page_aware",
    PageAwareChunkerConfig,
    _token_chunker("page_aware", PageAwareChunker),
)
CHUNKERS.register("router", ChunkerRouterConfig, _build_chunker_router)
EMBEDDERS.register("fake", FakeEmbedderConfig, FakeEmbedder)
EMBEDDERS.register(
    "sentence_transformers", SentenceTransformerEmbedderConfig, SentenceTransformerEmbedder
)
EMBEDDERS.register("openai", OpenAIEmbedderConfig, OpenAIEmbedder)
EMBEDDERS.register("azure_openai", AzureOpenAIEmbedderConfig, AzureOpenAIEmbedder)
SINKS.register("memory", MemorySinkConfig, MemorySink)
SINKS.register("pgvector", PgVectorSinkConfig, PgVectorSink)
SINKS.register("neo4j", _Neo4jSinkSection, _build_neo4j)
MENTION_FINDERS.register("indicator_names", IndicatorNameMatcherConfig, _build_indicator_names)
STATE_STORES.register("memory", MemoryStateStoreConfig, MemoryStateStore)
STATE_STORES.register("sqlite", SqliteStateStoreConfig, SqliteStateStore)
STATE_STORES.register("postgres", PostgresStateStoreConfig, PostgresStateStore)
RERANKERS.register("fake", FakeRerankerConfig, FakeReranker)
RERANKERS.register("cross_encoder", CrossEncoderRerankerConfig, CrossEncoderReranker)


class _RetrievalSection(RetrievalConfig):
    """The `retrieval:` section: the Retriever's own config, plus an optional `reranker`."""

    reranker: dict[str, Any] | None = None


def _build_retriever(
    section: Mapping[str, Any] | None, embedder: Embedder, sinks: list[Sink]
) -> Retriever:
    try:
        config = _RetrievalSection.model_validate(section or {})
    except ValidationError as exc:
        raise ConfigError(f"retrieval: {exc}") from exc
    reranker = None if config.reranker is None else RERANKERS.create(config.reranker)
    retrieval = RetrievalConfig.model_validate(config.model_dump(exclude={"reranker"}))
    return Retriever(embedder=embedder, sinks=sinks, config=retrieval, reranker=reranker)


# -- the config file ----------------------------------------------------------

Spec = dict[str, Any]


class PipelineConfig(BaseModel):
    """The shape of the YAML file. Each section's own keys are checked by its component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: How many Records are processed at once. Above 1, the embedder gets the texts
    #: of concurrent Records together (BatchingEmbedder).
    concurrency: PositiveInt = 1
    sources: list[Spec] = Field(min_length=1)
    extractor: Spec
    chunker: Spec
    embedder: Spec
    sinks: list[Spec] = Field(min_length=1)
    state: Spec = Field(default_factory=lambda: {"type": "memory"})
    #: How search retrieves (the Retriever): hybrid candidate counts, the fusion
    #: constant, and an optional `reranker` section. Optional: leaving it out keeps the
    #: defaults, without reranking. Its own keys are checked by RetrievalConfig (and the
    #: reranker's by its component) when the Pipeline is built.
    retrieval: Spec | None = None
    #: How libai_server answers questions (ADR 0005). Kept here so one file configures
    #: both, but the library never reads or builds it: the server does.
    answerer: Spec | None = None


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


def build_connector(spec: Mapping[str, Any]) -> Connector:
    """The Connector one `sources:` section describes, its `${VAR}`s already resolved.

    For a run over a Source narrowed from its configured section (settings
    chosen in the UI merged into it, say): `Pipeline.run(connectors=[...])`.
    """
    return CONNECTORS.create(spec)


def connector_types() -> list[str]:
    """The `type:` names a `sources:` section may have, sorted: for a UI that adds Sources."""
    return CONNECTORS.names()


def connector_config_model(type_name: str) -> type[ComponentConfig] | None:
    """The typed config a `sources:` section of `type: type_name` is checked against.

    For a UI that offers a field per setting (`model_fields`); None for an
    unknown type.
    """
    return CONNECTORS.config_model(type_name)


def build_pipeline(config: PipelineConfig | Mapping[str, Any] | Path) -> Pipeline:
    """Build a Pipeline from a config object, a mapping, or a YAML file path."""
    if isinstance(config, Path):
        config = load_config(config)
    elif not isinstance(config, PipelineConfig):
        config = parse_config(config)
    embedder = EMBEDDERS.create(config.embedder)
    # Above concurrency 1 the Pipeline embeds through a batcher, for ingestion and
    # search alike; the chunker still counts tokens with the unwrapped embedder.
    pipeline_embedder = embedder if config.concurrency == 1 else BatchingEmbedder(embedder)
    sinks = [SINKS.create(spec) for spec in config.sinks]
    retriever = _build_retriever(config.retrieval, pipeline_embedder, sinks)
    return Pipeline(
        connectors=[CONNECTORS.create(spec) for spec in config.sources],
        extractor=EXTRACTORS.create(config.extractor),
        chunker=CHUNKERS.create(config.chunker)(embedder),
        embedder=pipeline_embedder,
        sinks=sinks,
        state=STATE_STORES.create(config.state),
        concurrency=config.concurrency,
        retriever=retriever,
    )
