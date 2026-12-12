"""Chunkers from YAML: token chunkers count with the configured Embedder's tokenizer."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from libai.config import EMBEDDERS, ConfigError, build_pipeline
from libai.core import ComponentConfig, Content, EmbedderIdentity, Position, Section
from libai.testing.contracts import make_record


def config(chunker: dict[str, Any], embedder: str = "fake") -> dict[str, Any]:
    return {
        "sources": [{"type": "files", "path": "."}],
        "extractor": {"type": "text"},
        "chunker": chunker,
        "embedder": {"type": embedder},
        "sinks": [{"type": "memory"}],
    }


def content_of(text: str) -> Content:
    return Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))


async def chunk_texts(chunker: dict[str, Any], text: str, mime_type: str) -> list[str]:
    pipeline = build_pipeline(config(chunker))
    record = make_record("doc").model_copy(update={"mime_type": mime_type})
    return [c.text for c in await pipeline.chunker.chunk(record, content_of(text))]


async def test_recursive_chunker_counts_the_fake_embedders_word_tokens() -> None:
    chunker = {"type": "recursive", "max_tokens": 3}

    texts = await chunk_texts(chunker, "one two three four five", "text/plain")

    assert texts == ["one two three", "four five"]


async def test_the_router_picks_a_chunker_by_mime_type_with_a_default() -> None:
    chunker = {
        "type": "router",
        "routes": {"text/csv": {"type": "whole", "max_tokens": 50}},
        "default": {"type": "recursive", "max_tokens": 2},
    }
    text = "alpha beta gamma"

    assert await chunk_texts(chunker, text, "text/csv") == ["alpha beta gamma"]
    assert await chunk_texts(chunker, text, "text/plain") == ["alpha beta", "gamma"]


async def test_a_router_sends_pdfs_to_the_page_aware_chunker() -> None:
    chunker = {
        "type": "router",
        "routes": {"application/pdf": {"type": "page_aware", "max_tokens": 10}},
        "default": {"type": "recursive", "max_tokens": 10},
    }
    pipeline = build_pipeline(config(chunker))
    record = make_record("report.pdf").model_copy(update={"mime_type": "application/pdf"})
    pages = Content(
        sections=(
            Section(text="Roads were", position=Position(start=0, end=10, page=1)),
            Section(text="rebuilt.", position=Position(start=10, end=18, page=2)),
        )
    )

    chunks = await pipeline.chunker.chunk(record, pages)

    assert [(c.text, c.position.page, c.position.page_end) for c in chunks] == [
        ("Roads were\nrebuilt.", 1, 2)
    ]


def test_overlap_must_be_smaller_than_max_tokens() -> None:
    with pytest.raises(ConfigError, match="overlap"):
        build_pipeline(config({"type": "recursive", "max_tokens": 4, "overlap": 4}))


def test_a_router_needs_at_least_one_route() -> None:
    with pytest.raises(ConfigError, match="routes"):
        build_pipeline(config({"type": "router", "routes": {}}))


class SilentConfig(ComponentConfig):
    pass


class SilentEmbedder:
    """An Embedder that cannot count its tokens."""

    def __init__(self, config: SilentConfig) -> None:
        self.config = config

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(provider="test", model="silent", dimensions=1)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0] for _ in texts]

    async def embed_query(self, text: str) -> Sequence[float]:
        return [1.0]


@pytest.fixture
def silent_embedder() -> Iterator[str]:
    EMBEDDERS.register("silent", SilentConfig, SilentEmbedder)
    yield "silent"
    EMBEDDERS.unregister("silent")


def test_a_token_chunker_needs_an_embedder_that_counts_tokens(silent_embedder: str) -> None:
    nested = {"type": "router", "routes": {"text/plain": {"type": "whole"}}}

    with pytest.raises(ConfigError, match="cannot count tokens"):
        build_pipeline(config(nested, embedder=silent_embedder))


def test_a_character_chunker_works_with_any_embedder(silent_embedder: str) -> None:
    build_pipeline(config({"type": "fixed", "size": 100}, embedder=silent_embedder))
