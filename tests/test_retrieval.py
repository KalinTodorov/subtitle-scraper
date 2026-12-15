"""The Retriever: a query becomes ranked SearchHits, apart from the Pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest
from test_filtered_search import Catalog

from libai import ConfigError, build_pipeline
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.core import (
    Chunk,
    EmbeddedChunk,
    EmbedderMismatchError,
    FilterFields,
    Position,
    RecordKey,
    SearchFilters,
    SearchHit,
)
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.retrieval import Retriever, SearchUnavailableError
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

TEXTS = {"roads": "Rural roads cut travel time.", "rice": "Boro rice harvest rose."}

FIXTURES = Path(__file__).parent / "fixtures" / "docs"


def search_config(index_path: Path) -> dict[str, object]:
    return {
        "sources": [{"type": "files", "name": "fixtures", "path": str(FIXTURES)}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 120, "overlap": 20},
        "embedder": {"type": "fake", "dimensions": 512},
        "sinks": [{"type": "memory", "path": str(index_path)}],
        "state": {"type": "memory"},
    }


async def fill(
    sink: MemorySink,
    embedder: FakeEmbedder,
    texts: dict[str, str],
    filters: dict[str, FilterFields] | None = None,
) -> None:
    """Write one Chunk per source id, embedded by `embedder`, into an open Sink."""
    for source_id, text in texts.items():
        [vector] = await embedder.embed_documents([text])
        chunk = Chunk(
            key=RecordKey(source="docs", source_id=source_id),
            ordinal=0,
            text=text,
            position=Position(start=0, end=len(text)),
            filters=(filters or {}).get(source_id, FilterFields()),
        )
        await sink.replace(
            chunk.key,
            [EmbeddedChunk(chunk=chunk, vector=tuple(vector), embedder=embedder.identity)],
        )


def write_snapshot(path: Path, texts: dict[str, str]) -> None:
    """Ingest `texts` into a path-backed Sink in its own loop, as a separate process would."""

    async def go() -> None:
        embedder = FakeEmbedder(FakeEmbedderConfig())
        sink = MemorySink(MemorySinkConfig(path=path))
        async with embedder, sink:
            await fill(sink, embedder, texts)

    asyncio.run(go())


class StoreOnly:
    """A Sink that only stores, as a graph does: the Retriever cannot search it."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        pass


async def test_a_query_ranks_the_chunk_that_shares_its_words_first() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        hits = await retriever.search("rural roads", k=5)

    assert [hit.chunk.key.source_id for hit in hits] == ["roads", "rice"]
    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert hits[0].score >= hits[1].score


def test_search_sync_opens_the_components_and_reads_a_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    write_snapshot(path, TEXTS)
    retriever = Retriever(
        embedder=FakeEmbedder(FakeEmbedderConfig()),
        sinks=[MemorySink(MemorySinkConfig(path=path))],
    )

    hits = retriever.search_sync("rural roads", k=5)

    assert hits[0].chunk.key.source_id == "roads", "the snapshot was loaded on open"


async def test_filters_narrow_the_hits_and_k_limits_them() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(
            sink,
            embedder,
            {"kenya": "Rural roads in Kenya.", "peru": "Rural roads in Peru."},
            filters={
                "kenya": FilterFields(country="Kenya"),
                "peru": FilterFields(country="Peru"),
            },
        )
        retriever = Retriever(embedder=embedder, sinks=[sink])

        both = await retriever.search("rural roads", k=5)
        kenya = await retriever.search(
            "rural roads", k=5, filters=SearchFilters(countries=["Kenya"])
        )
        top = await retriever.search("rural roads", k=1)

    assert {hit.chunk.key.source_id for hit in both} == {"kenya", "peru"}
    assert [hit.chunk.key.source_id for hit in kenya] == ["kenya"]
    assert len(top) == 1


async def test_no_searchable_sink_says_it_cannot_search() -> None:
    retriever = Retriever(embedder=FakeEmbedder(FakeEmbedderConfig()), sinks=[StoreOnly()])

    with pytest.raises(SearchUnavailableError, match="cannot search"):
        await retriever.search("rural roads")


async def test_an_index_bound_to_another_embedder_refuses_the_query() -> None:
    sink = MemorySink(MemorySinkConfig())
    writer = FakeEmbedder(FakeEmbedderConfig(dimensions=256))
    async with writer, sink:
        await fill(sink, writer, TEXTS)
        retriever = Retriever(
            embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)), sinks=[sink]
        )

        with pytest.raises(EmbedderMismatchError, match="256 dimensions"):
            await retriever.search("rural roads")


async def test_pipeline_search_answers_through_its_injected_retriever() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    index = MemorySink(MemorySinkConfig())
    async with embedder, index:
        await fill(index, embedder, {"zebra": "A zebra crosses the plain."})
        pipeline = Pipeline(
            connectors=[Catalog()],
            extractor=TextExtractor(TextExtractorConfig()),
            chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
            embedder=FakeEmbedder(FakeEmbedderConfig()),
            sinks=[MemorySink(MemorySinkConfig())],  # empty: the Retriever's index has the zebra
            state=MemoryStateStore(MemoryStateStoreConfig()),
            retriever=Retriever(embedder=embedder, sinks=[index]),
        )
        async with pipeline:
            hits = await pipeline.search("zebra plain", k=5)

    assert [hit.chunk.key.source_id for hit in hits] == ["zebra"]


def test_the_factory_wires_a_retriever_from_the_retrieval_section(tmp_path: Path) -> None:
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": {}})

    assert isinstance(pipeline.retriever, Retriever)
    assert pipeline.retriever.embedder is pipeline.embedder
    assert pipeline.retriever.sinks == pipeline.sinks

    pipeline.run_sync()
    hits = pipeline.search_sync("boro rice harvest", k=1)
    assert hits[0].chunk.key.source_id == "rice.txt"


def test_leaving_out_the_retrieval_section_keeps_semantic_search(tmp_path: Path) -> None:
    pipeline = build_pipeline(search_config(tmp_path / "index.json"))

    assert isinstance(pipeline.retriever, Retriever)

    pipeline.run_sync()
    hits = pipeline.search_sync("boro rice harvest", k=1)
    assert hits[0].chunk.key.source_id == "rice.txt"


def test_an_unknown_retrieval_setting_is_rejected(tmp_path: Path) -> None:
    config = {**search_config(tmp_path / "index.json"), "retrieval": {"mod": "hybrid"}}

    with pytest.raises(ConfigError, match="retrieval"):
        build_pipeline(config)
