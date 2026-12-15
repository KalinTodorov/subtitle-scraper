"""A Record's neighbourhood, through the Pipeline, from whichever Sink is a graph."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from test_pipeline_skip import files, folder_with_two_files

from libai import GraphLink, GraphNode, GraphUnavailableError, Neighbourhood, Pipeline, RecordKey
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.core import EmbeddedChunk
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

ROADS = RecordKey(source="files", source_id="roads.txt")


class TinyGraph:
    """A graph Sink that links every Record it holds to Kenya."""

    def __init__(self) -> None:
        self.held: set[RecordKey] = set()

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if chunks:
            self.held.add(key)
        else:
            self.held.discard(key)

    async def neighbourhood(self, key: RecordKey) -> Neighbourhood | None:
        if key not in self.held:
            return None
        record = GraphNode(kind="Record", name=str(key), key=key)
        kenya = GraphNode(kind="Country", name="Kenya")
        link = GraphLink(source=record.id, relationship="ABOUT", target=kenya.id)
        return Neighbourhood(key=key, nodes=(record, kenya), links=(link,))


def pipeline(folder: Path, *sinks: object) -> Pipeline:
    return Pipeline(
        connectors=[files(folder)],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=50, overlap=0)),
        embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=8)),
        sinks=[*sinks],  # type: ignore[list-item]
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )


async def test_the_neighbourhood_comes_from_the_graph_sink(tmp_path: Path) -> None:
    graph = TinyGraph()
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()), graph)
    await built.run()

    found = await built.neighbourhood(ROADS)

    assert found is not None
    assert [(n.kind, n.name) for n in found.nodes] == [
        ("Record", "files:roads.txt"),
        ("Country", "Kenya"),
    ]
    assert await built.neighbourhood(RecordKey(source="files", source_id="nope.txt")) is None


async def test_a_pipeline_without_a_graph_sink_cannot_show_a_neighbourhood(tmp_path: Path) -> None:
    built = pipeline(folder_with_two_files(tmp_path), MemorySink(MemorySinkConfig()))

    with pytest.raises(GraphUnavailableError):
        await built.neighbourhood(ROADS)
