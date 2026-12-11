"""An Ingestion Run reacts to how a Record changed: not at all, in its Content, or gone."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.core import Connector, ConnectorError, EmbeddedChunk, Record, RecordKey, SinkError, Stage
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig


def touch(path: Path) -> None:
    """Give a file a new modification time without changing what it holds."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


async def test_touching_a_file_does_not_re_embed_it(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    touch(folder / "roads.txt")

    second = Run(files(folder), state)
    summary = await second.pipeline.run()

    assert (summary.records, summary.skipped, summary.same_content) == (2, 1, 1)
    assert summary.ingested == 0
    assert second.embedder.embedded == 0, "unchanged Content must not be chunked or embedded"

    third = await Run(files(folder), state).pipeline.run()
    assert third.skipped == 2, "the touched file's new Fingerprint must have been stored"


async def test_editing_a_file_replaces_its_chunks(tmp_path: Path) -> None:
    folder, state, sink = (
        folder_with_two_files(tmp_path),
        tmp_path / "state.db",
        tmp_path / "sink.json",
    )
    roads = folder / "roads.txt"
    roads.write_text("Rural roads cut travel time. " * 4, encoding="utf-8")  # several Chunks
    await Run(files(folder), state, sink).pipeline.run()
    roads.write_text("Rural roads now reach every village.", encoding="utf-8")

    summary = await Run(files(folder), state, sink).pipeline.run()
    assert (summary.ingested, summary.chunks) == (1, 1)

    hits = await Run(files(folder), state, sink).pipeline.search("rural roads", k=100)
    texts = [hit.chunk.text for hit in hits if hit.chunk.key.source_id == "roads.txt"]
    assert texts == ["Rural roads now reach every village."], "no stale text, no duplicates"


async def source_ids_in_sink(run: Run) -> set[str]:
    """The source id of every Chunk the Run's Sink holds."""
    hits = await run.pipeline.search("rural roads boro rice harvest", k=100)
    return {hit.chunk.key.source_id for hit in hits}


async def test_a_file_deleted_from_the_source_is_removed(tmp_path: Path) -> None:
    folder, state, sink = (
        folder_with_two_files(tmp_path),
        tmp_path / "state.db",
        tmp_path / "sink.json",
    )
    await Run(files(folder), state, sink).pipeline.run()
    (folder / "rice.txt").unlink()

    summary = await Run(files(folder), state, sink).pipeline.run()

    assert (summary.records, summary.removed) == (1, 1)
    assert await source_ids_in_sink(Run(files(folder), state, sink)) == {"roads.txt"}
    again = await Run(files(folder), state, sink).pipeline.run()
    assert again.removed == 0, "a removed Record is forgotten by the StateStore too"


class BrokenConnector:
    """Yields the first Record of a folder, then fails as an unreachable API would."""

    def __init__(self, inner: Connector) -> None:
        self.inner = inner

    @property
    def source(self) -> str:
        return self.inner.source

    async def fetch(self) -> AsyncIterator[Record]:
        async for record in self.inner.fetch():
            yield record
            raise ConnectionError("Source went away")

    async def load(self, record: Record) -> bytes:
        return await self.inner.load(record)


async def test_a_fetch_that_fails_removes_nothing(tmp_path: Path) -> None:
    folder, state, sink = (
        folder_with_two_files(tmp_path),
        tmp_path / "state.db",
        tmp_path / "sink.json",
    )
    await Run(files(folder), state, sink).pipeline.run()

    with pytest.raises(ConnectorError) as raised:
        await Run(BrokenConnector(files(folder)), state, sink).pipeline.run()

    assert isinstance(raised.value.__cause__, ConnectionError)

    assert await source_ids_in_sink(Run(files(folder), state, sink)) == {"rice.txt", "roads.txt"}


class FlakySink:
    """A Sink that fails every write while `down` is set."""

    def __init__(self) -> None:
        self.down = False

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if self.down:
            raise ConnectionError("Sink went away")


class TwoSinkRun:
    """An Ingestion Run writing to a searchable Sink first, then a flaky one."""

    def __init__(self, folder: Path, state: Path, flaky: FlakySink) -> None:
        self.searchable = MemorySink(MemorySinkConfig(path=state.parent / "sink.json"))
        self.pipeline = Pipeline(
            connectors=[files(folder)],
            extractor=TextExtractor(TextExtractorConfig()),
            chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=50, overlap=0)),
            embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)),
            sinks=[self.searchable, flaky],
            state=SqliteStateStore(SqliteStateStoreConfig(path=state)),
        )

    async def texts(self, source_id: str) -> list[str]:
        hits = await self.pipeline.search("rural roads village boro rice", k=100)
        return [hit.chunk.text for hit in hits if hit.chunk.key.source_id == source_id]


async def test_a_record_a_sink_failed_on_is_written_again_even_if_reverted(
    tmp_path: Path,
) -> None:
    folder, state, flaky = folder_with_two_files(tmp_path), tmp_path / "state.db", FlakySink()
    roads = folder / "roads.txt"
    original = roads.read_text(encoding="utf-8")
    await TwoSinkRun(folder, state, flaky).pipeline.run()

    roads.write_text("Rural roads now reach every village.", encoding="utf-8")
    flaky.down = True
    failing = await TwoSinkRun(folder, state, flaky).pipeline.run()  # the first Sink took it
    assert [(f.key.source_id, f.stage) for f in failing.failed] == [("roads.txt", Stage.SINK)]

    roads.write_text(original, encoding="utf-8")
    flaky.down = False
    summary = await TwoSinkRun(folder, state, flaky).pipeline.run()

    assert summary.same_content == 0, "the Sinks may disagree, so the Record is written again"
    assert await TwoSinkRun(folder, state, flaky).texts("roads.txt") == [original]


async def test_a_new_record_a_sink_failed_on_is_removed_once_deleted(tmp_path: Path) -> None:
    folder, state, flaky = folder_with_two_files(tmp_path), tmp_path / "state.db", FlakySink()
    flaky.down = True
    with pytest.raises(SinkError):  # the first Sink takes one file, then the run stops
        await TwoSinkRun(folder, state, flaky).pipeline.run(fail_fast=True)
    for path in folder.iterdir():
        path.unlink()

    flaky.down = False
    await TwoSinkRun(folder, state, flaky).pipeline.run()

    assert await TwoSinkRun(folder, state, flaky).texts("rice.txt") == []
