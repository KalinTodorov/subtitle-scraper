"""An Ingestion Run skips a Record whose Fingerprint matches the StateStore, before loading it."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import Connector, Content, Record
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig


class CountingConnector:
    """Wraps a Connector and counts how many payloads it loads."""

    def __init__(self, inner: Connector) -> None:
        self.inner = inner
        self.loads = 0

    def fetch(self) -> AsyncIterator[Record]:
        return self.inner.fetch()

    async def load(self, record: Record) -> bytes:
        self.loads += 1
        return await self.inner.load(record)


class CountingExtractor:
    """A text Extractor that counts how many Records it extracts."""

    def __init__(self) -> None:
        self.inner = TextExtractor(TextExtractorConfig())
        self.extractions = 0

    async def extract(self, record: Record, payload: bytes) -> Content:
        self.extractions += 1
        return await self.inner.extract(record, payload)


class Run:
    """One Ingestion Run from `connector`, with fresh components as a new process would have."""

    def __init__(self, connector: Connector, state_path: Path) -> None:
        self.connector = CountingConnector(connector)
        self.extractor = CountingExtractor()
        self.pipeline = Pipeline(
            connectors=[self.connector],
            extractor=self.extractor,
            chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=50, overlap=0)),
            embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)),
            sinks=[MemorySink(MemorySinkConfig())],
            state=SqliteStateStore(SqliteStateStoreConfig(path=state_path)),
        )


def folder_with_two_files(root: Path) -> Path:
    folder = root / "docs"
    folder.mkdir()
    (folder / "roads.txt").write_text("Rural roads cut travel time.", encoding="utf-8")
    (folder / "rice.txt").write_text("Boro rice harvest rose.", encoding="utf-8")
    return folder


def files(folder: Path) -> Connector:
    return FileConnector(FileConnectorConfig(path=folder))


async def test_second_run_over_unchanged_folder_skips_every_record(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()

    second = Run(files(folder), state)
    summary = await second.pipeline.run()

    assert (summary.records, summary.skipped, summary.chunks) == (2, 2, 0)
    assert second.connector.loads == 0
    assert second.extractor.extractions == 0


async def test_a_changed_file_is_ingested_again_and_the_rest_skipped(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "roads.txt").write_text("Rural roads now reach every village.", encoding="utf-8")

    second = Run(files(folder), state)
    summary = await second.pipeline.run()

    assert (summary.records, summary.skipped) == (2, 1)
    assert second.extractor.extractions == 1

    third = await Run(files(folder), state).pipeline.run()
    assert third.skipped == 2, "the edited file's new Fingerprint must have been stored"


class NoFingerprintConnector:
    """A Connector whose Source cannot tell whether a Record changed."""

    def __init__(self, folder: Path) -> None:
        self.files = FileConnector(FileConnectorConfig(path=folder))

    async def fetch(self) -> AsyncIterator[Record]:
        async for record in self.files.fetch():
            yield record.model_copy(update={"fingerprint": None})

    async def load(self, record: Record) -> bytes:
        return await self.files.load(record)


async def test_records_without_a_fingerprint_are_never_skipped(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(NoFingerprintConnector(folder), state).pipeline.run()

    second = Run(NoFingerprintConnector(folder), state)
    summary = await second.pipeline.run()

    assert summary.skipped == 0
    assert second.extractor.extractions == 2
