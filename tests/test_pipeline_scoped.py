"""A run over only some Sources, or over a Source narrowed by a filter, as the UI starts one."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import Connector
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig


async def test_a_narrowed_source_ingests_what_it_yields_and_removes_nothing(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "rice.txt").write_text("Boro rice harvest fell.", encoding="utf-8")

    pipeline = Run(files(folder), state).pipeline
    only_rice = FileConnector(FileConnectorConfig(path=folder, pattern="rice.txt"))
    report = await pipeline.run(connectors=[only_rice])

    assert (report.records, report.ingested, report.removed) == (1, 1, 0)
    assert report.narrowed == ["files"], "the run says it was narrowed"
    assert sorted(k.source_id for k in await pipeline.record_keys()) == ["rice.txt", "roads.txt"]


def two_sources(root: Path) -> tuple[Pipeline, Connector, Connector]:
    """A Pipeline over two folders, the Sources `a` and `b`, one file each."""
    connectors: list[Connector] = []
    for name in ("a", "b"):
        folder = root / name
        folder.mkdir()
        (folder / f"{name}.txt").write_text(f"Notes from folder {name}.", encoding="utf-8")
        connectors.append(FileConnector(FileConnectorConfig(name=name, path=folder)))
    pipeline = Pipeline(
        connectors=connectors,
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=50, overlap=0)),
        embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)),
        sinks=[MemorySink(MemorySinkConfig())],
        state=SqliteStateStore(SqliteStateStoreConfig(path=root / "state.db")),
    )
    return pipeline, connectors[0], connectors[1]


async def test_a_run_of_one_source_leaves_the_other_alone(tmp_path: Path) -> None:
    pipeline, _, b = two_sources(tmp_path)

    report = await pipeline.run(connectors=[b])

    assert [k.source for k in await pipeline.record_keys()] == ["b"]
    assert (report.sources, report.narrowed) == (["b"], []), "b ran in full"


async def test_a_full_run_names_no_sources(tmp_path: Path) -> None:
    pipeline, _, _ = two_sources(tmp_path)

    report = await pipeline.run()

    assert (report.sources, report.narrowed, report.records) == (None, [], 2)


async def test_a_connector_for_a_source_the_pipeline_lacks_is_refused(tmp_path: Path) -> None:
    pipeline, a, _ = two_sources(tmp_path)
    stranger = FileConnector(FileConnectorConfig(name="c", path=tmp_path / "a"))

    with pytest.raises(ValueError, match="'c'"):
        await pipeline.run(connectors=[stranger])
    with pytest.raises(ValueError, match="twice"):
        await pipeline.run(connectors=[a, a])
    assert await pipeline.runs() == [], "refused before the run started"
