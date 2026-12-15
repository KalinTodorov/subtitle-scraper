"""Retrying a run reprocesses only its Failed Records, and is safe to repeat."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from test_pipeline_changes import FlakySink, TwoSinkRun
from test_pipeline_events import folder_with_a_corrupt_file
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.core import EmbeddedChunk, Record, RecordAware, RecordKey, Stage

#: What `folder_with_two_files` writes to roads.txt.
ROADS = "Rural roads cut travel time."


async def test_retry_reprocesses_only_the_failed_records(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    failing = await Run(files(folder), state).pipeline.run()
    assert [f.key.source_id for f in failing.failed] == ["corrupt.txt"]
    assert failing.run_id is not None
    (folder / "corrupt.txt").write_text("Corrupt no more.", encoding="utf-8")
    (folder / "roads.txt").write_text("Rural roads now reach every village.", encoding="utf-8")

    retry = Run(files(folder), state)
    report = await retry.pipeline.retry(failing.run_id)

    assert (report.records, report.ingested, report.failed) == (1, 1, [])
    assert retry.extractor.extractions == 1, "the edited good file waits for the next run"
    assert report.retry_of == failing.run_id


async def test_retrying_twice_leaves_no_duplicates_in_the_sink(tmp_path: Path) -> None:
    folder, state, sink = (
        folder_with_a_corrupt_file(tmp_path),
        tmp_path / "state.db",
        tmp_path / "sink.json",
    )
    failing = await Run(files(folder), state, sink).pipeline.run()
    assert failing.run_id is not None
    (folder / "corrupt.txt").write_text("Corrupt no more.", encoding="utf-8")

    await Run(files(folder), state, sink).pipeline.retry(failing.run_id)
    again = await Run(files(folder), state, sink).pipeline.retry(failing.run_id)

    assert (again.records, again.skipped, again.ingested) == (1, 1, 0)
    hits = await Run(files(folder), state, sink).pipeline.search("corrupt no more", k=100)
    assert [hit.chunk.text for hit in hits if hit.chunk.key.source_id == "corrupt.txt"] == [
        "Corrupt no more."
    ]


async def test_a_record_one_sink_refused_is_held_once_by_each_after_a_retry(
    tmp_path: Path,
) -> None:
    folder, state, flaky = folder_with_two_files(tmp_path), tmp_path / "state.db", FlakySink()
    flaky.down = True
    failing = await TwoSinkRun(folder, state, flaky).pipeline.run()  # the first Sink took both
    assert {(f.key.source_id, f.stage) for f in failing.failed} == {
        ("rice.txt", Stage.SINK),
        ("roads.txt", Stage.SINK),
    }
    assert failing.run_id is not None

    flaky.down = False
    report = await TwoSinkRun(folder, state, flaky).pipeline.retry(failing.run_id)

    assert (report.ingested, report.failed) == (2, [])
    assert await TwoSinkRun(folder, state, flaky).texts("roads.txt") == [ROADS]


class RecordKeepingSink(FlakySink):
    """A RecordAware Sink, like a graph: it keeps each Record it is given with its Chunks."""

    def __init__(self) -> None:
        super().__init__()
        self.records: dict[RecordKey, tuple[Record | None, list[str]]] = {}

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        await super().replace(key, chunks)
        if chunks:
            self.records[key] = (None, [c.chunk.text for c in chunks])
        else:
            self.records.pop(key, None)

    async def replace_record(self, record: Record, chunks: Sequence[EmbeddedChunk]) -> None:
        await super().replace(record.key, chunks)
        self.records[record.key] = (record, [c.chunk.text for c in chunks])

    def held(self, source_id: str) -> tuple[bool, list[str]]:
        """Whether this Sink was given the Record itself, and the texts of its Chunks."""
        ((record, texts),) = (v for k, v in self.records.items() if k.source_id == source_id)
        return record is not None, texts


async def test_a_record_aware_sink_is_given_the_record_and_a_retry_fills_it(
    tmp_path: Path,
) -> None:
    folder, state, graph = (
        folder_with_two_files(tmp_path),
        tmp_path / "state.db",
        RecordKeepingSink(),
    )
    assert isinstance(graph, RecordAware)
    graph.down = True
    failing = await TwoSinkRun(folder, state, graph).pipeline.run()
    assert len(failing.failed) == 2
    assert failing.run_id is not None

    graph.down = False
    report = await TwoSinkRun(folder, state, graph).pipeline.retry(failing.run_id)

    assert (report.ingested, report.failed) == (2, [])
    assert graph.held("roads.txt") == (True, [ROADS])
    assert await TwoSinkRun(folder, state, graph).texts("roads.txt") == [ROADS]


async def test_a_record_gone_from_its_source_leaves_a_record_aware_sink(tmp_path: Path) -> None:
    folder, state, graph = (
        folder_with_two_files(tmp_path),
        tmp_path / "state.db",
        RecordKeepingSink(),
    )
    await TwoSinkRun(folder, state, graph).pipeline.run()
    (folder / "roads.txt").unlink()

    report = await TwoSinkRun(folder, state, graph).pipeline.run()

    assert report.removed == 1
    assert [key.source_id for key in graph.records] == ["rice.txt"]


async def test_a_failed_record_gone_from_its_source_is_removed_and_no_other(
    tmp_path: Path,
) -> None:
    folder, state, flaky = folder_with_two_files(tmp_path), tmp_path / "state.db", FlakySink()
    await TwoSinkRun(folder, state, flaky).pipeline.run()
    (folder / "rice.txt").write_text("Boro rice harvest fell.", encoding="utf-8")
    flaky.down = True
    failing = await TwoSinkRun(folder, state, flaky).pipeline.run()
    assert [f.key.source_id for f in failing.failed] == ["rice.txt"]
    assert failing.run_id is not None
    (folder / "rice.txt").unlink()
    (folder / "roads.txt").unlink()

    flaky.down = False
    report = await TwoSinkRun(folder, state, flaky).pipeline.retry(failing.run_id)

    assert (report.records, report.removed) == (0, 1)
    run = TwoSinkRun(folder, state, flaky)
    assert await run.texts("rice.txt") == []
    assert await run.texts("roads.txt") == [ROADS], "the next full run removes it, not a retry"


async def test_retrying_a_run_that_was_never_kept_is_an_error(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"

    with pytest.raises(ValueError, match="no-such-run"):
        await Run(files(folder), state).pipeline.retry("no-such-run")
