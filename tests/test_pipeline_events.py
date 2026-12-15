"""An Ingestion Run reports what it does as events, and a broken Record does not stop it."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.core import (
    ChunksIndexed,
    ExtractionError,
    PipelineEvent,
    RecordFailed,
    RunFinished,
    RunStarted,
    Stage,
    StageStarted,
)


class Recorder:
    """An observer that keeps every event it is sent."""

    def __init__(self) -> None:
        self.events: list[PipelineEvent] = []

    async def notify(self, event: PipelineEvent) -> None:
        self.events.append(event)


def folder_with_a_corrupt_file(root: Path) -> Path:
    folder = folder_with_two_files(root)
    (folder / "corrupt.txt").write_bytes(b"\xff\xfe\xfa not utf-8")
    return folder


async def test_a_corrupt_file_becomes_a_failed_record_and_the_rest_succeed(
    tmp_path: Path,
) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    recorder = Recorder()

    report = await Run(files(folder), tmp_path / "state.db").pipeline.run(observers=[recorder])

    assert (report.records, report.ingested) == (3, 2)
    [failed] = report.failed
    assert failed.key.source_id == "corrupt.txt"
    assert failed.stage is Stage.EXTRACTION
    assert "utf-8" in failed.reason

    events = recorder.events
    assert isinstance(events[0], RunStarted)
    assert isinstance(events[-1], RunFinished) and events[-1].aborted is None
    assert {e.key.source_id for e in events if isinstance(e, ChunksIndexed)} == {
        "rice.txt",
        "roads.txt",
    }
    assert [e for e in events if isinstance(e, RecordFailed)] == [failed]
    assert {e.run_id for e in events} == {report.run_id}


async def test_fail_fast_stops_the_run_at_the_first_failed_record(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)  # corrupt.txt is fetched first
    run, recorder = Run(files(folder), tmp_path / "state.db"), Recorder()

    with pytest.raises(ExtractionError) as raised:
        await run.pipeline.run(observers=[recorder], fail_fast=True)

    assert isinstance(raised.value.__cause__, UnicodeDecodeError)
    assert run.embedder.embedded == 0, "no Record after the failed one is processed"
    *_, failed, finished = recorder.events
    assert isinstance(failed, RecordFailed) and failed.key.source_id == "corrupt.txt"
    assert isinstance(finished, RunFinished)
    assert finished.aborted is not None and "utf-8" in finished.aborted


async def test_runs_and_their_failed_records_are_kept_in_the_state_store(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    first = await Run(files(folder), state).pipeline.run()
    (folder / "corrupt.txt").unlink()
    second = await Run(files(folder), state).pipeline.run()

    reports = await Run(files(folder), state).pipeline.runs()  # as a later process sees them

    assert [r.run_id for r in reports] == [first.run_id, second.run_id]
    kept_first, kept_second = reports
    assert kept_first.finished and kept_first.aborted is None
    assert (kept_first.records, kept_first.ingested) == (3, 2)
    assert [(f.key.source_id, f.stage) for f in kept_first.failed] == [
        ("corrupt.txt", Stage.EXTRACTION)
    ]
    assert (kept_second.records, kept_second.skipped, kept_second.failed) == (2, 2, [])


class BrokenObserver:
    """An observer that fails on the first Record indexed, and on every event after it."""

    def __init__(self) -> None:
        self.broken = False

    async def notify(self, event: PipelineEvent) -> None:
        if self.broken or isinstance(event, ChunksIndexed):
            self.broken = True
            raise RuntimeError("display went away")


async def test_an_observer_that_fails_stops_the_run_but_the_run_is_still_finished(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    recorder = Recorder()

    with pytest.raises(RuntimeError, match="display went away"):
        await Run(files(folder), state).pipeline.run(observers=[BrokenObserver(), recorder])

    finished = recorder.events[-1]
    assert isinstance(finished, RunFinished) and finished.aborted is not None
    [kept] = await Run(files(folder), state).pipeline.runs()
    assert kept.finished and kept.aborted == "RuntimeError: display went away"


async def test_the_events_of_a_kept_run_can_be_listed(tmp_path: Path) -> None:
    folder, state, recorder = (
        folder_with_a_corrupt_file(tmp_path),
        tmp_path / "state.db",
        Recorder(),
    )
    report = await Run(files(folder), state).pipeline.run(observers=[recorder])
    assert report.run_id is not None

    events = await Run(files(folder), state).pipeline.events(report.run_id)

    assert list(events) == recorder.events


async def test_each_record_reports_the_stages_it_enters_before_its_outcome(
    tmp_path: Path,
) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    recorder = Recorder()

    await Run(files(folder), tmp_path / "state.db").pipeline.run(observers=[recorder])

    def story(source_id: str) -> list[str]:
        return [
            f"{type(e).__name__}:{getattr(e, 'stage', '')}"
            for e in recorder.events
            if getattr(e, "key", None) is not None and e.key.source_id == source_id  # type: ignore[union-attr]
        ]

    assert story("rice.txt") == [
        "StageStarted:connector",
        "StageStarted:extraction",
        "StageStarted:chunking",
        "StageStarted:embedding",
        "StageStarted:sink",
        "ChunksIndexed:",
    ]
    assert story("corrupt.txt") == [
        "StageStarted:connector",
        "StageStarted:extraction",
        "RecordFailed:extraction",
    ]


async def test_a_skipped_record_enters_no_stage(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    recorder = Recorder()

    await Run(files(folder), state).pipeline.run(observers=[recorder])

    assert not [e for e in recorder.events if isinstance(e, StageStarted)]
