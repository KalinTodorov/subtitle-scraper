"""Retrying a run reprocesses only its Failed Records, and is safe to repeat."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_pipeline_changes import FlakySink, TwoSinkRun
from test_pipeline_skip import Run, files, folder_with_two_files

from libai.core import Stage

GOOD = "Rural roads cut travel time."


def folder_with_a_corrupt_file(root: Path) -> Path:
    """Two good files and one that is not valid UTF-8, so its extraction fails."""
    folder = root / "docs"
    folder.mkdir()
    (folder / "corrupt.txt").write_bytes(b"\xff\xfe\xfa not utf-8")
    (folder / "rice.txt").write_text("Boro rice harvest rose.", encoding="utf-8")
    (folder / "roads.txt").write_text(GOOD, encoding="utf-8")
    return folder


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
    assert await TwoSinkRun(folder, state, flaky).texts("roads.txt") == [GOOD]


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
    assert await run.texts("roads.txt") == [GOOD], "the next full run removes it, not a retry"


async def test_retrying_a_run_that_was_never_kept_is_an_error(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"

    with pytest.raises(ValueError, match="no-such-run"):
        await Run(files(folder), state).pipeline.retry("no-such-run")
