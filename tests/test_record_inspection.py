"""Inspecting one Record: its metadata, its Content, where it is cut, and which Sinks hold it."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from test_pipeline_skip import Run, files, folder_with_two_files

from libai import RecordKey
from libai.core import Chunk, EmbeddedChunk

ROADS = RecordKey(source="files", source_id="roads.txt")


async def test_an_ingested_record_shows_its_metadata_content_chunks_and_sinks(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state, sink_path=tmp_path / "index.json").pipeline.run()

    pipeline = Run(files(folder), state, sink_path=tmp_path / "index.json").pipeline
    inspection = await pipeline.inspect(ROADS)

    assert inspection is not None
    assert inspection.record is not None
    assert inspection.record.metadata["size"] == len("Rural roads cut travel time.")
    assert inspection.content is not None
    [section] = inspection.content.sections
    assert section.text == "Rural roads cut travel time."
    assert (section.position.start, section.position.end) == (0, 28)
    assert [c.text for c in inspection.chunks] == ["Rural roads cut travel time."]
    assert inspection.content_changed is False
    assert inspection.problem is None
    [memory] = inspection.sinks
    assert memory.sink == "MemorySink"
    assert memory.chunks == inspection.chunks


async def test_a_record_the_state_store_does_not_know_is_none(tmp_path: Path) -> None:
    folder = folder_with_two_files(tmp_path)
    pipeline = Run(files(folder), tmp_path / "state.db").pipeline
    assert await pipeline.inspect(RecordKey(source="files", source_id="nope.txt")) is None


async def test_content_edited_since_ingestion_is_shown_as_it_is_now(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "roads.txt").write_text("Rural roads now reach every village.", encoding="utf-8")

    inspection = await Run(files(folder), state).pipeline.inspect(ROADS)

    assert inspection is not None and inspection.content_changed is True
    assert [c.text for c in inspection.chunks] == ["Rural roads now reach every village."]


async def test_a_record_that_cannot_be_loaded_says_why_and_keeps_the_rest(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state, sink_path=tmp_path / "index.json").pipeline.run()
    (folder / "roads.txt").unlink()

    pipeline = Run(files(folder), state, sink_path=tmp_path / "index.json").pipeline
    inspection = await pipeline.inspect(ROADS)

    assert inspection is not None and inspection.record is not None
    assert inspection.content is None and inspection.content_changed is None
    assert inspection.problem is not None and "connector failed" in inspection.problem
    [memory] = inspection.sinks
    assert memory.chunks is not None and len(memory.chunks) == 1, "the Sink still holds it"


class BlindSink:
    """A Sink that cannot say what it holds."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        pass


async def test_a_sink_that_cannot_list_its_chunks_says_so(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    run = Run(files(folder), state)
    run.pipeline.sinks = (*run.pipeline.sinks, BlindSink())
    await run.pipeline.run()

    inspection = await run.pipeline.inspect(ROADS)

    assert inspection is not None
    memory, blind = inspection.sinks
    assert memory.chunks == inspection.chunks
    assert (blind.sink, blind.chunks) == ("BlindSink", None)


async def test_state_kept_before_records_were_kept_gets_its_record_on_the_next_run(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    with closing(sqlite3.connect(state)) as db:  # as a database from before ADR 0013 would be
        db.execute("UPDATE record_state SET record = NULL")
        db.commit()

    before = await Run(files(folder), state).pipeline.inspect(ROADS)
    assert before is not None and before.record is None
    assert before.problem is not None and "next Ingestion Run" in before.problem

    rerun = Run(files(folder), state)
    report = await rerun.pipeline.run()
    assert report.skipped == 2 and rerun.connector.loads == 0, "still skipped unloaded"

    after = await Run(files(folder), state).pipeline.inspect(ROADS)
    assert after is not None and after.record is not None and after.problem is None


async def test_record_keys_lists_every_record_the_state_store_knows(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()

    keys = await Run(files(folder), state).pipeline.record_keys()

    assert [key.source_id for key in keys] == ["rice.txt", "roads.txt"]


async def test_record_states_hold_each_record_as_last_fetched(tmp_path: Path) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()

    states = await Run(files(folder), state).pipeline.record_states()

    assert [s.key.source_id for s in states] == ["rice.txt", "roads.txt"]
    assert all(s.record is not None and "size" in s.record.metadata for s in states)


class BrokenSink(BlindSink):
    """A Sink whose store is down when asked what it holds."""

    async def chunks(self, key: RecordKey) -> Sequence[Chunk]:
        raise ConnectionError("the index is unreachable")


async def test_a_sink_failing_to_say_what_it_holds_does_not_hide_the_rest(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_two_files(tmp_path), tmp_path / "state.db"
    run = Run(files(folder), state)
    run.pipeline.sinks = (*run.pipeline.sinks, BrokenSink())
    await run.pipeline.run()

    inspection = await run.pipeline.inspect(ROADS)

    assert inspection is not None and inspection.content is not None
    memory, broken = inspection.sinks
    assert inspection.in_step(memory) is True
    assert broken.chunks is None and inspection.in_step(broken) is None
    assert broken.problem is not None and "the index is unreachable" in broken.problem
