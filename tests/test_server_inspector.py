"""The Record inspector, through HTTP as a browser would use it."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from test_pipeline_events import folder_with_a_corrupt_file
from test_pipeline_skip import Run, files
from test_server import browser

from libai import Chunk, Content, Position, RecordKey, RecordState, Section
from libai.core import Provenance, Record, RecordStatus
from libai_server.inspector import Cut, RecordSummary, cut


def test_chunk_boundaries_are_cut_into_the_sections_they_fall_in() -> None:
    key = RecordKey(source="pdfs", source_id="a.pdf")
    content = Content(
        sections=(
            Section(text="abcdefgh", position=Position(start=0, end=8, page=1)),
            Section(text="ijklmn", position=Position(start=9, end=15, page=2)),
        )
    )
    chunks = [  # 0 and 1 overlap at "ef"; 2 runs across the page break
        Chunk(key=key, ordinal=0, text="abcdef", position=Position(start=0, end=6, page=1)),
        Chunk(key=key, ordinal=1, text="efgh", position=Position(start=4, end=8, page=1)),
        Chunk(
            key=key,
            ordinal=2,
            text="gh\nijk",
            position=Position(start=6, end=12, page=1, page_end=2),
        ),
    ]

    first, second = cut(content, chunks)

    assert first.pieces == (
        Cut(0, opens=True),
        "abcd",
        Cut(1, opens=True),
        "ef",
        Cut(0, opens=False),
        Cut(2, opens=True),
        "gh",
        Cut(1, opens=False),
    )
    assert second.pieces == ("ijk", Cut(2, opens=False), "lmn")


async def test_the_record_list_links_every_record_the_state_store_knows(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()

    async with browser(Run(files(folder), state).pipeline) as client:
        page = (await client.get("/records")).text

    assert 'href="/records/files/rice.txt"' in page
    assert 'href="/records/files/roads.txt"' in page
    assert "corrupt.txt" not in page, "a Record that never got in has no state to inspect"
    assert "fetched" in page, "a file names no date of its own: the day it was fetched"


def kept(metadata: dict[str, object]) -> RecordState:
    key = RecordKey(source="catalog", source_id="42")
    record = Record(
        key=key,
        content_ref="https://example.org/42.pdf",
        mime_type="application/pdf",
        metadata=metadata,
        provenance=Provenance(fetched_at=datetime(2026, 12, 1, tzinfo=UTC), fetched_by="test"),
    )
    return RecordState(
        key=key, fingerprint=None, content_hash="h", status=RecordStatus.DONE, record=record
    )


def test_a_records_summary_has_its_title_and_own_date() -> None:
    summary = RecordSummary.of(kept({"title": "Kenya Roads Report", "date": "2021-03-04"}))

    assert (summary.title, summary.day, summary.fetched) == (
        "Kenya Roads Report",
        "2021-03-04",
        False,
    )


def test_a_record_without_a_date_is_dated_by_its_fetch() -> None:
    summary = RecordSummary.of(kept({"name": "GDP growth"}))

    assert (summary.title, summary.day, summary.fetched) == ("GDP growth", "2026-12-01", True)


async def test_a_record_page_shows_metadata_content_cuts_and_sinks(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    sink = tmp_path / "index.json"
    await Run(files(folder), state, sink_path=sink).pipeline.run()

    async with browser(Run(files(folder), state, sink_path=sink).pipeline) as client:
        page = (await client.get("/records/files/roads.txt")).text

    assert "text/plain" in page and "size" in page, "the Record and its metadata"
    assert "Rural roads cut travel time." in page, "its Content"
    assert "chars 0-28" in page, "with Positions"
    assert 'class="cut opens"' in page and 'class="cut ends"' in page, "where Chunks are cut"
    assert "MemorySink" in page and "1 Chunk" in page, "which Sinks hold it"


async def test_a_record_that_cannot_be_loaded_shows_why(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "roads.txt").unlink()

    async with browser(Run(files(folder), state).pipeline) as client:
        page = (await client.get("/records/files/roads.txt")).text

    assert "connector failed" in page and "size" in page


async def test_an_unknown_record_is_not_found(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    async with browser(Run(files(folder), tmp_path / "state.db").pipeline) as client:
        assert (await client.get("/records/files/nope.txt")).status_code == 404


async def test_the_run_view_links_each_record_to_the_inspector(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    report = await Run(files(folder), state).pipeline.run()

    async with browser(Run(files(folder), state).pipeline) as client:
        page = (await client.get(f"/runs/{report.run_id}")).text

    assert 'href="/records/files/rice.txt"' in page
