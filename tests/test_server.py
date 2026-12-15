"""The server's Run view and run history, through HTTP as a browser would use them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from test_pipeline_events import folder_with_a_corrupt_file
from test_pipeline_skip import CountingExtractor, Run, files

from libai import Pipeline
from libai.core import Content, Record
from libai_server import Answerer, create_app


class GatedExtractor(CountingExtractor):
    """Holds every Record at extraction until the test opens the gate."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.waiting = asyncio.Event()

    async def extract(self, record: Record, payload: bytes) -> Content:
        self.waiting.set()
        await self.gate.wait()
        return await super().extract(record, payload)


@asynccontextmanager
async def browser(
    pipeline: Pipeline, answerer: Answerer | None = None
) -> AsyncIterator[httpx.AsyncClient]:
    """A client for the server over `pipeline`, with the app started as uvicorn would."""
    app = create_app(pipeline, answerer)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ui") as client,
    ):
        yield client


async def test_run_history_lists_past_runs_and_their_failed_records(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    first = await Run(files(folder), state).pipeline.run()
    second = await Run(files(folder), state).pipeline.run()

    async with browser(Run(files(folder), state).pipeline) as client:
        page = (await client.get("/")).text

    assert first.run_id and second.run_id
    assert page.index(second.run_id) < page.index(first.run_id), "newest first"
    assert "corrupt.txt" in page and "extraction" in page and "utf-8" in page
    assert "2 skipped" in page, "the second run's counts"


async def test_a_past_runs_view_highlights_skipped_and_failed_records(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "rice.txt").write_text("Rice yields rose after the new irrigation scheme.")
    report = await Run(files(folder), state).pipeline.run()

    async with browser(Run(files(folder), state).pipeline) as client:
        page = (await client.get(f"/runs/{report.run_id}")).text

    assert row_of(page, "rice.txt").count("indexed")
    assert "skipped" in row_of(page, "roads.txt")
    assert "failed" in row_of(page, "corrupt.txt") and "utf-8" in row_of(page, "corrupt.txt")
    assert "sse-connect" not in page, "a finished run has nothing to stream"


async def test_an_unknown_run_is_not_found(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    async with browser(Run(files(folder), tmp_path / "state.db").pipeline) as client:
        assert (await client.get("/runs/no-such-run")).status_code == 404


async def test_a_run_started_in_the_server_streams_its_records_through_the_stages(
    tmp_path: Path,
) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    run = Run(files(folder), tmp_path / "state.db")
    gated = GatedExtractor()
    run.pipeline.extractor = gated

    async with browser(run.pipeline) as client:
        started = await client.post("/runs")
        assert started.status_code == 303
        run_page = started.headers["location"]
        await gated.waiting.wait()

        page = (await client.get(run_page)).text
        assert "at extraction" in row_of(page, "corrupt.txt"), "held at extraction"
        assert "sse-connect" in page
        assert 'class="status running"' in (await client.get("/")).text
        assert (await client.post("/runs")).status_code == 409, "one live run at a time"

        gated.gate.set()
        stream = (await client.get(stream_url(page))).text

        assert "indexed" in stream and "rice.txt" in stream and "roads.txt" in stream
        assert "failed" in stream and "utf-8" in stream
        assert stream.rstrip().endswith("event: done\ndata:"), "then the stream closes"
        assert 'class="status running"' not in (await client.get("/")).text


def row_of(page: str, source_id: str) -> str:
    """The HTML of the one Record row that names `source_id`."""
    rows = [r.split("<!-- /record -->")[0] for r in page.split('<div class="record ')[1:]]
    [row] = [r for r in rows if source_id in r]
    return row


def stream_url(page: str) -> str:
    return page.split('sse-connect="')[1].split('"')[0].replace("&amp;", "&")


async def test_a_reconnecting_stream_resumes_after_the_last_event_it_got(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    report = await Run(files(folder), state).pipeline.run()

    async with browser(Run(files(folder), state).pipeline) as client:
        url = f"/runs/{report.run_id}/events?after=1"
        whole = (await client.get(url)).text
        ids = [line.removeprefix("id: ") for line in whole.splitlines() if line.startswith("id: ")]
        resumed = (await client.get(url, headers={"Last-Event-ID": ids[-2]})).text

    assert ids[0] == "1", "each event is sent with its place in the run"
    assert [line for line in resumed.splitlines() if line.startswith("id: ")] == [f"id: {ids[-1]}"]
