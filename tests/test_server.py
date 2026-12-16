"""The server's Run view and run history, through HTTP as a browser would use them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from test_pipeline_events import folder_with_a_corrupt_file
from test_pipeline_skip import CountingExtractor, Run, files, folder_with_two_files

from libai import Pipeline, PipelineConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import ConnectorError, Content, Record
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
    pipeline: Pipeline, answerer: Answerer | None = None, config: PipelineConfig | None = None
) -> AsyncIterator[httpx.AsyncClient]:
    """A client for the server over `pipeline`, with the app started as uvicorn would."""
    app = create_app(pipeline, answerer, config=config)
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
        started = await client.post("/runs", data={"source": "files"})
        assert started.status_code == 303
        run_page = started.headers["location"]
        await gated.waiting.wait()

        page = (await client.get(run_page)).text
        assert "at extraction" in row_of(page, "corrupt.txt"), "held at extraction"
        assert "sse-connect" in page
        assert 'class="status running"' in (await client.get("/")).text
        again = await client.post("/runs", data={"source": "files"})
        assert again.status_code == 409, "one live run at a time"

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


def config_of(folder: Path) -> PipelineConfig:
    """The config `Run(files(folder), ...)` stands for: its `sources:` section is what counts."""
    return PipelineConfig.model_validate(
        {
            "sources": [{"type": "files", "path": str(folder)}],
            "extractor": {"type": "text"},
            "chunker": {"type": "fixed", "size": 50},
            "embedder": {"type": "fake"},
            "sinks": [{"type": "memory"}],
        }
    )


async def finish(client: httpx.AsyncClient, started: httpx.Response) -> str:
    """Follow the run a POST started to its end; return its Run view's address."""
    assert started.status_code == 303, started.text
    run_page = started.headers["location"]
    page = (await client.get(run_page)).text
    if "sse-connect" in page:
        await client.get(stream_url(page))
    return str(run_page)


async def test_a_narrowed_run_started_in_the_ui_streams_live_and_removes_nothing(
    tmp_path: Path,
) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    await Run(files(folder), state).pipeline.run()
    (folder / "rice.txt").write_text("Rice yields rose after the new irrigation scheme.")
    run = Run(files(folder), state)
    gated = GatedExtractor()
    run.pipeline.extractor = gated

    async with browser(run.pipeline, config=config_of(folder)) as client:
        form = (await client.get("/")).text
        assert 'name="source" value="files"' in form, "each configured Source can be chosen"
        assert 'name="set.files.pattern"' in form, "a field for each setting it declares"
        assert 'name="set.files.name"' not in form, "none for one it cannot change"
        narrowed = {"source": "files", "set.files.pattern": "rice.txt"}
        started = await client.post("/runs", data=narrowed)
        assert started.status_code == 303
        await gated.waiting.wait()
        page = (await client.get(started.headers["location"])).text
        assert "at extraction" in row_of(page, "rice.txt"), "it streams live"
        assert "narrowed" in page and "roads.txt" not in page

        gated.gate.set()
        stream = (await client.get(stream_url(page))).text
        assert "indexed" in stream and "roads.txt" not in stream
        assert "roads.txt" in (await client.get("/records")).text, "nothing was removed"


async def test_settings_a_source_cannot_take_are_shown_on_the_page(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    run = Run(files(folder), tmp_path / "state.db")

    async with browser(run.pipeline, config=config_of(folder)) as client:
        typo = await client.post("/runs", data={"source": "files", "settings.files": "countri: X"})
        renamed = await client.post("/runs", data={"source": "files", "settings.files": "name: b"})
        nothing = await client.post("/runs", data={})

    assert typo.status_code == 400 and "countri" in typo.text
    assert renamed.status_code == 400 and "name" in renamed.text
    assert nothing.status_code == 400 and "Source" in nothing.text
    assert await run.pipeline.runs() == [], "none of them started a run"


async def test_settings_typed_in_yaml_narrow_a_run_as_fields_do(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    run = Run(files(folder), state)

    async with browser(run.pipeline, config=config_of(folder)) as client:
        started = await client.post(
            "/runs", data={"source": "files", "settings.files": "pattern: rice.txt"}
        )
        page = (await client.get(await finish(client, started))).text

    assert "rice.txt" in page and "roads.txt" not in page


async def test_a_setting_given_both_in_a_field_and_in_yaml_is_refused(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    run = Run(files(folder), tmp_path / "state.db")
    form = {"source": "files", "set.files.pattern": "rice.txt", "settings.files": "pattern: x"}

    async with browser(run.pipeline, config=config_of(folder)) as client:
        refused = await client.post("/runs", data=form)

    assert refused.status_code == 400 and "pattern" in refused.text
    assert await run.pipeline.runs() == []


async def test_a_cards_own_button_runs_its_source_alone(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    run = Run(files(folder), tmp_path / "state.db")

    async with browser(run.pipeline, config=config_of(folder)) as client:
        assert 'name="only" value="files"' in (await client.get("/")).text
        started = await client.post("/runs", data={"only": "files"})
        await finish(client, started)

    [report] = await run.pipeline.runs()
    assert report.sources is None, "the only Source, so a full run"


async def test_retrying_from_the_ui_twice_leaves_one_copy_of_each_chunk(tmp_path: Path) -> None:
    folder, state = folder_with_a_corrupt_file(tmp_path), tmp_path / "state.db"
    failing = await Run(files(folder), state).pipeline.run()
    (folder / "corrupt.txt").write_text("Corrupt no more.", encoding="utf-8")
    run = Run(files(folder), state, tmp_path / "sink.json")

    async with browser(run.pipeline) as client:
        history = (await client.get("/")).text
        assert f'action="/runs/{failing.run_id}/retry"' in history
        first = await finish(client, await client.post(f"/runs/{failing.run_id}/retry"))
        second = await finish(client, await client.post(f"/runs/{failing.run_id}/retry"))
        first_page, second_page = (await client.get(first)).text, (await client.get(second)).text
        hits = await run.pipeline.search("corrupt no more", k=100)

    assert first != second, "each retry is a run of its own"
    assert "indexed" in row_of(first_page, "corrupt.txt")
    assert "skipped" in row_of(second_page, "corrupt.txt"), "the second retry finds it done"
    assert "Retries the Failed Records of" in second_page
    assert [h.chunk.text for h in hits if h.chunk.key.source_id == "corrupt.txt"] == [
        "Corrupt no more."
    ]


async def test_retrying_an_unknown_run_is_not_found(tmp_path: Path) -> None:
    folder = folder_with_a_corrupt_file(tmp_path)
    async with browser(Run(files(folder), tmp_path / "state.db").pipeline) as client:
        assert (await client.post("/runs/no-such-run/retry")).status_code == 404


async def test_a_run_without_failed_records_has_nothing_to_retry(tmp_path: Path) -> None:
    folder = folder_with_two_files(tmp_path)
    run = Run(files(folder), tmp_path / "state.db")
    clean = await run.pipeline.run()

    async with browser(run.pipeline) as client:
        refused = await client.post(f"/runs/{clean.run_id}/retry")

    assert refused.status_code == 400 and "no Failed Records" in refused.text
    assert len(await run.pipeline.runs()) == 1, "no retry was started"


def test_a_sources_filters_are_on_its_card_and_the_rest_under_more() -> None:
    from libai_server.starting import narrowing_fields

    fields = narrowing_fields("wb", {"type": "documents_reports"})

    primary = [f.setting for f in fields if f.primary]
    assert primary == ["country", "language", "document_type", "start_date", "max_records"]
    assert {f.setting for f in fields if not f.primary} == {"ids", "page_size"}


class ChoosableConnector(FileConnector):
    """A Source that says which values its `pattern` setting takes, or fails to."""

    def __init__(self, folder: Path, *, failing: bool = False) -> None:
        super().__init__(FileConnectorConfig(path=folder))
        self.failing = failing
        self.asked = 0

    async def choices(self) -> Mapping[str, Sequence[str]]:
        self.asked += 1
        if self.failing:
            raise ConnectorError("the catalog is down")
        return {"pattern": ["rice.txt", "roads.txt"]}


async def test_a_setting_the_source_lists_values_for_is_chosen_from_a_list(
    tmp_path: Path,
) -> None:
    folder = folder_with_two_files(tmp_path)
    connector = ChoosableConnector(folder)
    run = Run(connector, tmp_path / "state.db")
    run.pipeline.connectors = (connector,)  # unwrapped: Run's wrapper would hide choices()

    async with browser(run.pipeline, config=config_of(folder)) as client:
        first = (await client.get("/")).text
        await client.get("/")
        started = await client.post(
            "/runs", data={"only": "files", "set.files.pattern": "rice.txt"}
        )
        page = (await client.get(await finish(client, started))).text

    assert '<select name="set.files.pattern">' in first and "<option>roads.txt</option>" in first
    assert connector.asked == 1, "asked once, then kept"
    assert "rice.txt" in page and "roads.txt" not in page


async def test_a_source_that_cannot_list_its_values_gets_typed_inputs(tmp_path: Path) -> None:
    folder = folder_with_two_files(tmp_path)
    connector = ChoosableConnector(folder, failing=True)
    run = Run(connector, tmp_path / "state.db")
    run.pipeline.connectors = (connector,)

    async with browser(run.pipeline, config=config_of(folder)) as client:
        page = await client.get("/")

    assert page.status_code == 200
    assert '<input type="text" name="set.files.pattern"' in page.text
