"""Sources added, changed and removed in the UI: the Pipeline fetches from them at once,
and libai.yaml says so afterwards, comments kept."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from test_pipeline_skip import CountingConnector, folder_with_two_files
from test_server import GatedExtractor, finish

from libai import Pipeline, build_pipeline, load_config
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai_server import create_app

CONFIG = """\
# The test config.
sources:
  - type: files
    name: docs        # the folder of two files
    path: {folder}
    pattern: "*.txt"
extractor: {{type: text}}
chunker: {{type: fixed, size: 50}}
embedder: {{type: fake}}
sinks:
  - type: memory
"""


@asynccontextmanager
async def server(tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, Pipeline, Path]]:
    """The UI over the Pipeline a config file describes, as libai-server starts it."""
    folder = folder_with_two_files(tmp_path)
    path = tmp_path / "libai.yaml"
    path.write_text(CONFIG.format(folder=folder.as_posix()), encoding="utf-8")
    config = load_config(path)
    pipeline = build_pipeline(config)
    app = create_app(pipeline, config=config, config_path=path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ui") as client,
    ):
        yield client, pipeline, path


def other_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "more"
    folder.mkdir()
    (folder / "wheat.md").write_text("Wheat prices fell.", encoding="utf-8")
    return folder


async def test_a_source_added_in_the_ui_is_run_and_written_to_the_file(tmp_path: Path) -> None:
    more = other_folder(tmp_path)
    async with server(tmp_path) as (client, pipeline, path):
        form = (await client.get("/sources/new?type=files")).text
        added = await client.post(
            "/sources/new",
            data={
                "type": "files",
                "field.name": "more",
                "field.path": str(more),
                "field.pattern": "*.md",
            },
        )
        assert added.status_code == 303, added.text
        listed = (await client.get(added.headers["location"])).text
        runs = (await client.get("/")).text
        page = (
            await client.get(
                await finish(client, await client.post("/runs", data={"only": "more"}))
            )
        ).text

    assert 'name="field.path"' in form and 'name="field.pattern"' in form
    assert "Saved Source more" in listed and "*.md" in listed
    assert "/sources/more/edit" in runs, "its card on the Runs page"
    assert "wheat.md" in page
    assert [c.source for c in pipeline.connectors] == ["docs", "more"]
    text = path.read_text(encoding="utf-8")
    assert "# The test config." in text and "# the folder of two files" in text
    assert 'pattern: "*.txt"' in text, "the untouched section as it was written"
    assert "name: more" in text and "pattern: '*.md'" in text
    assert [s["name"] for s in load_config(path).sources] == ["docs", "more"]


async def test_a_source_changed_in_the_ui_keeps_its_comments_and_drops_blank_settings(
    tmp_path: Path,
) -> None:
    async with server(tmp_path) as (client, pipeline, path):
        before = pipeline.connectors[0]
        form = (await client.get("/sources/docs/edit")).text
        changed = await client.post(
            "/sources/docs/edit",
            data={
                "field.name": "docs",
                "field.path": str(tmp_path / "docs"),
                "field.pattern": "rice.txt",
            },
        )
        assert changed.status_code == 303, changed.text

    assert 'value="*.txt"' in form and "readonly" in form
    text = path.read_text(encoding="utf-8")
    assert "name: docs        # the folder of two files" in text
    assert 'pattern: "rice.txt"' in text, "in the quotes the setting had"
    assert pipeline.connectors[0] is not before, "a new Connector with the new settings"


async def test_an_environment_reference_is_saved_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MORE_DOCS", str(other_folder(tmp_path)))
    async with server(tmp_path) as (client, _pipeline, path):
        added = await client.post(
            "/sources/new",
            data={"type": "files", "field.name": "more", "field.path": "${MORE_DOCS}"},
        )
        assert added.status_code == 303, added.text
        form = (await client.get("/sources/more/edit")).text

    assert "path: ${MORE_DOCS}" in path.read_text(encoding="utf-8")
    assert 'value="${MORE_DOCS}"' in form, "shown as written, not resolved"


async def test_a_source_the_connector_refuses_is_not_saved(tmp_path: Path) -> None:
    async with server(tmp_path) as (client, pipeline, path):
        before = path.read_text(encoding="utf-8")
        refused = await client.post(
            "/sources/new",
            data={"type": "web", "field.name": "site", "field.urls": "not a url"},
        )
        twice = await client.post(
            "/sources/new", data={"type": "files", "field.name": "docs", "field.path": "x"}
        )
        renamed = await client.post(
            "/sources/docs/edit", data={"field.name": "renamed", "field.path": "x"}
        )

    assert refused.status_code == 400 and "not an http(s) URL" in refused.text
    assert "not a url" in refused.text, "the form keeps what was typed"
    assert twice.status_code == 400 and "already" in twice.text
    assert renamed.status_code == 400 and "renamed" in renamed.text
    assert path.read_text(encoding="utf-8") == before
    assert [c.source for c in pipeline.connectors] == ["docs"]


async def test_a_source_removed_in_the_ui_is_gone_but_not_the_last_one(tmp_path: Path) -> None:
    more = other_folder(tmp_path)
    async with server(tmp_path) as (client, pipeline, path):
        await client.post(
            "/sources/new", data={"type": "files", "field.name": "more", "field.path": str(more)}
        )
        removed = await client.post("/sources/docs/remove")
        last = await client.post("/sources/more/remove")

    assert removed.status_code == 303
    assert last.status_code == 400 and "last Source" in last.text
    assert [c.source for c in pipeline.connectors] == ["more"]
    assert [s["name"] for s in load_config(path).sources] == ["more"]
    assert "# The test config." in path.read_text(encoding="utf-8")


async def test_sources_cannot_change_while_a_run_is_going_on(tmp_path: Path) -> None:
    async with server(tmp_path) as (client, pipeline, _path):
        gated = GatedExtractor()
        pipeline.extractor = gated
        await client.post("/runs", data={"source": "docs"})
        await gated.waiting.wait()
        refused = await client.post(
            "/sources/docs/edit",
            data={"field.name": "docs", "field.path": str(tmp_path / "docs"), "field.pattern": "*"},
        )
        gated.gate.set()

    assert refused.status_code == 400 and "Ingestion Run" in refused.text, problem(refused)


async def test_a_file_changed_outside_the_ui_is_not_overwritten(tmp_path: Path) -> None:
    async with server(tmp_path) as (client, _pipeline, path):
        path.write_text(path.read_text(encoding="utf-8").replace("name: docs", "name: other"))
        page = await client.get("/sources/docs/edit")

    assert page.status_code == 409 and "Restart libai-server" in page.text


async def test_without_a_config_file_the_sources_are_shown_but_not_editable(
    tmp_path: Path,
) -> None:
    folder = folder_with_two_files(tmp_path)
    pipeline = build_pipeline(
        {
            "sources": [{"type": "files", "path": str(folder)}],
            "extractor": {"type": "text"},
            "chunker": {"type": "fixed", "size": 50},
            "embedder": {"type": "fake"},
            "sinks": [{"type": "memory"}],
        }
    )
    app = create_app(pipeline)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ui") as client,
    ):
        page = (await client.get("/sources")).text
        form = await client.get("/sources/new")

    assert "files" in page and "without a config file" in page
    assert form.status_code == 404


def test_a_web_source_form_has_its_settings_and_pacing_under_more() -> None:
    from libai_server.sources import source_fields

    fields = {f.setting: f for f in source_fields("web")}

    assert fields["urls"].input == "lines" and fields["urls"].required
    assert fields["max_depth"].input == "number" and fields["max_depth"].default == "0"
    assert fields["same_site"].input == "checkbox" and fields["same_site"].checked
    assert fields["urls"].primary and not fields["min_interval"].primary


def problem(page: httpx.Response) -> str:
    return page.text.split('class="problem">')[1].split("</p>")[0] if "problem" in page.text else ""


# -- the Pipeline's side ------------------------------------------------------


class OpenCounting(CountingConnector):
    def __init__(self, folder: Path, name: str) -> None:
        super().__init__(FileConnector(FileConnectorConfig(name=name, path=folder)))
        self.opened = self.closed = 0

    async def __aenter__(self) -> OpenCounting:
        self.opened += 1
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed += 1


async def test_replacing_connectors_opens_the_new_and_closes_only_the_dropped(
    tmp_path: Path,
) -> None:
    folder = folder_with_two_files(tmp_path)
    kept, dropped, added = (OpenCounting(folder, n) for n in ("kept", "dropped", "added"))
    pipeline = build_pipeline(
        {
            "sources": [{"type": "files", "path": str(folder)}],
            "extractor": {"type": "text"},
            "chunker": {"type": "fixed", "size": 50},
            "embedder": {"type": "fake"},
            "sinks": [{"type": "memory"}],
        }
    )
    pipeline.connectors = (kept, dropped)

    async with pipeline:
        await pipeline.replace_connectors([kept, added])
        report = await pipeline.run()
        with pytest.raises(ValueError, match="share a Source name"):
            await pipeline.replace_connectors([added, added])

    assert (kept.opened, kept.closed) == (1, 1)
    assert (dropped.opened, dropped.closed) == (1, 1)
    assert (added.opened, added.closed) == (1, 1)
    assert report.sources is None and report.records == 4


async def test_connectors_are_not_replaced_under_a_run(tmp_path: Path) -> None:
    folder = folder_with_two_files(tmp_path)
    pipeline = build_pipeline(
        {
            "sources": [{"type": "files", "path": str(folder)}],
            "extractor": {"type": "text"},
            "chunker": {"type": "fixed", "size": 50},
            "embedder": {"type": "fake"},
            "sinks": [{"type": "memory"}],
        }
    )
    gated = GatedExtractor()
    pipeline.extractor = gated

    async with pipeline:
        running = asyncio.create_task(pipeline.run())
        await gated.waiting.wait()
        with pytest.raises(RuntimeError, match="Ingestion Run"):
            await pipeline.replace_connectors([OpenCounting(folder, "other")])
        gated.gate.set()
        await running
