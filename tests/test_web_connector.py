"""The web connector, crawling a fake site, and the HTML extractor that reads its pages."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from libai import build_pipeline
from libai.connectors.web import WebConnector, WebConnectorConfig
from libai.core import Connector, ConnectorError, Provenance, Record, RecordKey
from libai.extractors.html import HtmlExtractor, HtmlExtractorConfig, html_text
from libai.testing import ConnectorContract

SITE = "https://site.test"

PAGES: dict[str, tuple[str, bytes]] = {
    "/": (
        "text/html; charset=utf-8",
        b"""<html><head><title>Home  page</title></head><body>
        <nav><a href="/about">About</a></nav>
        <h1>Rice</h1><p>Yields rose.</p>
        <a href="/reports/one#top">One</a> <a href="reports/two">Two</a>
        <a href="/report.pdf">PDF</a> <a href="/logo.png">Logo</a>
        <a href="/private/x">Private</a> <a href="/missing">Broken</a>
        <a href="https://elsewhere.test/page">Elsewhere</a> <a href="mailto:a@b.c">Mail</a>
        </body></html>""",
    ),
    "/about": ("text/html", b"<title>About</title><p>About us.</p>"),
    "/reports/one": ("text/html", b"<title>One</title><p>Report one.</p><a href='/deep'>d</a>"),
    "/reports/two": ("text/html", b"<title>Two</title><p>Report two.</p>"),
    "/deep": ("text/html", b"<p>Deep.</p>"),
    "/report.pdf": ("application/pdf", b"%PDF-1.4 fake"),
    "/logo.png": ("image/png", b"\x89PNG"),
    "/private/x": ("text/html", b"<p>Private.</p>"),
    "/robots.txt": ("text/plain", b"User-agent: *\nDisallow: /private/\n"),
}


class FakeSite:
    def __init__(self) -> None:
        self.pages = dict(PAGES)
        self.requests: list[str] = []  # paths
        self.hosts: list[str] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url.path)
        self.hosts.append(request.url.host)
        if request.url.host != "site.test":
            return httpx.Response(404)
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": f"{SITE}/about"})
        page = self.pages.get(request.url.path)
        if page is None:
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": page[0]}, content=page[1])


async def no_wait(seconds: float) -> None:
    pass


def web(site: FakeSite, **settings: object) -> WebConnector:
    config = WebConnectorConfig.model_validate({"urls": [f"{SITE}/"], **settings})
    return WebConnector(config, transport=site.transport, sleep=no_wait)


async def fetched(connector: Connector) -> list[Record]:
    async with connector as opened:  # type: ignore[attr-defined]
        return [record async for record in opened.fetch()]


def urls(records: list[Record]) -> list[str]:
    return [record.key.source_id.removeprefix(SITE) for record in records]


async def test_without_depth_only_the_start_pages_are_taken() -> None:
    [record] = await fetched(web(FakeSite()))

    assert record.key == RecordKey(source="web", source_id=f"{SITE}/")
    assert record.mime_type == "text/html; charset=utf-8"
    assert record.metadata["title"] == "Home page"
    assert record.metadata["site"] == "site.test"


async def test_links_are_followed_breadth_first_within_the_site_and_robots_txt() -> None:
    records = await fetched(web(FakeSite(), max_depth=1))

    assert urls(records) == ["/", "/about", "/reports/one", "/reports/two", "/report.pdf"]
    pdf = records[-1]
    assert pdf.mime_type == "application/pdf" and pdf.metadata["depth"] == 1


async def test_include_exclude_depth_and_the_cap_narrow_the_crawl() -> None:
    site = FakeSite()

    included = await fetched(web(site, max_depth=2, include="/reports/|/deep"))
    excluded = await fetched(web(site, max_depth=1, exclude=r"\.pdf$|about"))
    capped = await fetched(web(site, max_depth=1, max_records=2))

    assert urls(included) == ["/", "/reports/one", "/reports/two", "/deep"]
    assert urls(excluded) == ["/", "/reports/one", "/reports/two"]
    assert urls(capped) == ["/", "/about"]


async def test_other_sites_are_followed_when_asked_and_robots_txt_can_be_ignored() -> None:
    site = FakeSite()

    records = await fetched(web(site, max_depth=1, same_site=False, respect_robots=False))

    assert "/private/x" in urls(records)
    assert "elsewhere.test" in site.hosts, "followed; its 404 passed over"
    assert "/robots.txt" not in site.requests


async def test_a_start_page_that_fails_stops_the_fetch() -> None:
    site = FakeSite()
    del site.pages["/"]

    with pytest.raises(ConnectorError, match="404"):
        await fetched(web(site))


async def test_a_start_page_robots_txt_forbids_stops_the_fetch() -> None:
    connector = web(FakeSite(), urls=[f"{SITE}/private/x"])

    with pytest.raises(ConnectorError, match=r"robots\.txt"):
        await fetched(connector)


async def test_a_redirected_page_is_keyed_by_where_it_landed() -> None:
    [record] = await fetched(web(FakeSite(), urls=[f"{SITE}/old"]))

    assert record.key.source_id == f"{SITE}/about"


async def test_a_page_is_downloaded_once_when_loaded_after_its_fetch() -> None:
    site = FakeSite()
    connector = web(site)

    async with connector:
        [record] = [r async for r in connector.fetch()]
        first = await connector.load(record)
        again = await connector.load(record)  # nothing kept now: downloaded anew

    assert first == again == PAGES["/"][1]
    assert site.requests.count("/") == 2


def test_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="http"):
        WebConnectorConfig(urls=["ftp://site.test/"])
    with pytest.raises(ValueError, match="regular expression"):
        WebConnectorConfig(urls=[f"{SITE}/"], include="(")


class TestWebConnector(ConnectorContract):
    @pytest.fixture
    def connector(self) -> Connector:
        return web(FakeSite(), max_depth=1)


def test_html_text_keeps_what_a_reader_sees() -> None:
    html = """<html><head><title>T</title><style>p{}</style></head><body>
      <nav>Menu</nav><h1>Rice  yields</h1><p>Rose <b>a lot</b>.<br>Next</p>
      <pre>a
  b</pre><ul><li>one</li><li>two</li></ul><script>alert(1)</script>tail</body></html>"""

    text = html_text(html, skip=frozenset({"script", "style", "head", "nav"}))

    assert text == "Rice yields\n\nRose a lot.\n\nNext\n\na\n  b\n\none\n\ntwo\n\ntail\n"


async def test_the_html_extractor_decodes_by_the_charset_it_is_told() -> None:
    extractor = HtmlExtractor(HtmlExtractorConfig())
    page = "<p>Café</p>"

    def record(mime: str) -> Record:
        return Record(
            key=RecordKey(source="web", source_id="x"),
            content_ref="x",
            mime_type=mime,
            provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="test"),
        )

    declared = await extractor.extract(record("text/html; charset=latin-1"), page.encode("latin-1"))
    in_meta = await extractor.extract(
        record("text/html"), b'<meta charset="latin-1">' + page.encode("latin-1")
    )

    assert declared.sections[0].text == in_meta.sections[0].text == "Café\n"


async def test_a_crawled_site_is_ingested_and_searchable() -> None:
    site = FakeSite()
    pipeline = build_pipeline(
        {
            "sources": [{"type": "web", "urls": [f"{SITE}/"], "max_depth": 1}],
            "extractor": {
                "type": "router",
                "routes": {"text/html": {"type": "html"}, "application/pdf": {"type": "text"}},
            },
            "chunker": {"type": "fixed", "size": 200},
            "embedder": {"type": "fake"},
            "sinks": [{"type": "memory"}],
        }
    )
    pipeline.connectors = (web(site, max_depth=1),)  # the same Source, on the fake site

    report = await pipeline.run()
    hits = await pipeline.search("report two", k=1)

    assert report.ingested == 5 and not report.failed
    assert hits[0].chunk.key.source_id == f"{SITE}/reports/two"
