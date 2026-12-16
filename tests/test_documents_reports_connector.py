"""The Documents & Reports connector, against a fake API serving recorded responses.

`tests/fixtures/documents_reports/` holds two pages of the real v3 API's answer
for Kenya, English, Policy Research Working Papers from 2020 on, two rows a
page: three Documents in all. The fake serves them over `httpx.MockTransport`,
and answers a PDF link the way documents.worldbank.org does: with a redirect
from http to https on another host, then the file.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from metadataschemas.document_schema import DocumentSchema
from pdfs import make_pdf

from libai import build_pipeline
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.config import ConfigError
from libai.connectors.documents_reports import (
    DocumentsReportsConnector,
    DocumentsReportsConnectorConfig,
)
from libai.core import Connector, ConnectorError, FilterFields, Record, SearchFilters
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.testing import ConnectorContract

RECORDED = Path(__file__).parent / "fixtures" / "documents_reports"
API = "https://search.worldbank.org/api/v3/wds"


class FakeDocumentsApi:
    """The v3 search endpoint (recorded pages, by `os`) and the PDF and text links it points to."""

    def __init__(self) -> None:
        self.pages: dict[int, bytes] = {
            0: (RECORDED / "kenya-os0.json").read_bytes(),
            2: (RECORDED / "kenya-os2.json").read_bytes(),
        }
        self.requests: list[httpx.Request] = []
        #: Answers that come before the real one, one per request: for failures.
        self.failures: list[httpx.Response] = []
        #: Names of PDFs served as a damaged file no extractor can read.
        self.damaged: set[str] = set()

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def searches(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == "search.worldbank.org"]

    def downloads(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host != "search.worldbank.org"]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.failures:
            return self.failures.pop(0)
        url = request.url
        if url.host == "search.worldbank.org":
            page = self.pages.get(int(url.params.get("os", "0")))
            if page is None:
                return httpx.Response(200, content=b'{"rows":2,"total":3,"documents":{}}')
            return httpx.Response(200, content=page)
        if url.host == "documents.worldbank.org":
            if url.path.endswith(".txt") and url.scheme == "http":  # a text file takes two hops
                moved = url.copy_with(scheme="https")
            else:  # as the real site does: http → https, on another host
                moved = url.copy_with(scheme="https", host="documents1.worldbank.org")
            return httpx.Response(301, headers={"Location": str(moved)})
        if url.host == "documents1.worldbank.org" and url.path.endswith(".pdf"):
            if url.path.rsplit("/", 1)[-1] in self.damaged:
                return httpx.Response(200, content=b"%PDF-1.7 and then nothing")
            return httpx.Response(200, content=pdf_for(url.path))
        if url.host == "documents1.worldbank.org" and url.path.endswith(".txt"):
            return httpx.Response(
                200, content=text_for(url.path).encode(), headers={"Content-Type": "text/plain"}
            )
        return httpx.Response(404)


def pdf_for(path: str) -> bytes:
    return make_pdf(f"The file at {path.rsplit('/', 1)[-1]}", "Second page")


def text_for(path: str) -> str:
    return f"The text of {path.rsplit('/', 1)[-1]}\nIts second line — with a dash."


class Sleeps:
    """Stands in for asyncio.sleep: records each wait instead of waiting."""

    def __init__(self, clock: Clock | None = None) -> None:
        self.seconds: list[float] = []
        self.clock = clock

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)
        if self.clock is not None:
            self.clock.now += seconds


class Clock:
    """A monotonic clock that moves only when told to (or when Sleeps waits)."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_connector(
    api: FakeDocumentsApi,
    sleeps: Sleeps | None = None,
    clock: Callable[[], float] | None = None,
    **settings: object,
) -> DocumentsReportsConnector:
    config = DocumentsReportsConnectorConfig.model_validate(
        {
            "country": "Kenya",
            "language": "English",
            "document_type": "Policy Research Working Paper",
            "start_date": "2020-01-01",
            "page_size": 2,
            **settings,
        }
    )
    return DocumentsReportsConnector(
        config,
        transport=api.transport,
        sleep=sleeps or Sleeps(),
        clock=clock or Clock(),
    )


class TestDocumentsReportsConnector(ConnectorContract):
    @pytest.fixture
    def connector(self) -> Connector:
        return make_connector(FakeDocumentsApi())


async def fetch_all(source: DocumentsReportsConnector) -> list[Record]:
    async with source:
        return [record async for record in source.fetch()]


async def test_yields_one_record_per_catalog_entry_keyed_by_its_id() -> None:
    api = FakeDocumentsApi()

    records = await fetch_all(make_connector(api))

    assert [(r.key.source, r.key.source_id) for r in records] == [
        ("documents-reports", "32638295"),
        ("documents-reports", "32516723"),
        ("documents-reports", "32489636"),
    ]
    assert [r.fingerprint for r in records] == [
        "2020-12-04T00:00:00Z",
        "2020-10-26T00:00:00Z",
        "2020-10-15T00:00:00Z",
    ]
    assert all(r.mime_type == "application/pdf" for r in records)


async def test_asks_the_v3_api_for_the_configured_documents_a_page_at_a_time() -> None:
    api = FakeDocumentsApi()

    await fetch_all(make_connector(api))

    searches = api.searches()
    assert [str(r.url.copy_with(query=None)) for r in searches] == [API, API]
    assert [(r.url.params["rows"], r.url.params["os"]) for r in searches] == [
        ("2", "0"),
        ("2", "2"),
    ]
    params = searches[0].url.params
    assert params["format"] == "json"
    assert params["count_exact"] == "Kenya"
    assert params["lang_exact"] == "English"
    assert params["docty_exact"] == "Policy Research Working Paper"
    assert params["strdate"] == "2020-01-01"
    # Newest first, made explicit so pages do not reshuffle between requests.
    assert (params["srt"], params["order"]) == ("docdt", "desc")
    # The last-update date is the Fingerprint, and the API sends it only when asked.
    assert "lupdate" in params["fl"].split(",")


async def test_leaves_out_the_filters_that_are_not_configured() -> None:
    api = FakeDocumentsApi()

    await fetch_all(
        make_connector(api, country=None, language=None, document_type=None, start_date=None)
    )

    params = api.searches()[0].url.params
    assert not {"count_exact", "lang_exact", "docty_exact", "strdate", "id"} & set(params)


async def test_asks_for_only_the_listed_documents_when_given_ids() -> None:
    api = FakeDocumentsApi()

    await fetch_all(make_connector(api, ids=["32638295", "32516723"]))

    # The v3 API takes several values of one field joined by "^".
    assert api.searches()[0].url.params["id"] == "32638295^32516723"


def one_page(*entries: dict[str, Any]) -> dict[int, bytes]:
    """A search answer holding just these entries, shaped as the API shapes it."""
    documents: dict[str, Any] = {f"D{entry['id']}": entry for entry in entries}
    documents["facets"] = {}
    body = {"rows": 50, "os": 0, "page": 1, "total": len(entries), "documents": documents}
    return {0: json.dumps(body).encode()}


def entry(id: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "display_title": f"Document {id}",
        "lupdate": "2024-01-01T00:00:00Z",
        "pdfurl": f"http://documents.worldbank.org/curated/en/{id}/pdf/doc.pdf",
        **fields,
    }


async def test_metadata_has_the_filter_fields_and_the_report_it_belongs_to() -> None:
    first, *_ = await fetch_all(make_connector(FakeDocumentsApi()))

    assert FilterFields.from_record(first) == FilterFields(
        country="Kenya",
        language="English",
        document_type="Policy Research Working Paper",
        date=date(2020, 12, 4),
    )
    # Documents of one Report share its number: one per volume, one per language.
    assert first.metadata["report_number"] == "WPS9488"
    assert first.metadata["volume"] == 1
    assert first.metadata["volumes"] == 1
    assert first.metadata["title"] == (
        "Applying Machine Learning and Geolocation Techniques to Social Media Data (Twitter)"
        " to Develop a Resource for Urban Planning"
    )
    assert first.metadata["url"] == "http://documents.worldbank.org/curated/en/407261607111342557"


async def test_attaches_typed_document_schema_metadata() -> None:
    first, *_ = await fetch_all(make_connector(FakeDocumentsApi()))

    schema = first.metadata["schema_metadata"]
    assert isinstance(schema, DocumentSchema)
    assert schema.idno == "32638295"
    description = schema.document_description
    assert description.title_statement.idno == "32638295"
    assert description.title_statement.title.startswith("Applying Machine Learning")
    assert description.type == "Policy Research Working Paper"
    assert description.date_published == "2020-12-04"
    assert description.date_modified == "2020-12-04"
    assert [c.name for c in description.ref_country] == ["Kenya"]
    assert [lang.name for lang in description.languages] == ["English"]
    assert [(i.type, i.identifier) for i in description.identifiers] == [
        ("report_number", "WPS9488")
    ]
    assert description.abstract.startswith("With all the recent attention focused on big data")
    keywords = [k.name for k in description.keywords]
    assert keywords[:2] == ["cases of violence against woman", "social media"]
    assert description.security_classification == "Public"


async def test_a_document_about_several_countries_lists_them_all() -> None:
    *_, regional = await fetch_all(make_connector(FakeDocumentsApi()))

    description = regional.metadata["schema_metadata"].document_description
    countries = [country.name for country in description.ref_country]
    assert countries == [
        "Uganda", "Kenya", "Tanzania", "Senegal", "Nigeria",
        "Togo", "Madagascar", "Sierra Leone", "Mozambique", "Niger",
    ]  # fmt: skip
    assert regional.metadata["countries"] == countries
    # Search filters by one country: the one this Source asked for.
    assert regional.metadata["country"] == "Kenya"


async def test_a_country_name_with_a_comma_stays_whole() -> None:
    api = FakeDocumentsApi()
    api.pages = one_page(entry("1", count="Korea, Republic of"), entry("2", count="Kenya,Uganda"))

    korea, regional = await fetch_all(make_connector(api, country=None))

    assert korea.metadata["countries"] == ["Korea, Republic of"]
    assert korea.metadata["country"] == "Korea, Republic of"
    assert regional.metadata["countries"] == ["Kenya", "Uganda"]
    # No country asked for, so none of several is the one to filter by.
    assert regional.metadata["country"] is None


async def test_metadata_lists_the_projects_and_topics_a_document_belongs_to() -> None:
    api = FakeDocumentsApi()
    api.pages = one_page(
        entry(
            "1",
            projectid="P163980,P520201",
            majtheme="FY17 - Social Development and Protection,FY17 - Human Development and Gender",
        ),
        entry("2"),
    )

    linked, bare = await fetch_all(make_connector(api))

    assert linked.metadata["project_ids"] == ["P163980", "P520201"]
    assert linked.metadata["topics"] == [
        "FY17 - Social Development and Protection",
        "FY17 - Human Development and Gender",
    ]
    assert bare.metadata["project_ids"] == []
    assert bare.metadata["topics"] == []


async def test_fetching_downloads_no_pdf() -> None:
    api = FakeDocumentsApi()

    await fetch_all(make_connector(api))

    assert api.downloads() == []


async def test_loads_the_pdf_following_the_redirect_to_https() -> None:
    api = FakeDocumentsApi()
    source = make_connector(api)

    async with source:
        first = await anext(source.fetch())
        payload = await source.load(first)

    path = (
        "/curated/en/407261607111342557/pdf/Applying-Machine-Learning-and-Geolocation-Techniques"
        "-to-Social-Media-Data-Twitter-to-Develop-a-Resource-for-Urban-Planning.pdf"
    )
    assert payload == pdf_for(path)
    assert [str(r.url) for r in api.downloads()] == [
        f"http://documents.worldbank.org{path}",
        f"https://documents1.worldbank.org{path}",
    ]


async def test_waits_between_requests_so_as_not_to_hammer_the_api() -> None:
    clock = Clock()
    sleeps = Sleeps(clock)
    source = make_connector(FakeDocumentsApi(), sleeps, clock, min_interval=1.5)

    async with source:
        records = [record async for record in source.fetch()]  # two searches
        clock.now += 0.5  # half a second passes before the download
        await source.load(records[0])

    assert sleeps.seconds == [1.5, 1.0]


async def test_does_not_wait_when_enough_time_has_passed() -> None:
    clock = Clock()
    sleeps = Sleeps(clock)
    source = make_connector(FakeDocumentsApi(), sleeps, clock, min_interval=1.5)

    async with source:
        first = await anext(source.fetch())
        clock.now += 2.0
        await source.load(first)

    assert sleeps.seconds == []


async def test_a_rate_limited_request_is_sent_again_after_the_wait_the_api_asks() -> None:
    api = FakeDocumentsApi()
    api.failures = [httpx.Response(429, headers={"Retry-After": "7"})]
    sleeps = Sleeps()

    records = await fetch_all(make_connector(api, sleeps, min_interval=0))

    assert len(records) == 3
    assert sleeps.seconds == [7.0]


async def test_server_errors_and_dropped_connections_are_retried_with_growing_waits() -> None:
    api = FakeDocumentsApi()
    sleeps = Sleeps()
    failures: list[httpx.Response | Exception] = [
        httpx.Response(503),
        httpx.ConnectError("connection reset"),
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        if failures:
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return api.handle(request)

    source = DocumentsReportsConnector(
        DocumentsReportsConnectorConfig(page_size=2, min_interval=0, backoff=2.0),
        transport=httpx.MockTransport(handle),
        sleep=sleeps,
        clock=Clock(),
    )
    records = await fetch_all(source)

    assert len(records) == 3
    assert sleeps.seconds == [2.0, 4.0]


async def test_gives_up_after_max_retries() -> None:
    api = FakeDocumentsApi()
    api.failures = [httpx.Response(502)] * 3

    with pytest.raises(ConnectorError, match=r"after 3 attempts.*HTTP 502"):
        await fetch_all(make_connector(api, min_interval=0, max_retries=2))
    assert len(api.searches()) == 3


async def test_a_missing_pdf_fails_at_once() -> None:
    api = FakeDocumentsApi()
    source = make_connector(api, min_interval=0)

    async with source:
        first = await anext(source.fetch())
        api.failures = [httpx.Response(404)]
        with pytest.raises(ConnectorError, match="HTTP 404"):
            await source.load(first)
    assert len(api.downloads()) == 1


async def test_an_answer_that_is_not_json_is_an_error_not_an_empty_source() -> None:
    api = FakeDocumentsApi()
    api.failures = [httpx.Response(200, html="<title>Request Blocked by WAF</title>")]

    with pytest.raises(ConnectorError, match="not JSON"):
        await fetch_all(make_connector(api))


async def test_stops_at_max_records_without_asking_for_more_pages() -> None:
    api = FakeDocumentsApi()

    records = await fetch_all(make_connector(api, max_records=2))

    assert [r.key.source_id for r in records] == ["32638295", "32516723"]
    assert len(api.searches()) == 1


async def test_asks_for_no_more_rows_than_max_records() -> None:
    api = FakeDocumentsApi()

    records = await fetch_all(make_connector(api, max_records=1, page_size=50))

    assert len(records) == 1
    assert api.searches()[0].url.params["rows"] == "1"


async def test_skips_an_entry_with_no_pdf(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeDocumentsApi()
    api.pages = one_page(entry("1"), entry("2", pdfurl=None), entry("3"))

    records = await fetch_all(make_connector(api))

    assert [r.key.source_id for r in records] == ["1", "3"]
    assert "Skipping Document 2: it has no PDF" in caplog.text


async def test_an_entry_repeated_on_the_next_page_is_yielded_once() -> None:
    """Documents added while paging push entries already seen onto the next page."""
    api = FakeDocumentsApi()
    second = json.loads((RECORDED / "kenya-os2.json").read_bytes())
    first_page = json.loads((RECORDED / "kenya-os0.json").read_bytes())
    second["documents"]["D32516723"] = first_page["documents"]["D32516723"]
    api.pages[2] = json.dumps(second).encode()

    records = await fetch_all(make_connector(api))

    assert [r.key.source_id for r in records] == ["32638295", "32516723", "32489636"]


def pipeline_over(api: FakeDocumentsApi) -> Pipeline:
    return Pipeline(
        connectors=[make_connector(api)],
        extractor=PdfExtractor(PdfExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)),
        sinks=[MemorySink(MemorySinkConfig())],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )


async def test_a_pipeline_downloads_each_pdf_only_while_its_fingerprint_is_new() -> None:
    api = FakeDocumentsApi()
    pipeline = pipeline_over(api)

    first = await pipeline.run()
    assert (first.ingested, first.failed) == (3, [])
    assert len(api.downloads()) == 3 * 2  # each PDF: the http link, then its https home

    second = await pipeline.run()
    assert second.skipped == 3
    assert len(api.downloads()) == 6  # nothing downloaded

    page = json.loads(api.pages[0])
    page["documents"]["D32516723"]["lupdate"] = "2026-12-01T00:00:00Z"
    api.pages[0] = json.dumps(page).encode()
    third = await pipeline.run()
    assert (third.skipped, third.same_content) == (2, 1)
    assert [r.url.path.rsplit("/", 1)[-1] for r in api.downloads()[6:]] == ["Big-Sisters.pdf"] * 2


async def test_search_filters_the_documents_by_their_metadata() -> None:
    pipeline = pipeline_over(FakeDocumentsApi())
    await pipeline.run()

    kenya = SearchFilters(countries=["Kenya"], document_types=["Policy Research Working Paper"])
    hits = await pipeline.search("Second page", k=10, filters=kenya)
    assert {hit.chunk.key.source_id for hit in hits} == {"32638295", "32516723", "32489636"}

    since_november = SearchFilters(date_from=date(2020, 11, 1))
    hits = await pipeline.search("Second page", k=10, filters=since_november)
    assert {hit.chunk.key.source_id for hit in hits} == {"32638295"}


def config_with(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "sources": [source],
        "extractor": {"type": "pdf"},
        "chunker": {"type": "fixed", "size": 200},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }


def test_the_config_asks_for_kenya_from_2020_on_50_documents() -> None:
    source = {
        "type": "documents_reports",
        "country": "Kenya",
        "start_date": "2020-01-01",
        "max_records": 50,
    }

    (connector,) = build_pipeline(config_with(source)).connectors

    assert isinstance(connector, DocumentsReportsConnector)
    assert connector.source == "documents-reports"
    assert connector.config.country == "Kenya"
    assert connector.config.start_date == date(2020, 1, 1)
    assert connector.config.max_records == 50


def test_a_misspelt_filter_is_refused() -> None:
    with pytest.raises(ConfigError, match="countries"):
        build_pipeline(config_with({"type": "documents_reports", "countries": "Kenya"}))


async def test_a_download_that_is_not_a_pdf_is_a_connector_error() -> None:
    """The firewall's block page can come with a 200: it must not reach the extractor."""
    api = FakeDocumentsApi()
    source = make_connector(api, min_interval=0)

    async with source:
        first = await anext(source.fetch())
        api.failures = [httpx.Response(200, html="<title>Request Blocked by WAF</title>")]
        with pytest.raises(ConnectorError, match="not a PDF"):
            await source.load(first)


async def test_skips_an_entry_the_document_schema_refuses(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeDocumentsApi()
    api.pages = one_page(entry("1"), entry("2", abstracts={"cdata!": 5}), entry("3"))

    records = await fetch_all(make_connector(api))

    assert [r.key.source_id for r in records] == ["1", "3"]
    assert "Skipping Document 2" in caplog.text


async def test_choices_are_the_catalogs_facets_spelled_as_it_spells_them() -> None:
    asked: list[httpx.Request] = []
    facets = {
        "count_exact": {"0": {"count": 9, "name": "Kenya"}, "1": {"count": 3, "name": "Viet Nam"}},
        "lang_exact": {"0": {"count": 12, "name": "English"}},
        "docty_exact": {"0": {"count": 5, "name": "Working Paper"}},
    }

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, json={"total": 12, "documents": {"facets": facets}})

    connector = DocumentsReportsConnector(
        DocumentsReportsConnectorConfig(), transport=httpx.MockTransport(handle)
    )
    async with connector_opened(connector):
        choices = await connector.choices()

    assert choices == {
        "country": ["Kenya", "Viet Nam"],
        "language": ["English"],
        "document_type": ["Working Paper"],
    }
    [request] = asked
    assert request.url.params["rows"] == "0", "facets only, no Documents"
    assert request.url.params["fct"] == "count_exact,lang_exact,docty_exact"


async def test_an_answer_without_facets_is_a_connector_error() -> None:
    connector = DocumentsReportsConnector(
        DocumentsReportsConnectorConfig(),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html>blocked</html>")),
    )
    async with connector_opened(connector):
        with pytest.raises(ConnectorError, match="facets"):
            await connector.choices()


@asynccontextmanager
async def connector_opened(connector: DocumentsReportsConnector) -> AsyncIterator[None]:
    await connector.open()
    try:
        yield
    finally:
        await connector.close()
