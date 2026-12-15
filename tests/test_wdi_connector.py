"""The WDI indicator connector, against a fake API serving recorded responses.

`tests/fixtures/wdi/` holds two pages of the real Indicators API's answer for
the World Development Indicators (source 2), two indicators a page. The header
of each was edited to say there are three indicators in all, and the second
page cut to one, so the Source ends there.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from metadataschemas.indicator_schema import TimeseriesSchema
from test_documents_reports_connector import FakeDocumentsApi

from libai import build_pipeline
from libai.config import CONNECTORS
from libai.connectors.documents_reports import (
    DocumentsReportsConnector,
    DocumentsReportsConnectorConfig,
)
from libai.connectors.wdi import WdiIndicatorConnector, WdiIndicatorConnectorConfig
from libai.core import Connector, ConnectorError, FilterFields, Record, SearchFilters
from libai.testing import ConnectorContract

RECORDED = Path(__file__).parent / "fixtures" / "wdi"
API = "https://api.worldbank.org/v2"


class FakeWdiApi:
    """The indicator list of one source, a page at a time (recorded pages, by `page`)."""

    def __init__(self) -> None:
        self.pages: dict[int, bytes] = {
            1: (RECORDED / "wdi-page1.json").read_bytes(),
            2: (RECORDED / "wdi-page2.json").read_bytes(),
        }
        self.requests: list[httpx.Request] = []
        #: Answers that come before the real one, one per request: for failures.
        self.failures: list[httpx.Response] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.failures:
            return self.failures.pop(0)
        if request.url.path != "/v2/source/2/indicator":
            return httpx.Response(404)
        number = int(request.url.params.get("page", "1"))
        page = self.pages.get(number)
        if page is None:  # past the end, the API answers with an empty list
            return httpx.Response(200, json=[{"page": number, "pages": 2, "total": 3}, []])
        return httpx.Response(200, content=page)


class Sleeps:
    """Stands in for asyncio.sleep: records each wait instead of waiting."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def make_connector(
    api: FakeWdiApi, sleeps: Sleeps | None = None, **settings: object
) -> WdiIndicatorConnector:
    config = WdiIndicatorConnectorConfig.model_validate({"page_size": 2, **settings})
    return WdiIndicatorConnector(
        config, transport=api.transport, sleep=sleeps or Sleeps(), clock=lambda: 0.0
    )


class TestWdiIndicatorConnector(ConnectorContract):
    @pytest.fixture
    def connector(self) -> Connector:
        return make_connector(FakeWdiApi())


async def fetch_all(source: WdiIndicatorConnector) -> list[Record]:
    async with source:
        return [record async for record in source.fetch()]


async def test_yields_one_record_per_indicator_keyed_by_its_code() -> None:
    records = await fetch_all(make_connector(FakeWdiApi()))

    assert [(r.key.source, r.key.source_id) for r in records] == [
        ("wdi-indicators", "AG.CON.FERT.PT.ZS"),
        ("wdi-indicators", "AG.CON.FERT.ZS"),
        ("wdi-indicators", "AG.LND.AGRI.K2"),
    ]


async def test_asks_for_the_indicators_of_one_database_a_page_at_a_time() -> None:
    api = FakeWdiApi()

    await fetch_all(make_connector(api, database=2))

    assert [str(r.url.copy_with(query=None)) for r in api.requests] == [
        f"{API}/source/2/indicator",
        f"{API}/source/2/indicator",
    ]
    assert [dict(r.url.params) for r in api.requests] == [
        {"format": "json", "per_page": "2", "page": "1"},
        {"format": "json", "per_page": "2", "page": "2"},
    ]


async def test_load_gives_the_indicators_text_without_asking_the_api_again() -> None:
    api = FakeWdiApi()
    source = make_connector(api)

    async with source:
        third = [record async for record in source.fetch()][2]
        payload = await source.load(third)

    assert len(api.requests) == 2  # the two pages of the list, nothing more
    text = payload.decode()
    assert text.startswith("Agricultural land (sq. km)\nIndicator AG.LND.AGRI.K2\n")
    assert "Topics: Agriculture & Rural Development; Climate Change\n" in text
    assert "Agricultural land refers to the land area that is arable" in text
    assert text.endswith(
        "Source: FAO electronic files and web site, Food and Agriculture Organization of the"
        " United Nations (FAO), publisher: Food and Agriculture Organization of the United"
        " Nations (FAO)\n"
    )


def edit_entry(api: FakeWdiApi, page: int, index: int, **fields: Any) -> None:
    """Change one indicator in the API's answer, as a new WDI release would."""
    body = json.loads(api.pages[page])
    body[1][index].update(fields)
    api.pages[page] = json.dumps(body).encode()


async def test_the_fingerprint_changes_only_with_the_indicators_entry() -> None:
    """The API gives no date per indicator, so the Fingerprint is a hash of its entry."""
    api = FakeWdiApi()
    before = [r.fingerprint for r in await fetch_all(make_connector(api))]

    edit_entry(api, 2, 0, topics=[{"id": "19", "value": "Climate Change"}])
    after = [r.fingerprint for r in await fetch_all(make_connector(api))]

    assert all(before) and len(set(before)) == 3
    assert after[:2] == before[:2]
    assert after[2] != before[2]


async def test_metadata_describes_the_indicator() -> None:
    *_, land = await fetch_all(make_connector(FakeWdiApi()))

    assert land.metadata["name"] == "Agricultural land (sq. km)"
    assert land.metadata["topics"] == ["Agriculture & Rural Development", "Climate Change"]
    assert land.metadata["database"] == "World Development Indicators"
    assert land.metadata["url"] == "https://data.worldbank.org/indicator/AG.LND.AGRI.K2"
    # The API answers in English; an indicator is about no one country or date.
    assert FilterFields.from_record(land) == FilterFields(language="English")


async def test_attaches_typed_timeseries_schema_metadata() -> None:
    *_, land = await fetch_all(make_connector(FakeWdiApi()))

    schema = land.metadata["schema_metadata"]
    assert isinstance(schema, TimeseriesSchema)
    series = schema.series_description
    assert series.idno == "AG.LND.AGRI.K2"
    assert series.name == "Agricultural land (sq. km)"
    assert series.definition_long.startswith("Agricultural land refers to the land area")
    assert [(t.id, t.name) for t in series.topics] == [
        ("1", "Agriculture & Rural Development"),
        ("19", "Climate Change"),
    ]
    assert [(d.id, d.name) for d in series.databases] == [("2", "World Development Indicators")]
    assert [s.name for s in series.sources] == [
        "FAO electronic files and web site, Food and Agriculture Organization of the United"
        " Nations (FAO), publisher: Food and Agriculture Organization of the United Nations (FAO)"
    ]
    assert series.measurement_unit is None  # WDI leaves `unit` empty
    assert [(lang.name, lang.code) for lang in series.languages] == [("English", "en")]


async def test_an_error_message_from_the_api_is_an_error_not_an_empty_source() -> None:
    """Asked for a database that does not exist, the API says so with a 200."""
    api = FakeWdiApi()
    message = {
        "id": "120",
        "key": "Invalid value",
        "value": "The provided parameter value is not valid",
    }
    api.failures = [httpx.Response(200, json=[{"message": [message]}])]

    with pytest.raises(ConnectorError, match="Invalid value: The provided parameter value"):
        await fetch_all(make_connector(api))


async def test_an_answer_that_is_not_json_is_an_error() -> None:
    api = FakeWdiApi()
    api.failures = [httpx.Response(200, html="<title>Request Blocked by WAF</title>")]

    with pytest.raises(ConnectorError, match="not JSON"):
        await fetch_all(make_connector(api))


async def test_stops_at_max_records_without_asking_for_more_pages() -> None:
    api = FakeWdiApi()

    records = await fetch_all(make_connector(api, max_records=2))

    assert [r.key.source_id for r in records] == ["AG.CON.FERT.PT.ZS", "AG.CON.FERT.ZS"]
    assert len(api.requests) == 1


async def test_asks_for_no_more_indicators_than_max_records() -> None:
    api = FakeWdiApi()

    records = await fetch_all(make_connector(api, max_records=1, page_size=1000))

    assert len(records) == 1
    assert api.requests[0].url.params["per_page"] == "1"


async def test_an_indicator_repeated_on_the_next_page_is_yielded_once() -> None:
    api = FakeWdiApi()
    first_page = json.loads(api.pages[1])
    second_page = json.loads(api.pages[2])
    second_page[1].insert(0, first_page[1][1])
    api.pages[2] = json.dumps(second_page).encode()

    records = await fetch_all(make_connector(api))

    assert [r.key.source_id for r in records] == [
        "AG.CON.FERT.PT.ZS",
        "AG.CON.FERT.ZS",
        "AG.LND.AGRI.K2",
    ]


async def test_skips_an_entry_that_cannot_be_a_record(caplog: pytest.LogCaptureFixture) -> None:
    api = FakeWdiApi()
    edit_entry(api, 1, 0, id="")
    edit_entry(api, 1, 1, source={"id": ["2"], "value": "WDI"})  # TimeseriesSchema refuses it

    records = await fetch_all(make_connector(api))

    assert [r.key.source_id for r in records] == ["AG.LND.AGRI.K2"]
    assert "Skipping an indicator with no id" in caplog.text
    assert "Skipping indicator AG.CON.FERT.ZS" in caplog.text


@pytest.fixture
def recorded_wdi() -> Iterator[FakeWdiApi]:
    """A `wdi_recorded` source type: the real connector, talking to the fake API."""
    api = FakeWdiApi()
    CONNECTORS.register(
        "wdi_recorded",
        WdiIndicatorConnectorConfig,
        lambda config: WdiIndicatorConnector(
            config, transport=api.transport, sleep=Sleeps(), clock=lambda: 0.0
        ),
    )
    yield api
    CONNECTORS.unregister("wdi_recorded")


@pytest.fixture
def recorded_documents() -> Iterator[FakeDocumentsApi]:
    """A `documents_recorded` source type: Documents & Reports, from ticket 13's fake API."""
    api = FakeDocumentsApi()
    CONNECTORS.register(
        "documents_recorded",
        DocumentsReportsConnectorConfig,
        lambda config: DocumentsReportsConnector(
            config, transport=api.transport, sleep=Sleeps(), clock=lambda: 0.0
        ),
    )
    yield api
    CONNECTORS.unregister("documents_recorded")


def indicators_and_documents() -> dict[str, Any]:
    return {
        "sources": [
            {"type": "wdi_recorded", "page_size": 2},
            {"type": "documents_recorded", "page_size": 2, "min_interval": 0},
        ],
        "extractor": {
            "type": "router",
            "routes": {
                "application/pdf": {"type": "pdf"},
                "text/x-wdi-indicator": {"type": "text"},
            },
        },
        "chunker": {
            "type": "router",
            "routes": {"text/x-wdi-indicator": {"type": "whole", "max_tokens": 512}},
            "default": {"type": "recursive", "max_tokens": 200, "overlap": 0},
        },
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }


async def test_indicators_are_one_chunk_each_searchable_beside_documents(
    recorded_wdi: FakeWdiApi, recorded_documents: FakeDocumentsApi
) -> None:
    pipeline = build_pipeline(indicators_and_documents())

    report = await pipeline.run()
    assert (report.ingested, report.failed) == (3 + 3, [])

    hits = await pipeline.search("agricultural land arable crops pasture", k=50)
    by_source: dict[str, list[str]] = {}
    for hit in hits:
        by_source.setdefault(hit.chunk.key.source, []).append(hit.chunk.key.source_id)
    # The WholeRecordChunker gave each indicator one Chunk, beside the Documents' Chunks.
    assert sorted(by_source["wdi-indicators"]) == [
        "AG.CON.FERT.PT.ZS",
        "AG.CON.FERT.ZS",
        "AG.LND.AGRI.K2",
    ]
    assert set(by_source["documents-reports"]) == {"32638295", "32516723", "32489636"}
    assert hits[0].chunk.key.source_id == "AG.LND.AGRI.K2"
    assert hits[0].chunk.text.startswith("Agricultural land (sq. km)\nIndicator AG.LND.AGRI.K2")

    only_documents = SearchFilters(sources=["documents-reports"])
    hits = await pipeline.search("agricultural land", k=50, filters=only_documents)
    assert {hit.chunk.key.source for hit in hits} == {"documents-reports"}


async def test_a_pipeline_reingests_only_the_indicators_whose_entry_changed(
    recorded_wdi: FakeWdiApi, recorded_documents: FakeDocumentsApi
) -> None:
    pipeline = build_pipeline(indicators_and_documents())
    await pipeline.run()

    unchanged = await pipeline.run()
    assert (unchanged.skipped, unchanged.ingested) == (6, 0)

    edit_entry(recorded_wdi, 1, 1, sourceNote="A new definition of fertilizer consumption.")
    changed = await pipeline.run()
    assert (changed.skipped, changed.ingested) == (5, 1)
    hits = await pipeline.search("new definition of fertilizer", k=1)
    assert hits[0].chunk.key.source_id == "AG.CON.FERT.ZS"
    assert "A new definition of fertilizer consumption." in hits[0].chunk.text


def test_the_config_names_the_wdi_source_type() -> None:
    config = {
        "sources": [{"type": "wdi", "max_records": 100}],
        "extractor": {"type": "text"},
        "chunker": {"type": "whole"},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }

    (connector,) = build_pipeline(config).connectors

    assert isinstance(connector, WdiIndicatorConnector)
    assert connector.source == "wdi-indicators"
    assert connector.config.database == 2
    assert connector.config.max_records == 100
