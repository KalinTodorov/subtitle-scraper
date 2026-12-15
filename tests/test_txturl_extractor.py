"""The TxtUrlExtractor: a Document's text from the World Bank's own text file.

Runs against the same fake catalog as the connector's tests. A text link takes
two hops there: http → https on the same host, then on to documents1.
"""

from __future__ import annotations

import httpx
import pytest
from test_documents_reports_connector import (
    Clock,
    FakeDocumentsApi,
    Sleeps,
    fetch_all,
    make_connector,
    text_for,
)

from libai import build_pipeline
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.config import ConfigError
from libai.core import ExtractionError, Record
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.fallback import FallbackExtractor
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.txturl import TxtUrlExtractor, TxtUrlExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

TEXT_PATH = "/curated/en/384181603738785852/text/Big-Sisters.txt"


def make_extractor(
    api: FakeDocumentsApi, sleeps: Sleeps | None = None, **settings: object
) -> TxtUrlExtractor:
    return TxtUrlExtractor(
        TxtUrlExtractorConfig.model_validate({"min_interval": 0, **settings}),
        transport=api.transport,
        sleep=sleeps or Sleeps(),
        clock=Clock(),
    )


async def big_sisters(api: FakeDocumentsApi) -> Record:
    records = await fetch_all(make_connector(api))
    api.requests.clear()
    return next(r for r in records if r.key.source_id == "32516723")


async def test_reads_the_text_file_following_its_redirect_chain() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)

    async with make_extractor(api) as extractor:
        content = await extractor.extract(record, b"not a readable pdf")

    assert "".join(section.text for section in content.sections) == text_for(TEXT_PATH)
    assert [str(r.url) for r in api.requests] == [
        f"http://documents.worldbank.org{TEXT_PATH}",
        f"https://documents.worldbank.org{TEXT_PATH}",
        f"https://documents1.worldbank.org{TEXT_PATH}",
    ]


async def test_its_content_has_no_page_positions() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)

    async with make_extractor(api) as extractor:
        content = await extractor.extract(record, b"")

    assert [section.position.page for section in content.sections] == [None]
    assert content.sections[0].position.start == 0


async def test_a_record_with_no_text_link_is_an_extraction_error() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)
    record = record.model_copy(update={"metadata": {**record.metadata, "txt_url": None}})

    async with make_extractor(api) as extractor:
        with pytest.raises(ExtractionError, match="no text file"):
            await extractor.extract(record, b"")
    assert api.requests == []


async def test_a_missing_text_file_is_an_extraction_error_not_a_connector_one() -> None:
    """The Pipeline reports a StageError at the stage it names: here, extraction."""
    api = FakeDocumentsApi()
    record = await big_sisters(api)
    api.failures = [httpx.Response(404)]

    async with make_extractor(api) as extractor:
        with pytest.raises(ExtractionError, match="HTTP 404"):
            await extractor.extract(record, b"")


async def test_a_rate_limited_download_is_sent_again() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)
    api.failures = [httpx.Response(429, headers={"Retry-After": "3"})]
    sleeps = Sleeps()

    async with make_extractor(api, sleeps) as extractor:
        content = await extractor.extract(record, b"")

    assert content.sections[0].text == text_for(TEXT_PATH)
    assert sleeps.seconds == [3.0]


async def test_the_firewalls_block_page_is_an_error_not_the_documents_text() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)
    api.failures = [httpx.Response(200, html="<title>Request Blocked by WAF</title>")]

    async with make_extractor(api) as extractor:
        with pytest.raises(ExtractionError, match="not a text file"):
            await extractor.extract(record, b"")


async def test_a_document_whose_pdf_cannot_be_read_is_ingested_from_its_text() -> None:
    api = FakeDocumentsApi()
    api.damaged = {"Big-Sisters.pdf"}
    pipeline = Pipeline(
        connectors=[make_connector(api)],
        extractor=FallbackExtractor(PdfExtractor(PdfExtractorConfig()), make_extractor(api)),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)),
        sinks=[MemorySink(MemorySinkConfig())],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )

    report = await pipeline.run()

    assert (report.ingested, report.failed) == (3, [])
    hits = await pipeline.search("Big-Sisters.txt second line dash", k=10)
    from_text = [hit.chunk for hit in hits if hit.chunk.key.source_id == "32516723"]
    assert [chunk.text for chunk in from_text] == [text_for(TEXT_PATH)]
    assert [chunk.position.page for chunk in from_text] == [None]
    others = [hit.chunk for hit in hits if hit.chunk.key.source_id != "32516723"]
    assert others and all(chunk.position.page is not None for chunk in others)


def test_the_config_wraps_the_pdf_extractor_with_the_text_fallback() -> None:
    config = {
        "sources": [{"type": "documents_reports", "country": "Kenya"}],
        "extractor": {
            "type": "fallback",
            "primary": {"type": "pdf"},
            "secondary": {"type": "txturl", "min_interval": 2.0},
        },
        "chunker": {"type": "fixed", "size": 200},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }

    extractor = build_pipeline(config).extractor

    assert isinstance(extractor, FallbackExtractor)
    assert isinstance(extractor.primary, PdfExtractor)
    assert isinstance(extractor.secondary, TxtUrlExtractor)
    assert extractor.secondary.config.min_interval == 2.0


def test_a_fallback_needs_both_extractors() -> None:
    config = {
        "sources": [{"type": "files", "path": "."}],
        "extractor": {"type": "fallback", "primary": {"type": "pdf"}},
        "chunker": {"type": "fixed", "size": 200},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }

    with pytest.raises(ConfigError, match="secondary"):
        build_pipeline(config)


async def test_a_byte_order_mark_is_not_part_of_the_text() -> None:
    api = FakeDocumentsApi()
    record = await big_sisters(api)
    api.failures = [httpx.Response(200, content="﻿Big Sisters".encode())]

    async with make_extractor(api) as extractor:
        content = await extractor.extract(record, b"")

    assert content.sections[0].text == "Big Sisters"
