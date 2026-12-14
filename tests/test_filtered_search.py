"""Search narrows by the filter fields each Chunk copies from its Record."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from typing import Any

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.core import FilterFields, Provenance, Record, RecordKey, SearchFilters
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

TEXT = "Rural roads cut the travel time to the health post."

#: source id → the Source's metadata for it.
REPORTS: dict[str, dict[str, Any]] = {
    "kenya-en": {
        "country": "Kenya",
        "language": "English",
        "document_type": "Report",
        "date": "2021-03-01",
    },
    "kenya-fr": {
        "country": "Kenya",
        "language": "French",
        "document_type": "Report",
        "date": "2019-06-30",
    },
    "peru-en": {
        "country": "Peru",
        "language": "English",
        "document_type": "Brief",
        "date": "2022-01-15",
    },
    "untagged": {},
}


class Catalog:
    """A Source of Records that all say the same thing, with different metadata."""

    source = "catalog"

    async def fetch(self) -> AsyncIterator[Record]:
        for source_id, metadata in REPORTS.items():
            yield Record(
                key=RecordKey(source=self.source, source_id=source_id),
                content_ref=f"catalog://{source_id}",
                mime_type="text/plain",
                fingerprint="v1",
                metadata=metadata,
                provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="catalog"),
            )

    async def load(self, record: Record) -> bytes:
        return TEXT.encode()


def make_pipeline() -> Pipeline:
    return Pipeline(
        connectors=[Catalog()],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=FakeEmbedder(FakeEmbedderConfig()),
        sinks=[MemorySink(MemorySinkConfig())],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )


async def found(pipeline: Pipeline, filters: SearchFilters | None = None) -> set[str]:
    hits = await pipeline.search("rural roads", k=10, filters=filters)
    return {hit.chunk.key.source_id for hit in hits}


async def test_chunks_carry_their_records_filter_fields() -> None:
    async with make_pipeline() as pipeline:
        await pipeline.run()
        hits = await pipeline.search("rural roads", k=10)

    fields = {hit.chunk.key.source_id: hit.chunk.filters for hit in hits}
    assert fields["kenya-fr"] == FilterFields(
        country="Kenya", language="French", document_type="Report", date=date(2019, 6, 30)
    )
    assert fields["untagged"] == FilterFields()


async def test_search_without_filters_finds_every_record() -> None:
    async with make_pipeline() as pipeline:
        await pipeline.run()
        assert await found(pipeline) == set(REPORTS)


async def test_search_narrows_by_each_filter_field() -> None:
    async with make_pipeline() as pipeline:
        await pipeline.run()
        assert await found(pipeline, SearchFilters(countries=["Kenya"])) == {
            "kenya-en",
            "kenya-fr",
        }
        assert await found(pipeline, SearchFilters(languages=["French"])) == {"kenya-fr"}
        assert await found(pipeline, SearchFilters(document_types=["Brief"])) == {"peru-en"}
        assert await found(pipeline, SearchFilters(sources=["elsewhere"])) == set()
        assert await found(pipeline, SearchFilters(date_from=date(2021, 1, 1))) == {
            "kenya-en",
            "peru-en",
        }
        assert await found(pipeline, SearchFilters(date_to=date(2021, 12, 31))) == {
            "kenya-en",
            "kenya-fr",
        }


async def test_filters_combine_and_a_field_may_allow_several_values() -> None:
    async with make_pipeline() as pipeline:
        await pipeline.run()
        filters = SearchFilters(countries=["Kenya", "Peru"], languages=["English"])
        assert await found(pipeline, filters) == {"kenya-en", "peru-en"}
