"""Records processed concurrently, up to the limit set in YAML, with the same results."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import pytest

from libai import build_pipeline
from libai.config import CONNECTORS, EMBEDDERS, EXTRACTORS
from libai.core import (
    BaseComponent,
    ComponentConfig,
    Content,
    PipelineEvent,
    Provenance,
    Record,
    RecordKey,
    SearchHit,
    SearchMode,
    StageError,
)
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.report import RunReport

FIXTURES = Path(__file__).parent / "fixtures"
QUERIES = ["boro rice harvest", "girls secondary school enrolment stipend", "health post road"]


class SlowTextExtractor(TextExtractor):
    """Reads text slowly, as a PDF parser or a download would, and counts who is inside."""

    inside = 0
    most_inside = 0

    async def extract(self, record: Record, payload: bytes) -> Content:
        cls = SlowTextExtractor
        cls.inside += 1
        cls.most_inside = max(cls.most_inside, cls.inside)
        try:
            await asyncio.sleep(0.02)
            return await super().extract(record, payload)
        finally:
            cls.inside -= 1


class CallCountingEmbedder(FakeEmbedder):
    """Keeps how many texts each `embed_documents` call was given.

    Unlike the fake embedder, it yields to the event loop while it embeds, as a
    model in a thread or an API does, so concurrent Records can join a batch.
    """

    calls: ClassVar[list[int]] = []

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        CallCountingEmbedder.calls.append(len(texts))
        await asyncio.sleep(0.005)
        return await super().embed_documents(texts)


@pytest.fixture
def test_components() -> Iterator[None]:
    SlowTextExtractor.inside = SlowTextExtractor.most_inside = 0
    CallCountingEmbedder.calls = []
    EXTRACTORS.register("slow_text", TextExtractorConfig, SlowTextExtractor)
    EMBEDDERS.register("call_counting", FakeEmbedderConfig, CallCountingEmbedder)
    yield
    EXTRACTORS.unregister("slow_text")
    EMBEDDERS.unregister("call_counting")


def make_config(concurrency: int) -> dict[str, object]:
    return {
        "concurrency": concurrency,
        "sources": [
            {"type": "files", "name": "docs", "path": str(FIXTURES / "docs")},
            # chart.png has no extractor: a Failed Record among the others.
            {"type": "files", "name": "mixed", "path": str(FIXTURES / "mixed"), "pattern": "*"},
        ],
        "extractor": {
            "type": "router",
            "routes": {"text/plain": {"type": "text"}, "application/pdf": {"type": "pdf"}},
        },
        "chunker": {"type": "recursive", "max_tokens": 40, "overlap": 5},
        "embedder": {"type": "call_counting", "dimensions": 128},
        "sinks": [{"type": "memory"}],
        "state": {"type": "memory"},
    }


def outcome(report: RunReport) -> tuple[object, ...]:
    failed = sorted((str(f.key), f.stage, f.reason) for f in report.failed)
    return report.records, report.ingested, report.chunks, failed


async def run_and_search(concurrency: int) -> tuple[tuple[object, ...], list[list[SearchHit]]]:
    """What a run did, and every Chunk each query finds, with its score."""
    pipeline = build_pipeline(make_config(concurrency))
    CallCountingEmbedder.calls = []
    async with pipeline:
        report = await pipeline.run()
        if concurrency > 1:  # the vectors compared include some embedded in combined batches
            assert len(CallCountingEmbedder.calls) < report.ingested
        # The same vectors give the same scores. Ties come back in the order the
        # Records were written, which concurrency changes: hits are compared by Chunk.
        # Semantic mode, because the vectors are what is compared: a hybrid score is
        # rank-based, so a tie's write order would change it.
        hits = [
            sorted(
                await pipeline.search(query, k=1000, mode=SearchMode.SEMANTIC),
                key=lambda hit: (str(hit.chunk.key), hit.chunk.ordinal),
            )
            for query in QUERIES
        ]
    assert report.failed, "the comparison should cover a Failed Record"
    return outcome(report), hits


@pytest.mark.usefixtures("test_components")
async def test_concurrency_1_and_4_give_identical_results() -> None:
    assert await run_and_search(1) == await run_and_search(4)


def ingest_files(folder: Path, files: int, concurrency: int) -> RunReport:
    folder.mkdir()
    for n in range(files):
        (folder / f"note{n}.txt").write_text(f"Note {n} about rice, roads and schools.", "utf-8")
    pipeline = build_pipeline(
        {
            "concurrency": concurrency,
            "sources": [{"type": "files", "name": "notes", "path": str(folder)}],
            "extractor": {"type": "slow_text"},
            "chunker": {"type": "fixed", "size": 200},
            "embedder": {"type": "call_counting", "dimensions": 32},
            "sinks": [{"type": "memory"}],
        }
    )
    return pipeline.run_sync()


@pytest.mark.usefixtures("test_components")
def test_no_more_records_than_the_limit_are_in_progress_at_once(tmp_path: Path) -> None:
    report = ingest_files(tmp_path / "notes", files=8, concurrency=3)

    assert report.ingested == 8
    assert SlowTextExtractor.most_inside == 3


@pytest.mark.usefixtures("test_components")
def test_the_embedder_gets_the_texts_of_concurrent_records_together(tmp_path: Path) -> None:
    report = ingest_files(tmp_path / "notes", files=8, concurrency=4)

    assert report.chunks == 8  # one Chunk per note
    assert sum(CallCountingEmbedder.calls) == 8
    assert len(CallCountingEmbedder.calls) < 8
    assert max(CallCountingEmbedder.calls) > 1


class TwiceConnector(BaseComponent[ComponentConfig]):
    """Yields one Record twice, as a catalog paged while it changes can.

    The first copy is older and loads slowly, so concurrently it would finish last.
    """

    @property
    def source(self) -> str:
        return "twice"

    async def fetch(self) -> AsyncIterator[Record]:
        for version in ("old", "new"):
            yield Record(
                key=RecordKey(source="twice", source_id="note"),
                content_ref=version,
                mime_type="text/plain",
                fingerprint=version,
                provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="test"),
            )

    async def load(self, record: Record) -> bytes:
        if record.content_ref == "old":
            await asyncio.sleep(0.05)
            return b"rice harvest"
        return b"school stipend"


@pytest.fixture
def twice_connector() -> Iterator[None]:
    CONNECTORS.register("twice", ComponentConfig, TwiceConnector)
    yield
    CONNECTORS.unregister("twice")


@pytest.mark.usefixtures("twice_connector")
async def test_a_record_yielded_twice_ends_as_its_last_copy_whatever_the_concurrency() -> None:
    pipeline = build_pipeline(
        {
            "concurrency": 2,
            "sources": [{"type": "twice"}],
            "extractor": {"type": "text"},
            "chunker": {"type": "fixed", "size": 200},
            "embedder": {"type": "fake", "dimensions": 64},
            "sinks": [{"type": "memory"}],
        }
    )
    async with pipeline:
        await pipeline.run()
        [hit] = await pipeline.search("anything", k=5)

    assert hit.chunk.text == "school stipend"


class SlowObserver:
    """Takes a while over each event, so a Record can be cancelled while it is told."""

    def __init__(self) -> None:
        self.events: list[PipelineEvent] = []

    async def notify(self, event: PipelineEvent) -> None:
        await asyncio.sleep(0.01)
        self.events.append(event)


async def test_records_cancelled_by_fail_fast_leave_every_observer_with_the_same_events() -> None:
    pipeline = build_pipeline({**make_config(4), "embedder": {"type": "fake"}})
    observer = SlowObserver()
    async with pipeline:
        with pytest.raises(StageError):
            await pipeline.run(observers=[observer], fail_fast=True)
        [run_id] = {event.run_id for event in observer.events}
        kept = await pipeline.events(run_id)

    assert observer.events == list(kept)
