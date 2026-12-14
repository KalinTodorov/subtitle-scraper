"""The pgvector Sink, against a throwaway Postgres in Docker (testcontainers).

These tests need Docker running. Deselect them with `pytest -m "not postgres"`.
"""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import pytest
from testcontainers.community.postgres import PostgresContainer

from libai.core import (
    Chunk,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    Position,
    RecordKey,
    Sink,
)
from libai.sinks.pgvector import PgVectorSink, PgVectorSinkConfig
from libai.testing import SinkContract

pytestmark = pytest.mark.postgres

IMAGE = "pgvector/pgvector:pg17"


@pytest.fixture(scope="session")
def dsn() -> Iterator[str]:
    with PostgresContainer(IMAGE, driver=None) as postgres:
        yield postgres.get_connection_url()


def fresh_sink(dsn: str, table: str | None = None) -> PgVectorSink:
    """A Sink on a table no other test uses, so every test starts empty."""
    name = table or f"chunks_{uuid4().hex[:12]}"
    return PgVectorSink(PgVectorSinkConfig(dsn=dsn, table=name))


class TestPgVectorSink(SinkContract):
    @pytest.fixture
    def sink(self, dsn: str) -> Sink:
        return fresh_sink(dsn)


MODEL_A = EmbedderIdentity(provider="test", model="model-a", dimensions=3)
MODEL_B = EmbedderIdentity(provider="test", model="model-b", dimensions=3)
KEY = RecordKey(source="test", source_id="record-1")


def embedded(identity: EmbedderIdentity, text: str = "rural roads") -> list[EmbeddedChunk]:
    chunk = Chunk(key=KEY, ordinal=0, text=text, position=Position(start=0, end=len(text)))
    vector = (1.0,) + (0.0,) * (identity.dimensions - 1)
    return [EmbeddedChunk(chunk=chunk, vector=vector, embedder=identity)]


async def test_the_embedder_binding_survives_reopening(dsn: str) -> None:
    table = f"chunks_{uuid4().hex[:12]}"
    async with fresh_sink(dsn, table) as sink:
        await sink.replace(KEY, embedded(MODEL_A))

    async with fresh_sink(dsn, table) as reopened:
        with pytest.raises(EmbedderMismatchError, match="model-a"):
            await reopened.replace(KEY, embedded(MODEL_B))
        with pytest.raises(EmbedderMismatchError, match="model-a"):
            await reopened.search([1.0, 0.0, 0.0], 1, embedder=MODEL_B)
        hits = await reopened.search([1.0, 0.0, 0.0], 1, embedder=MODEL_A)
        assert [hit.chunk.text for hit in hits] == ["rural roads"]


async def test_an_emptied_index_stays_bound(dsn: str) -> None:
    async with fresh_sink(dsn) as sink:
        await sink.replace(KEY, embedded(MODEL_A))
        await sink.replace(KEY, [])
        with pytest.raises(EmbedderMismatchError):
            await sink.replace(KEY, embedded(MODEL_B))


async def test_each_table_is_bound_to_its_own_embedder(dsn: str) -> None:
    async with fresh_sink(dsn) as first, fresh_sink(dsn) as second:
        await first.replace(KEY, embedded(MODEL_A))
        await second.replace(KEY, embedded(MODEL_B))
        assert await second.search([1.0, 0.0, 0.0], 1, embedder=MODEL_B)


async def test_the_vector_column_is_as_wide_as_the_embedders_vectors(dsn: str) -> None:
    wide = EmbedderIdentity(provider="test", model="model-a", dimensions=5)
    async with fresh_sink(dsn) as narrow, fresh_sink(dsn) as other:
        await narrow.replace(KEY, embedded(MODEL_A))
        await other.replace(KEY, embedded(wide))
        hits = await other.search([1.0, 0.0, 0.0, 0.0, 0.0], 1, embedder=wide)
        assert hits[0].score == pytest.approx(1.0)


async def test_searching_an_index_nothing_was_written_to_finds_nothing(dsn: str) -> None:
    async with fresh_sink(dsn) as sink:
        assert await sink.search([1.0, 0.0, 0.0], 5, embedder=MODEL_A) == []


async def test_a_binding_made_by_another_process_after_opening_is_seen(dsn: str) -> None:
    table = f"chunks_{uuid4().hex[:12]}"
    async with fresh_sink(dsn, table) as early, fresh_sink(dsn, table) as other:
        await other.replace(KEY, embedded(MODEL_A))  # bound after `early` opened

        with pytest.raises(EmbedderMismatchError):
            await early.search([1.0, 0.0, 0.0], 1, embedder=MODEL_B)
        await early.replace(KEY, [])  # a removal must not be skipped as "nothing bound"
        assert await other.search([1.0, 0.0, 0.0], 1, embedder=MODEL_A) == []
