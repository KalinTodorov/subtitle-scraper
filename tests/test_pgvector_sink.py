"""The pgvector Sink, against a throwaway Postgres in Docker (testcontainers).

These tests need Docker running. Deselect them with `pytest -m "not postgres"`.
"""

from __future__ import annotations

from uuid import uuid4

import psycopg
import psycopg.sql
import pytest

from libai.core import (
    Chunk,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    FilterFields,
    Position,
    RecordKey,
    SearchFilters,
    SearchMode,
    Sink,
)
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.retrieval import Retriever
from libai.sinks.pgvector import PgVectorSink, PgVectorSinkConfig
from libai.testing import KeywordSearchableContract, SinkContract

pytestmark = pytest.mark.postgres


def fresh_sink(dsn: str, table: str | None = None) -> PgVectorSink:
    """A Sink on a table no other test uses, so every test starts empty."""
    name = table or f"chunks_{uuid4().hex[:12]}"
    return PgVectorSink(PgVectorSinkConfig(dsn=dsn, table=name))


class TestPgVectorSink(SinkContract, KeywordSearchableContract):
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


async def test_replacing_a_record_leaves_no_stale_keyword_matches(dsn: str) -> None:
    async with fresh_sink(dsn) as sink:
        await sink.replace(KEY, embedded(MODEL_A, "Gravel roads in Turkana."))
        await sink.replace(KEY, embedded(MODEL_A, "Solar kits in Marsabit."))

        assert await sink.search_text("turkana", 10) == []
        hits = await sink.search_text("marsabit", 10)
        assert [hit.chunk.text for hit in hits] == ["Solar kits in Marsabit."]

        await sink.replace(KEY, [])
        assert await sink.search_text("marsabit", 10) == []


async def test_words_in_any_language_match_as_written(dsn: str) -> None:
    """The `simple` configuration lowercases and keeps accents: no stemming, no stop words."""
    texts = {
        "fr": "Électrification rurale des villages.",
        "es": "Los caminos rurales de Perú.",
        "en": "The roads were rebuilt.",
    }
    async with fresh_sink(dsn) as sink:
        for name, text in texts.items():
            key = RecordKey(source="test", source_id=name)
            chunk = Chunk(key=key, ordinal=0, text=text, position=Position(start=0, end=len(text)))
            await sink.replace(
                key, [EmbeddedChunk(chunk=chunk, vector=(1.0, 0.0, 0.0), embedder=MODEL_A)]
            )

        async def found(query: str) -> list[str]:
            return [hit.chunk.key.source_id for hit in await sink.search_text(query, 10)]

        assert await found("ÉLECTRIFICATION") == ["fr"]
        assert await found("perú") == ["es"]
        assert await found("the") == ["en"], "no stop words: 'the' is a word like any other"
        assert await found("road") == [], "no stemming: 'road' does not match 'roads'"


async def test_a_table_from_before_keyword_search_gains_it_on_opening(dsn: str) -> None:
    table = f"chunks_{uuid4().hex[:12]}"
    async with fresh_sink(dsn, table) as sink:
        await sink.replace(KEY, embedded(MODEL_A, "Rural roads in Kenya."))
    with psycopg.connect(dsn, autocommit=True) as connection:  # as the table used to be
        connection.execute(
            psycopg.sql.SQL("ALTER TABLE {} DROP COLUMN terms, DROP COLUMN words").format(
                psycopg.sql.Identifier(table)
            )
        )

    async with fresh_sink(dsn, table) as reopened:
        hits = await reopened.search_text("kenya", 10)
        assert [hit.chunk.text for hit in hits] == ["Rural roads in Kenya."]


async def test_hybrid_search_filters_both_semantic_and_keyword_candidates(dsn: str) -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    texts = {
        "kenya-roads": ("Kenya", "Rural roads cut travel time to the clinic."),
        "kenya-grid": ("Kenya", "Villages were connected to the power grid."),
        "peru-code": ("Peru", "The board approved P174921 for rural roads."),
        "peru-roads": ("Peru", "Rural roads and travel time in the Andes."),
    }
    async with fresh_sink(dsn) as sink, embedder:
        for name, (country, text) in texts.items():
            key = RecordKey(source="test", source_id=name)
            chunk = Chunk(
                key=key,
                ordinal=0,
                text=text,
                position=Position(start=0, end=len(text)),
                filters=FilterFields(country=country),
            )
            [vector] = await embedder.embed_documents([text])
            item = EmbeddedChunk(chunk=chunk, vector=vector, embedder=embedder.identity)
            await sink.replace(key, [item])
        retriever = Retriever(embedder=embedder, sinks=[sink])
        assert retriever.default_mode is SearchMode.HYBRID

        async def found(filters: SearchFilters | None) -> set[str]:
            hits = await retriever.search("rural roads P174921", k=10, filters=filters)
            return {hit.chunk.key.source_id for hit in hits}

        assert {"peru-code", "peru-roads"} <= await found(None)
        assert await found(SearchFilters(countries=["Kenya"])) <= {"kenya-roads", "kenya-grid"}
        assert "kenya-roads" in await found(SearchFilters(countries=["Kenya"]))
