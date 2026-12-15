"""The Neo4j Sink, against a throwaway Neo4j in Docker (testcontainers).

These tests need Docker running. Deselect them with `pytest -m "not neo4j"`.
They read the graph back with Cypher, through a driver of their own: a graph
is read by querying it, which is what the Sink is for.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any

import pytest
from neo4j import Driver, GraphDatabase

from libai.core import (
    Chunk,
    EmbeddedChunk,
    EmbedderIdentity,
    FilterFields,
    Position,
    Provenance,
    Record,
    RecordKey,
    Sink,
)
from libai.sinks.neo4j import Neo4jSink, Neo4jSinkConfig
from libai.testing import SinkContract

pytestmark = pytest.mark.neo4j


@pytest.fixture
def graph(neo4j_server: tuple[str, str, str]) -> Iterator[Driver]:
    """A driver on an emptied database, so every test starts with no graph."""
    uri, user, password = neo4j_server
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n")
        yield driver


def make_sink(neo4j_server: tuple[str, str, str]) -> Neo4jSink:
    uri, user, password = neo4j_server
    return Neo4jSink(Neo4jSinkConfig(uri=uri, user=user, password=password))


@pytest.fixture
def sink(neo4j_server: tuple[str, str, str], graph: Driver) -> Neo4jSink:
    return make_sink(neo4j_server)


def stored(graph: Driver, key: RecordKey) -> list[Chunk]:
    """The Chunks the graph holds for this Record, in ordinal order."""
    rows, _, _ = graph.execute_query(
        """
        MATCH (c:Chunk)-[:PART_OF]->(r:Record {key: $key})
        RETURN r.source AS source, r.source_id AS source_id, c.ordinal AS ordinal,
               c.text AS text, c.position AS position, r.country AS country,
               r.language AS language, r.document_type AS document_type, r.date AS date
        ORDER BY c.ordinal
        """,
        key=str(key),
    )
    return [
        Chunk(
            key=RecordKey(source=row["source"], source_id=row["source_id"]),
            ordinal=row["ordinal"],
            text=row["text"],
            position=Position.model_validate_json(row["position"]),
            filters=FilterFields(
                country=row["country"],
                language=row["language"],
                document_type=row["document_type"],
                date=row["date"].to_native() if row["date"] is not None else None,
            ),
        )
        for row in rows
    ]


class TestNeo4jSink(SinkContract):
    holds_vectors = False

    @pytest.fixture
    def sink(self, neo4j_server: tuple[str, str, str], graph: Driver) -> Sink:
        self.graph = graph
        return make_sink(neo4j_server)

    async def stored_chunks(
        self, sink: Sink, key: RecordKey, dimensions: int, model: str = "model-a"
    ) -> list[Chunk]:
        return stored(self.graph, key)


MODEL = EmbedderIdentity(provider="test", model="model-a", dimensions=2)


def document(source_id: str, **metadata: Any) -> Record:
    """A World Bank Document as the DocumentsReportsConnector makes one."""
    return Record(
        key=RecordKey(source="documents-reports", source_id=source_id),
        content_ref=f"https://documents.worldbank.org/{source_id}.pdf",
        mime_type="application/pdf",
        metadata={"title": f"Document {source_id}", **metadata},
        provenance=Provenance(fetched_at=datetime(2026, 1, 1, tzinfo=UTC), fetched_by="test"),
    )


def chunks_of(record: Record, *texts: str) -> list[EmbeddedChunk]:
    filters = FilterFields.from_record(record)
    return [
        EmbeddedChunk(
            chunk=Chunk(
                key=record.key,
                ordinal=ordinal,
                text=text,
                position=Position(page=ordinal + 1),
                filters=filters,
            ),
            vector=(1.0, 0.0),
            embedder=MODEL,
        )
        for ordinal, text in enumerate(texts)
    ]


def neighbours(graph: Driver, record: Record) -> set[tuple[str, str]]:
    """What the Record links to: (relationship type, the neighbour's name, id or number)."""
    rows, _, _ = graph.execute_query(
        """
        MATCH (:Record {key: $key})-[link]->(n)
        RETURN type(link) AS link, coalesce(n.name, n.id, n.number) AS name
        """,
        key=str(record.key),
    )
    return {(row["link"], row["name"]) for row in rows}


def count(graph: Driver, pattern: str) -> int:
    rows, _, _ = graph.execute_query(f"MATCH {pattern} RETURN count(*) AS n")
    return int(rows[0]["n"])


KENYA_ROADS = document(
    "1",
    country="Kenya",
    countries=["Kenya", "Uganda"],
    language="English",
    document_type="Project Paper",
    date=date(2021, 3, 1),
    report_number="PAD123",
    volume=1,
    volumes=2,
    url="http://documents.worldbank.org/curated/en/1",
    project_ids=["P163980"],
    topics=["Transport", "Urban Development"],
)


async def test_a_document_links_to_its_countries_projects_topics_and_report(
    sink: Neo4jSink, graph: Driver
) -> None:
    async with sink:
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads", "Bridges"))

    assert neighbours(graph, KENYA_ROADS) == {
        ("ABOUT", "Kenya"),
        ("ABOUT", "Uganda"),
        ("FROM_PROJECT", "P163980"),
        ("ON_TOPIC", "Transport"),
        ("ON_TOPIC", "Urban Development"),
        ("VOLUME_OF", "PAD123"),
    }
    assert [c.text for c in stored(graph, KENYA_ROADS.key)] == ["Rural roads", "Bridges"]
    rows, _, _ = graph.execute_query(
        "MATCH (r:Record {key: $key}) RETURN r.title AS title, r.volume AS volume, r.url AS url",
        key=str(KENYA_ROADS.key),
    )
    assert dict(rows[0]) == {
        "title": "Document 1",
        "volume": 1,
        "url": "http://documents.worldbank.org/curated/en/1",
    }


async def test_the_documents_of_one_report_meet_at_it(sink: Neo4jSink, graph: Driver) -> None:
    second_volume = document("2", report_number="PAD123", volume=2, countries=["Kenya"])
    other_report = document("3", report_number="WPS9488", countries=["Kenya"])
    async with sink:
        for record in (KENYA_ROADS, second_volume, other_report):
            await sink.replace_record(record, chunks_of(record, "text"))

    rows, _, _ = graph.execute_query(
        """
        MATCH (a:Record {key: $key})-[:VOLUME_OF]->(:Report)<-[:VOLUME_OF]-(b:Record)
        RETURN b.source_id AS other
        """,
        key=str(KENYA_ROADS.key),
    )
    assert [row["other"] for row in rows] == ["2"]
    assert count(graph, "(:Country {name: 'Kenya'})") == 1, "a Country is one node, shared"


async def test_replacing_a_record_again_changes_nothing(sink: Neo4jSink, graph: Driver) -> None:
    async with sink:
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads", "Bridges"))
        once = (count(graph, "(n)"), count(graph, "()-[l]->()"))
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads", "Bridges"))

    assert (count(graph, "(n)"), count(graph, "()-[l]->()")) == once


async def test_changed_metadata_drops_the_old_links_and_neighbours_nothing_else_uses(
    sink: Neo4jSink, graph: Driver
) -> None:
    neighbour = document("2", countries=["Uganda"], topics=["Transport"])
    moved = document("1", countries=["Peru"], project_ids=["P999999"])
    async with sink:
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads"))
        await sink.replace_record(neighbour, chunks_of(neighbour, "text"))
        await sink.replace_record(moved, chunks_of(moved, "Andean roads"))

    assert neighbours(graph, moved) == {("ABOUT", "Peru"), ("FROM_PROJECT", "P999999")}
    assert count(graph, "(:Country {name: 'Kenya'})") == 0
    assert count(graph, "(:Report)") == 0
    assert count(graph, "(:Country {name: 'Uganda'})") == 1, "another Record still uses it"
    assert count(graph, "(:Topic {name: 'Transport'})") == 1


async def test_removing_a_record_leaves_nothing_of_it_behind(
    sink: Neo4jSink, graph: Driver
) -> None:
    neighbour = document("2", countries=["Kenya"])
    async with sink:
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads"))
        await sink.replace_record(neighbour, chunks_of(neighbour, "text"))
        await sink.replace(KENYA_ROADS.key, [])

    assert count(graph, "(:Record {source_id: '1'})") == 0
    assert count(graph, "(:Chunk)-[:PART_OF]->(:Record {source_id: '1'})") == 0
    assert count(graph, "(:Chunk)") == 1
    assert count(graph, "(:Country)") == 1, "Kenya stays, for the other Record"
    assert count(graph, "(:Project)") + count(graph, "(:Topic)") + count(graph, "(:Report)") == 0


async def test_a_document_with_no_text_keeps_its_links(sink: Neo4jSink, graph: Driver) -> None:
    async with sink:
        await sink.replace_record(KENYA_ROADS, chunks_of(KENYA_ROADS, "Rural roads"))
        await sink.replace_record(KENYA_ROADS, [])

    assert stored(graph, KENYA_ROADS.key) == []
    assert ("VOLUME_OF", "PAD123") in neighbours(graph, KENYA_ROADS)


async def test_a_record_with_only_a_country_filter_field_is_about_that_country(
    sink: Neo4jSink, graph: Driver
) -> None:
    record = document("4", country="Kenya")
    async with sink:
        await sink.replace_record(record, chunks_of(record, "text"))

    assert neighbours(graph, record) == {("ABOUT", "Kenya")}


async def test_records_sharing_neighbours_can_be_replaced_at_once(
    sink: Neo4jSink, graph: Driver
) -> None:
    """Under `concurrency: N`, one Record's write may drop a Country another is linking to."""
    countries = (["Kenya"], ["Uganda"])
    async with sink:
        for round in range(6):
            records = [
                document(str(i), countries=countries[(i + round) % 2], topics=["Transport"])
                for i in range(12)
            ]
            await asyncio.gather(*(sink.replace_record(r, chunks_of(r, "text")) for r in records))
            await asyncio.gather(*(sink.replace(r.key, []) for r in records[::2]))

    assert count(graph, "(:Record)") == 6
    assert count(graph, "(:Record)-[:ABOUT]->(:Country)") == 6
    assert count(graph, "(:Topic)") == 1
