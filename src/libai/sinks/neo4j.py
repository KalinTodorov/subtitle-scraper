"""A graph Sink on Neo4j: Records, their Chunks, and what their metadata links them to.

Optional: `pip install libai[neo4j]`, and a Neo4j 5 or later (`docker compose up -d`
starts one).

The graph, for each Record:

    (:Chunk {id, ordinal, text, position})-[:PART_OF]->(:Record {key, source, source_id, ...})
    (:Record)-[:ABOUT]->(:Country {name})
    (:Record)-[:FROM_PROJECT]->(:Project {id})
    (:Record)-[:ON_TOPIC]->(:Topic {name})
    (:Record)-[:VOLUME_OF]->(:Report {number})

The Documents of one Report meet at its Report node, and Records about the same
Country, Project or Topic at that node: a Country, Project, Topic or Report is
one node, shared. The Record node keeps its title, URL, volume and filter fields.

The links come from `Record.metadata` under the keys the DocumentsReportsConnector
writes (see `_Links`): a Record of any Source with none of them is a Record
node with its Chunks and no links. The Sink is `RecordAware` (ADR 0011): the
Pipeline hands it the Record, since no Chunk carries those keys.

It keeps no vectors, so it is bound to no embedder: a graph is not searched by
similarity here, the vector index is.

Replacing is idempotent: in one transaction a Record's Chunks and links go,
neighbours nothing else links to any more go with them, and the new ones are
written. The official driver is async on any event loop, so, unlike the
Postgres components, this Sink needs no worker threads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from libai.core import (
    BaseComponent,
    ComponentConfig,
    EmbeddedChunk,
    FilterFields,
    Record,
    RecordKey,
)

try:
    from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncManagedTransaction

    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

#: One node per key, enforced (and indexed) by the database. Community Edition has these.
_CONSTRAINTS = (
    "CREATE CONSTRAINT libai_record IF NOT EXISTS FOR (n:Record) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT libai_chunk IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT libai_country IF NOT EXISTS FOR (n:Country) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT libai_project IF NOT EXISTS FOR (n:Project) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT libai_topic IF NOT EXISTS FOR (n:Topic) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT libai_report IF NOT EXISTS FOR (n:Report) REQUIRE n.number IS UNIQUE",
)

_DROP_CHUNKS = "MATCH (c:Chunk)-[:PART_OF]->(:Record {key: $key}) DETACH DELETE c"

#: A neighbour no other Record links to any more is part of nothing: it goes too.
_DROP_LINKS = """
MATCH (:Record {key: $key})-[link]->(n)
DELETE link
WITH DISTINCT n
WHERE NOT (n)--()
DELETE n
"""

_DROP_RECORD = "MATCH (r:Record {key: $key}) DETACH DELETE r"

_WRITE_RECORD = "MERGE (r:Record {key: $key}) SET r = $properties"

#: One statement per kind of link: (relationship, label, the property naming the node).
_LINKS = (
    ("ABOUT", "Country", "name", "countries"),
    ("FROM_PROJECT", "Project", "id", "project_ids"),
    ("ON_TOPIC", "Topic", "name", "topics"),
    ("VOLUME_OF", "Report", "number", "reports"),
)

_WRITE_LINKS = """
MATCH (r:Record {{key: $key}})
UNWIND $names AS name
MERGE (n:{label} {{{prop}: name}})
MERGE (r)-[:{link}]->(n)
"""

_WRITE_CHUNKS = """
MATCH (r:Record {key: $key})
UNWIND $chunks AS chunk
CREATE (c:Chunk)
SET c = chunk
CREATE (c)-[:PART_OF]->(r)
"""


class Neo4jSinkConfig(ComponentConfig):
    #: The Bolt URI, e.g. `bolt://localhost:7687` (or `neo4j://` for a cluster).
    uri: str
    user: str = "neo4j"
    #: Write `${NEO4J_PASSWORD}` in YAML so the password stays out of the file.
    password: SecretStr
    #: The database to write to; None means the server's default.
    database: str | None = None


class _Links(BaseModel):
    """What a Record's metadata links it to, under the keys the World Bank connectors use.

    A Record with `countries` links to each; one with only the `country` filter
    field, to that one. A key that is missing, None or empty links to nothing.
    """

    model_config = ConfigDict(frozen=True)

    countries: list[str] = Field(default_factory=list)
    project_ids: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    reports: list[str] = Field(default_factory=list)

    @field_validator("countries", "project_ids", "topics", "reports", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> _Links:
        country = metadata.get("country")
        report = metadata.get("report_number")
        return cls(
            countries=metadata.get("countries") or ([country] if country else []),
            project_ids=metadata.get("project_ids"),
            topics=metadata.get("topics"),
            reports=[report] if report else [],
        )


class Neo4jSink(BaseComponent[Neo4jSinkConfig]):
    """The graph of Records, their Chunks, Countries, Projects, Topics and Reports.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: Neo4jSinkConfig) -> None:
        super().__init__(config)
        if _missing is not None:
            raise ImportError(
                "the 'neo4j' sink needs neo4j: pip install libai[neo4j]"
            ) from _missing
        self._driver: AsyncDriver | None = None

    async def open(self) -> None:
        config = self.config
        driver = AsyncGraphDatabase.driver(
            config.uri, auth=(config.user, config.password.get_secret_value())
        )
        try:
            for constraint in _CONSTRAINTS:
                await driver.execute_query(constraint, database_=config.database)
        except BaseException:
            await driver.close()
            raise
        self._driver = driver

    async def close(self) -> None:
        driver, self._driver = self._driver, None
        if driver is not None:
            await driver.close()

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        """Replace the Record's Chunks; with none, remove the Record and its links.

        Without the Record there is no metadata, so a Record written this way
        links to nothing; its filter fields come from its Chunks.
        """
        if not chunks:
            await self._write(key, None, [])
            return
        await self._write(key, _properties(key, chunks[0].chunk.filters, {}), chunks)

    async def replace_record(self, record: Record, chunks: Sequence[EmbeddedChunk]) -> None:
        properties = _properties(record.key, FilterFields.from_record(record), record.metadata)
        await self._write(record.key, properties, chunks, _Links.from_metadata(record.metadata))

    async def _write(
        self,
        key: RecordKey,
        properties: dict[str, Any] | None,
        chunks: Sequence[EmbeddedChunk],
        links: _Links | None = None,
    ) -> None:
        """Swap all the graph holds for `key` for this, in one transaction.

        `properties` None removes the Record. The driver runs the transaction
        again on a transient error (a deadlock with another Record's write over
        a shared Country, say), which is safe because the whole of it is.
        """
        rows = [_chunk_row(item) for item in chunks]

        async def work(tx: AsyncManagedTransaction) -> None:
            await tx.run(_DROP_CHUNKS, key=str(key))
            await tx.run(_DROP_LINKS, key=str(key))
            if properties is None:
                await tx.run(_DROP_RECORD, key=str(key))
                return
            await tx.run(_WRITE_RECORD, key=str(key), properties=properties)
            for link, label, prop, field in _LINKS:
                names = getattr(links, field) if links is not None else []
                if names:
                    query = _WRITE_LINKS.format(link=link, label=label, prop=prop)
                    await tx.run(query, key=str(key), names=names)
            if rows:
                await tx.run(_WRITE_CHUNKS, key=str(key), chunks=rows)

        async with self._db.session(database=self.config.database) as session:
            await session.execute_write(work)

    @property
    def _db(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError(f"{type(self).__name__} is not open: use `async with` first")
        return self._driver


def _properties(
    key: RecordKey, filters: FilterFields, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """The Record node's properties: its key, filter fields, and what names it."""
    properties: dict[str, Any] = {
        "key": str(key),
        "source": key.source,
        "source_id": key.source_id,
        "country": filters.country,
        "language": filters.language,
        "document_type": filters.document_type,
        "date": filters.date,
        "title": _text(metadata.get("title")),
        "url": _text(metadata.get("url")),
        "volume": metadata.get("volume") if isinstance(metadata.get("volume"), int) else None,
    }
    return {name: value for name, value in properties.items() if value is not None}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _chunk_row(item: EmbeddedChunk) -> dict[str, Any]:
    chunk = item.chunk
    return {
        "id": chunk.chunk_id,
        "ordinal": chunk.ordinal,
        "text": chunk.text,
        "position": chunk.position.model_dump_json(),
    }
