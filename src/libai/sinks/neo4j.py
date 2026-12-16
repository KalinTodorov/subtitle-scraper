"""A graph Sink on Neo4j: Records, their Chunks, and what their metadata links them to.

Optional: `pip install libai[neo4j]`, and a Neo4j 5 or later (`docker compose up -d`
starts one).

The graph, for each Record:

    (:Chunk {id, ordinal, text, position})-[:PART_OF]->(:Record {key, source, source_id, ...})
    (:Record)-[:ABOUT]->(:Country {name})
    (:Record)-[:FROM_PROJECT]->(:Project {id})
    (:Record)-[:ON_TOPIC]->(:Topic {name})
    (:Record)-[:VOLUME_OF]->(:Report {number})
    (:Record)-[:MENTIONS]->(:Indicator {code})
    (:Record)-[:DESCRIBES]->(:Indicator {code})

The Documents of one Report meet at its Report node, and Records about the same
Country, Project or Topic at that node: a Country, Project, Topic or Report is
one node, shared. The Record node keeps its title, URL, volume and filter fields.

A Record MENTIONS the Indicators its Chunks name, as a MentionFinder handed
to the Sink finds them (none without one), and the Record of an Indicator
DESCRIBES its Indicator node, so a Report meets the data it talks about
(ADR 0012).

The links come from `Record.metadata` under the keys the DocumentsReportsConnector
writes (see `_Links`): a Record of any Source with none of them is a Record
node with its Chunks and no links. The Sink is `RecordAware` (ADR 0011): the
Pipeline hands it the Record, since no Chunk carries those keys.

It keeps no vectors, so it is bound to no embedder: a graph is not searched by
similarity here, the vector index is. It does say which Records are related to
others (`Expandable`), for graph expansion of a search (ADR 0014): Records meet
at a shared Report, Project, Topic or Indicator, and a narrow node counts more.

Replacing is idempotent: in one transaction a Record's Chunks and links go,
neighbours nothing else links to any more go with them, and the new ones are
written. The official driver is async on any event loop, so, unlike the
Postgres components, this Sink needs no worker threads.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence, Set
from contextlib import AsyncExitStack
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from libai.core import (
    BaseComponent,
    Chunk,
    ComponentConfig,
    EmbeddedChunk,
    FilterFields,
    GraphLink,
    GraphNode,
    MentionFinder,
    Neighbourhood,
    Position,
    Record,
    RecordKey,
    RelatedRecord,
    open_components,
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
    "CREATE CONSTRAINT libai_indicator IF NOT EXISTS FOR (n:Indicator) REQUIRE n.code IS UNIQUE",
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

_CHUNKS_OF = """
MATCH (c:Chunk)-[:PART_OF]->(r:Record {key: $key})
RETURN r.source AS source, r.source_id AS source_id, c.ordinal AS ordinal,
       c.text AS text, c.position AS position, r.country AS country,
       r.language AS language, r.document_type AS document_type, r.date AS date
ORDER BY c.ordinal
"""

_DROP_RECORD = "MATCH (r:Record {key: $key}) DETACH DELETE r"

_WRITE_RECORD = "MERGE (r:Record {key: $key}) SET r = $properties"


class _LinkKind(NamedTuple):
    """One kind of link from a Record: its relationship, and the node it points to."""

    relationship: str
    label: str
    prop: str  # the property that names the node, unique per label


_ABOUT = _LinkKind("ABOUT", "Country", "name")
_FROM_PROJECT = _LinkKind("FROM_PROJECT", "Project", "id")
_ON_TOPIC = _LinkKind("ON_TOPIC", "Topic", "name")
_VOLUME_OF = _LinkKind("VOLUME_OF", "Report", "number")
_MENTIONS = _LinkKind("MENTIONS", "Indicator", "code")
_DESCRIBES = _LinkKind("DESCRIBES", "Indicator", "code")

_WRITE_LINKS = """
MATCH (r:Record {{key: $key}})
UNWIND $names AS name
MERGE (n:{label} {{{prop}: name}})
MERGE (r)-[:{relationship}]->(n)
"""

_WRITE_CHUNKS = """
MATCH (r:Record {key: $key})
UNWIND $chunks AS chunk
CREATE (c:Chunk)
SET c = chunk
CREATE (c)-[:PART_OF]->(r)
"""


#: The links a Record's neighbourhood shows, by relationship. Not Topics: a Document
#: has many, and a Topic links it to too many others to show.
_NEIGHBOURS = {kind.relationship: kind for kind in (_ABOUT, _FROM_PROJECT, _VOLUME_OF, _MENTIONS)}

_LINKS_OF = f"""
MATCH (r:Record {{key: $key}})
OPTIONAL MATCH (r)-[link:{"|".join(_NEIGHBOURS)}]->(n)
RETURN r.title AS title, type(link) AS relationship, properties(n) AS neighbour
"""

#: The other Records of the Record's Reports (the other volumes and translations).
_SAME_REPORT = """
MATCH (r:Record {key: $key})-[:VOLUME_OF]->(report:Report)<-[:VOLUME_OF]-(other:Record)
WHERE other <> r
RETURN report.number AS report, other.source AS source, other.source_id AS source_id,
       other.title AS title
ORDER BY report, other.volume, other.key
"""


#: The links graph expansion follows. Not Countries: almost every Document of one
#: Country's corpus shares it, so it would relate everything to everything.
_EXPANSIONS = (_FROM_PROJECT, _ON_TOPIC, _VOLUME_OF, _MENTIONS, _DESCRIBES)
_EXPANSION_PROPS = {kind.label: kind.prop for kind in _EXPANSIONS}
_EXPANSION_LINKS = "|".join(kind.relationship for kind in _EXPANSIONS)

#: Records sharing a node with the seeds. Each shared node weighs 1 / the Records
#: linked to it, summed over the seeds and nodes a Record shares; its strongest
#: link (the narrowest node, and the seed through it) says why it is related.
_RELATED = f"""
MATCH (seed:Record)-[:{_EXPANSION_LINKS}]->(n)<-[:{_EXPANSION_LINKS}]-(other:Record)
WHERE seed.key IN $keys AND NOT other.key IN $keys
WITH seed, n, other, 1.0 / COUNT {{ (n)<--(:Record) }} AS weight
ORDER BY weight DESC, seed.key
WITH other, sum(weight) AS total,
     collect({{seed: seed, label: labels(n)[0], node: properties(n)}})[0] AS strongest
RETURN other.source AS source, other.source_id AS source_id,
       strongest.seed.source AS seed_source, strongest.seed.source_id AS seed_source_id,
       strongest.label AS label, strongest.node AS node, total
ORDER BY total DESC, other.key
LIMIT $limit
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
    #: The Indicator this Record is the description of, if it is one's.
    indicators: list[str] = Field(default_factory=list)
    #: The Indicators the Record's text names, found by a MentionFinder.
    mentions: list[str] = Field(default_factory=list)

    @field_validator(
        "countries", "project_ids", "topics", "reports", "indicators", "mentions", mode="before"
    )
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> _Links:
        country = metadata.get("country")
        report = metadata.get("report_number")
        indicator = metadata.get("indicator")
        return cls(
            countries=metadata.get("countries") or ([country] if country else []),
            project_ids=metadata.get("project_ids"),
            topics=metadata.get("topics"),
            reports=[report] if report else [],
            indicators=[indicator] if indicator else [],
        )

    def mentioning(self, codes: Set[str]) -> _Links:
        """These links, plus MENTIONS of `codes`: not of an Indicator the Record describes."""
        return self.model_copy(update={"mentions": sorted(codes - set(self.indicators))})

    def by_kind(self) -> list[tuple[_LinkKind, list[str]]]:
        """The names this Record links to, with the kind of link to each."""
        return [
            (_ABOUT, self.countries),
            (_FROM_PROJECT, self.project_ids),
            (_ON_TOPIC, self.topics),
            (_VOLUME_OF, self.reports),
            (_DESCRIBES, self.indicators),
            (_MENTIONS, self.mentions),
        ]


class Neo4jSink(BaseComponent[Neo4jSinkConfig]):
    """The graph of Records, their Chunks, Countries, Projects, Topics and Reports.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: Neo4jSinkConfig, *, mentions: MentionFinder | None = None) -> None:
        super().__init__(config)
        if _missing is not None:
            raise ImportError(
                "the 'neo4j' sink needs neo4j: pip install libai[neo4j]"
            ) from _missing
        self._mentions = mentions
        self._driver: AsyncDriver | None = None
        self._resources: AsyncExitStack | None = None

    async def open(self) -> None:
        config = self.config
        # The MentionFinder opens with the Sink (to read its Indicator names, say).
        resources = await open_components([self._mentions])
        try:
            driver = AsyncGraphDatabase.driver(
                config.uri, auth=(config.user, config.password.get_secret_value())
            )
            resources.push_async_callback(driver.close)
            for constraint in _CONSTRAINTS:
                await driver.execute_query(constraint, database_=config.database)
        except BaseException:
            await resources.aclose()
            raise
        self._driver, self._resources = driver, resources

    async def close(self) -> None:
        resources, self._resources, self._driver = self._resources, None, None
        if resources is not None:
            await resources.aclose()

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        """Replace the Record's Chunks; with none, remove the Record and its links.

        Without the Record there is no metadata, so a Record written this way
        links to nothing; its filter fields come from its Chunks.
        """
        if not chunks:
            await self._remove(key)
            return
        await self._write(key, _properties(key, chunks[0].chunk.filters, {}), chunks, _Links())

    async def replace_record(self, record: Record, chunks: Sequence[EmbeddedChunk]) -> None:
        properties = _properties(record.key, FilterFields.from_record(record), record.metadata)
        links = _Links.from_metadata(record.metadata)
        if self._mentions is not None:
            links = links.mentioning(await _mentioned(self._mentions, chunks))
        await self._write(record.key, properties, chunks, links)

    async def chunks(self, key: RecordKey) -> Sequence[Chunk]:
        """The Chunks held for `key`, in ordinal order (`Inspectable`).

        A Chunk node keeps no filter fields: they are read from its Record node.
        """
        records, _, _ = await self._db.execute_query(
            _CHUNKS_OF, key=str(key), database_=self.config.database, routing_="r"
        )
        return [_chunk_of(row) for row in records]

    async def neighbourhood(self, key: RecordKey) -> Neighbourhood | None:
        """The Record's Countries, Projects, Reports and the Indicators it mentions,
        and the other Records of its Reports (`Explorable`); None if it is not held.
        """

        async def work(tx: AsyncManagedTransaction) -> Neighbourhood | None:
            links = [row async for row in await tx.run(_LINKS_OF, key=str(key))]
            if not links:
                return None
            others = [row async for row in await tx.run(_SAME_REPORT, key=str(key))]
            return _neighbourhood(key, links[0]["title"], links, others)

        async with self._db.session(database=self.config.database) as session:
            return await session.execute_read(work)

    async def related(self, keys: Sequence[RecordKey], limit: int) -> Sequence[RelatedRecord]:
        """Records that share a Report, Project, Topic or Indicator with the `keys`,
        strongest first (`Expandable`, ADR 0014).
        """
        records, _, _ = await self._db.execute_query(
            _RELATED,
            keys=[str(key) for key in keys],
            limit=limit,
            database_=self.config.database,
            routing_="r",
        )
        return [_related(row) for row in records]

    async def _write(
        self,
        key: RecordKey,
        properties: dict[str, Any],
        chunks: Sequence[EmbeddedChunk],
        links: _Links,
    ) -> None:
        """Swap all the graph holds for `key` for this Record node, links and Chunks."""
        rows = [_chunk_row(item) for item in chunks]

        async def work(tx: AsyncManagedTransaction) -> None:
            await _drop_chunks_and_links(tx, key)
            await tx.run(_WRITE_RECORD, key=str(key), properties=properties)
            for kind, names in links.by_kind():
                if names:
                    query = _WRITE_LINKS.format(**kind._asdict())
                    await tx.run(query, key=str(key), names=names)
            if rows:
                await tx.run(_WRITE_CHUNKS, key=str(key), chunks=rows)

        await self._in_transaction(work)

    async def _remove(self, key: RecordKey) -> None:
        """Take the Record out of the graph, with its Chunks and links."""

        async def work(tx: AsyncManagedTransaction) -> None:
            await _drop_chunks_and_links(tx, key)
            await tx.run(_DROP_RECORD, key=str(key))

        await self._in_transaction(work)

    async def _in_transaction(
        self, work: Callable[[AsyncManagedTransaction], Awaitable[None]]
    ) -> None:
        """Run `work` in one transaction: all of it happens, or none.

        The driver runs it again on a transient error (a deadlock with another
        Record's write over a shared Country, say), which is safe because each
        write replaces the whole Record.
        """
        async with self._db.session(database=self.config.database) as session:
            await session.execute_write(work)

    @property
    def _db(self) -> AsyncDriver:
        if self._driver is None:
            raise RuntimeError(f"{type(self).__name__} is not open: use `async with` first")
        return self._driver


async def _mentioned(finder: MentionFinder, chunks: Sequence[EmbeddedChunk]) -> set[str]:
    """The codes of the Indicators any of these Chunks mentions."""
    codes: set[str] = set()
    for item in chunks:
        codes |= await finder.find(item.chunk.text)
    return codes


async def _drop_chunks_and_links(tx: AsyncManagedTransaction, key: RecordKey) -> None:
    await tx.run(_DROP_CHUNKS, key=str(key))
    await tx.run(_DROP_LINKS, key=str(key))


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
        "volume": _int(metadata.get("volume")),
    }
    return {name: value for name, value in properties.items() if value is not None}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _neighbourhood(
    key: RecordKey,
    title: str | None,
    link_rows: Sequence[Mapping[str, Any]],
    other_rows: Sequence[Mapping[str, Any]],
) -> Neighbourhood:
    """The Neighbourhood from the rows of `_LINKS_OF` and `_SAME_REPORT`."""
    record = GraphNode.record(key, title)
    nodes, links = [record], []
    for row in link_rows:
        if row["relationship"] is None:  # a Record that links to nothing
            continue
        kind = _NEIGHBOURS[row["relationship"]]
        node = GraphNode(kind=kind.label, name=str(row["neighbour"][kind.prop]))
        nodes.append(node)
        links.append(GraphLink(start=record.id, relationship=kind.relationship, end=node.id))
    for row in other_rows:
        other = GraphNode.record(
            RecordKey(source=row["source"], source_id=row["source_id"]), row["title"]
        )
        report = GraphNode(kind=_VOLUME_OF.label, name=str(row["report"]))
        if other not in nodes:  # a Record in two of the same Reports is one node
            nodes.append(other)
        links.append(GraphLink(start=other.id, relationship=_VOLUME_OF.relationship, end=report.id))
    return Neighbourhood(key=key, nodes=tuple(nodes), links=tuple(links))


def _related(row: Mapping[str, Any]) -> RelatedRecord:
    """The RelatedRecord from a row of `_RELATED`."""
    label = row["label"]
    return RelatedRecord(
        key=RecordKey(source=row["source"], source_id=row["source_id"]),
        seed=RecordKey(source=row["seed_source"], source_id=row["seed_source_id"]),
        via=GraphNode(kind=label, name=str(row["node"][_EXPANSION_PROPS[label]])),
        weight=row["total"],
    )


def _chunk_of(row: Mapping[str, Any]) -> Chunk:
    day = row["date"]
    return Chunk(
        key=RecordKey(source=row["source"], source_id=row["source_id"]),
        ordinal=row["ordinal"],
        text=row["text"],
        position=Position.model_validate_json(row["position"]),
        filters=FilterFields(
            country=row["country"],
            language=row["language"],
            document_type=row["document_type"],
            date=day.to_native() if day is not None else None,
        ),
    )


def _chunk_row(item: EmbeddedChunk) -> dict[str, Any]:
    chunk = item.chunk
    return {
        "id": chunk.chunk_id,
        "ordinal": chunk.ordinal,
        "text": chunk.text,
        "position": chunk.position.model_dump_json(),
    }
