"""The data that flows through the pipeline: Record → Content → Chunk.

Every model is a frozen Pydantic model. Stages hand each other values, never
mutable objects, so no stage can quietly change what another stage produced.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: The `date` type: FilterFields has a field named `date`, which would shadow it there.
_Day = date


class Frozen(BaseModel):
    """Base for every core model: immutable, and unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RecordKey(Frozen):
    """Identifies a Record: the Source it came from plus that Source's own id."""

    source: str
    source_id: str

    def __str__(self) -> str:
        return f"{self.source}:{self.source_id}"


class Provenance(Frozen):
    """Where and when a Record was fetched, for traceability."""

    fetched_at: datetime
    fetched_by: str  # the connector type, e.g. "files"


class Record(Frozen):
    """One item fetched from a Source, with that Source's metadata (ADR 0002).

    The payload is lazy: a Record holds only `content_ref`, a pointer to the
    bytes. The Pipeline asks the Connector to load them only when it needs
    them, so a Record can be skipped (by Fingerprint) without downloading.
    """

    key: RecordKey
    content_ref: str
    mime_type: str
    fingerprint: str | None = None
    metadata: Mapping[str, Any] = Field(default_factory=dict)
    provenance: Provenance


class Position(Frozen):
    """Where a Chunk or section sits inside its Record.

    Text uses character offsets `[start, end)`; Documents add a page, tables a
    row. Fields that do not apply to a Record's kind stay None. A Chunk that
    runs across pages keeps its first page in `page` and its last in `page_end`;
    on a single page, `page_end` stays None.
    """

    start: int | None = None
    end: int | None = None
    page: int | None = None
    page_end: int | None = None
    row: int | None = None

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> Position:
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError(f"end ({self.end}) is before start ({self.start})")
        if self.page_end is not None and (self.page is None or self.page_end <= self.page):
            raise ValueError(
                f"page_end ({self.page_end}) must come after page ({self.page});"
                " a single page has no page_end"
            )
        return self

    def __str__(self) -> str:
        parts: list[str] = []
        if self.page_end is not None:
            parts.append(f"pages {self.page}-{self.page_end}")
        elif self.page is not None:
            parts.append(f"page {self.page}")
        if self.row is not None:
            parts.append(f"row {self.row}")
        if self.start is not None and self.end is not None:
            parts.append(f"chars {self.start}-{self.end}")
        return ", ".join(parts) or "whole record"


#: What stands between the parts of two sections in a Chunk that spans them:
#: a page break reads as a line break (ADR 0009).
SECTION_JOINER = "\n"


class Section(Frozen):
    """One ordered piece of Content, with its Position."""

    text: str
    position: Position


class Content(Frozen):
    """The readable form of a Record: ordered sections produced by extraction."""

    sections: tuple[Section, ...]

    def content_hash(self) -> str:
        """Content Hash: changes whenever any section's text or position changes."""
        digest = hashlib.sha256()
        for section in self.sections:
            digest.update(section.position.model_dump_json().encode())
            digest.update(section.text.encode())
        return digest.hexdigest()


class FilterFields(Frozen):
    """The fields of a Record that search can filter its Chunks by.

    Each Chunk carries a copy, so a Sink can store them beside the vector and
    filter in the same query. They come from the Record's metadata under these
    same keys; a Connector that knows them fills them in. The Source is not
    here: every Chunk already has it in `key.source`.
    """

    country: str | None = None
    language: str | None = None
    document_type: str | None = None
    date: _Day | None = None

    @field_validator("date", mode="before")
    @classmethod
    def _day_of_a_datetime(cls, value: object) -> object:
        return value.date() if isinstance(value, datetime) else value

    @classmethod
    def from_record(cls, record: Record) -> FilterFields:
        """The filter fields in a Record's metadata; a missing one stays None."""
        return cls.model_validate({name: record.metadata.get(name) for name in cls.model_fields})


class Chunk(Frozen):
    """A retrieval-sized piece of a Record's Content."""

    key: RecordKey
    ordinal: int  # 0-based order of this Chunk within its Record
    text: str
    position: Position
    filters: FilterFields = FilterFields()

    @property
    def chunk_id(self) -> str:
        return f"{self.key}#{self.ordinal}"


class EmbedderIdentity(Frozen):
    """What produced a vector. Vectors from different identities are not comparable."""

    provider: str
    model: str
    dimensions: int


class EmbeddedChunk(Frozen):
    """A Chunk plus its vector and the embedder that made it: what Sinks receive.

    A vector index compares `embedder` with the identity it is bound to and
    refuses a vector from any other (ADR 0003).
    """

    chunk: Chunk
    vector: tuple[float, ...]
    embedder: EmbedderIdentity


class SearchFilters(Frozen):
    """What a search keeps: Chunks matching every field that is set.

    A list allows any of its values; an empty list (the default) allows
    everything. The date range includes both ends, and a Chunk with no date
    never matches a range. `records` keeps only the Chunks of those Records, as
    graph expansion asks for the best Chunk of each Record it brings in.
    """

    records: Sequence[RecordKey] = ()
    sources: Sequence[str] = ()
    countries: Sequence[str] = ()
    languages: Sequence[str] = ()
    document_types: Sequence[str] = ()
    date_from: date | None = None
    date_to: date | None = None

    def matches(self, chunk: Chunk) -> bool:
        fields = chunk.filters
        return (
            _allows(self.records, chunk.key)
            and _allows(self.sources, chunk.key.source)
            and _allows(self.countries, fields.country)
            and _allows(self.languages, fields.language)
            and _allows(self.document_types, fields.document_type)
            and _within(fields.date, self.date_from, self.date_to)
        )


def _allows[T](allowed: Sequence[T], value: T | None) -> bool:
    return not allowed or value in allowed


def _within(day: date | None, first: date | None, last: date | None) -> bool:
    if first is None and last is None:
        return True
    if day is None:
        return False
    return (first is None or day >= first) and (last is None or day <= last)


class SearchMode(StrEnum):
    """How a Retriever answers a query: by meaning (vectors), by exact words, or both fused."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"  # both, merged by rank (Reciprocal Rank Fusion)


class SearchHit(Frozen):
    """A Chunk a search found, with its score and the searches that found it.

    `score` means what the last ranking made it: a cosine similarity, a BM25
    score, a fused RRF score, or a Reranker's. `found_by` holds the searches
    whose candidates held the Chunk, semantic, keyword or both (never hybrid,
    which is the two fused). A Sink leaves it empty; the Retriever fills it in.
    `related` is set on a hit graph expansion brought in: how the graph links
    its Record to a Record the search found. A hit the mode found has None.
    """

    chunk: Chunk
    score: float
    found_by: frozenset[SearchMode] = frozenset()
    related: RelatedRecord | None = None


class RecordStatus(StrEnum):
    PENDING = "pending"  # being written to the Sinks; they may hold some of it, or none
    DONE = "done"  # every Sink holds exactly this Content


class RecordState(Frozen):
    """What the StateStore remembers about one Record (ADR 0004).

    `record` is the Record as it was last fetched, metadata and all, so it can be
    inspected without asking its Source (ADR 0013). State kept before the
    StateStore kept Records has none until the Record is fetched again. Read
    back, its metadata is plain JSON: a model or date put there comes back as a
    dict or a string.
    """

    key: RecordKey
    fingerprint: str | None
    content_hash: str
    status: RecordStatus
    record: Record | None = None


class SinkHolding(Frozen):
    """What one Sink holds for a Record, as far as it can tell."""

    #: The Sink's class name; Sinks have no names of their own.
    sink: str
    #: The Chunks it holds, in ordinal order; None if the Sink cannot list them.
    chunks: tuple[Chunk, ...] | None
    #: Why the Sink could not say, if it tried and failed (its store is down, say).
    problem: str | None = None


class RecordInspection(Frozen):
    """One Record as the Pipeline sees it now (ADR 0013).

    `state` is what the StateStore remembers. `content` and `chunks` are worked
    out again, by loading the payload and extracting and chunking it with the
    configured components, so they show what an Ingestion Run would make of the
    Record today; `content_changed` says whether that still matches the Content
    Hash the Sinks were written with. `problem` says why there is no Content,
    if there is none. `sinks` is what each Sink says it holds.
    """

    state: RecordState
    content: Content | None = None
    chunks: tuple[Chunk, ...] = ()
    problem: str | None = None
    sinks: tuple[SinkHolding, ...] = ()

    @property
    def key(self) -> RecordKey:
        return self.state.key

    @property
    def record(self) -> Record | None:
        return self.state.record

    @property
    def content_changed(self) -> bool | None:
        """Whether the Content today differs from what was ingested; None without Content."""
        if self.content is None:
            return None
        return self.content.content_hash() != self.state.content_hash

    def in_step(self, holding: SinkHolding) -> bool | None:
        """Whether a Sink holds exactly the Chunks the Content is cut into today.

        None when either side is unknown: no Content, or a Sink that cannot say.
        """
        if self.content is None or holding.chunks is None:
            return None
        return holding.chunks == self.chunks


class GraphNode(Frozen):
    """One node of a Neighbourhood: a Record, or a Country, Project, Report or Indicator.

    `name` names it among the nodes of its kind: a Record's key, a Country's
    name, a Project's id, a Report's number, an Indicator's code. A Record node
    also has its `key`, to inspect it, and its title if it has one.
    """

    kind: str
    name: str
    title: str | None = None
    key: RecordKey | None = None

    @classmethod
    def record(cls, key: RecordKey, title: str | None = None) -> GraphNode:
        """The node of the Record `key`."""
        return cls(kind="Record", name=str(key), title=title, key=key)

    @property
    def id(self) -> str:
        """The node's id in its Neighbourhood, which links name as their ends."""
        return f"{self.kind}:{self.name}"

    @property
    def label(self) -> str:
        """What to call the node on a page: a Record's title, else its name."""
        return self.title or self.name


class GraphLink(Frozen):
    """A relationship from one node of a Neighbourhood to another, by their ids.

    Its ends are `start` and `end`, not source and target: a Source is where
    Records come from.
    """

    start: str
    relationship: str
    end: str


class Neighbourhood(Frozen):
    """What a graph Sink links one Record to, and what else meets it there.

    For a Document: its Countries, Projects, Report and the Indicators it
    mentions, and the other Documents of its Report, linked to that Report.
    """

    key: RecordKey
    nodes: tuple[GraphNode, ...]
    links: tuple[GraphLink, ...]


class RelatedRecord(Frozen):
    """A Record a graph links to Records a search found, and how (ADR 0014).

    `seed` is the found Record it is most strongly linked to and `via` the
    shared node that links them (a Report, Project, Topic or Indicator).
    `weight` is how strongly it is linked to all the seeds: each shared node
    counts 1 / the number of Records linked to it, so a Report of two volumes
    weighs more than a Topic of forty Documents.
    """

    key: RecordKey
    seed: RecordKey
    via: GraphNode
    weight: float
