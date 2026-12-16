"""One Protocol per pipeline stage: the ports every implementation plugs into.

Protocols are structural: a class satisfies one by having the right methods,
with no need to inherit from anything. That keeps third-party implementations
free of any dependency on our base classes.

Every method is async (ADR 0001). Components that hold resources (files,
connections, clients) are also async context managers; the Pipeline enters
them before a run and exits them afterwards. BaseComponent provides that.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence, Set
from typing import Protocol, runtime_checkable

from libai.core.events import PipelineEvent
from libai.core.models import (
    Chunk,
    Content,
    EmbeddedChunk,
    EmbedderIdentity,
    Neighbourhood,
    Record,
    RecordKey,
    RecordState,
    RelatedRecord,
    SearchFilters,
    SearchHit,
)


class Connector(Protocol):
    """Reads Records from one Source."""

    @property
    def source(self) -> str:
        """The Source's name: every Record this Connector yields has it as `key.source`."""
        ...

    def fetch(self) -> AsyncIterator[Record]:
        """Yield every Record the Source currently holds, without their payloads."""
        ...

    async def load(self, record: Record) -> bytes:
        """Fetch the payload a Record's `content_ref` points to."""
        ...


@runtime_checkable
class Choosable(Protocol):
    """A Connector that can say which values some of its settings take.

    For a UI that offers a list to choose from rather than a box to type in:
    the values are spelled as the Source spells them, so a filter set from
    them matches. Asking may cost a request to the Source.
    """

    async def choices(self) -> Mapping[str, Sequence[str]]:
        """The values each setting may take, by setting name, the most common first."""
        ...


class Extractor(Protocol):
    """Turns a Record's payload into Content."""

    async def extract(self, record: Record, payload: bytes) -> Content: ...


class Chunker(Protocol):
    """Cuts Content into Chunks that trace back to their Record and Position."""

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]: ...


class Embedder(Protocol):
    """Turns text into vectors. Documents and queries may be embedded differently."""

    @property
    def identity(self) -> EmbedderIdentity: ...

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    async def embed_query(self, text: str) -> Sequence[float]: ...


@runtime_checkable
class Tokenizer(Protocol):
    """Counts tokens the way an Embedder's model does, so Chunks can be sized to fit it.

    An Embedder that can count its own tokens implements this too. Unlike the
    stage methods, `count_tokens` is synchronous: it is CPU-bound, and a chunker
    calls it many times per Record.
    """

    def count_tokens(self, text: str) -> int: ...


class Sink(Protocol):
    """A destination for indexed Chunks. Writes are idempotent per Record."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        """Replace everything held for this Record with these Chunks.

        Replacing with no Chunks removes the Record: that is how the Pipeline
        takes out a Record gone from its Source (ADR 0006).
        """
        ...


@runtime_checkable
class RecordAware(Protocol):
    """A Sink that wants the whole Record, not only its Chunks (a graph, say).

    It holds what a Record's metadata links it to (Countries, Projects, a
    Report), which no Chunk carries. The Pipeline writes a Record it has with
    `replace_record`, and still removes a Record with `replace(key, [])`, since
    by then there is no Record (ADR 0011).
    """

    async def replace_record(self, record: Record, chunks: Sequence[EmbeddedChunk]) -> None:
        """Replace everything held for `record.key` with this Record and these Chunks.

        Unlike `replace`, no Chunks does not remove the Record: it is still in
        its Source, only with no text to index.
        """
        ...


@runtime_checkable
class Searchable(Protocol):
    """A Sink that can answer vector queries (a vector index, not a graph)."""

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        """The `k` Chunks nearest `vector`, best first, among those `filters` keeps.

        `embedder` made `vector`. An index that holds vectors from another
        embedder raises EmbedderMismatchError rather than compare them (ADR 0003).
        """
        ...


@runtime_checkable
class KeywordSearchable(Protocol):
    """A Sink that can answer text queries by exact words (a keyword index, not a graph)."""

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best match `query`'s words, best first, among those `filters` keeps.

        No embedder is involved: keyword ranking reads the Chunks' text, so a
        keyword index is bound to no embedder (ADR 0003 binds vector indexes only).
        A query whose words no Chunk holds returns no hits.
        """
        ...


class Reranker(Protocol):
    """Re-scores search candidates by reading the query and each Chunk together.

    A Searchable or KeywordSearchable Sink ranks every Chunk it holds cheaply,
    by vectors or words computed apart from the query. A Reranker is slower and
    sees only the few candidates retrieval already found, so it can afford to
    read each one with the query (a cross-encoder, say) and put the best first.
    """

    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        """At most `k` of `hits`, best first for `query`, each scored by this Reranker.

        It only reorders and cuts: every hit returned is one it was given (same
        Chunk, new score), none twice, and it returns `min(k, len(hits))` of them.
        """
        ...


@runtime_checkable
class Inspectable(Protocol):
    """A Sink that can list what it holds for one Record, for the Record inspector."""

    async def chunks(self, key: RecordKey) -> Sequence[Chunk]:
        """Every Chunk held for this Record, in ordinal order; none if it holds none."""
        ...


@runtime_checkable
class Explorable(Protocol):
    """A Sink that can show the neighbourhood of one Record (a graph, not a vector index)."""

    async def neighbourhood(self, key: RecordKey) -> Neighbourhood | None:
        """What the Record links to and what else meets it there; None if it is not held."""
        ...


@runtime_checkable
class Expandable(Protocol):
    """A Sink that can say which Records are related to others (a graph), for graph
    expansion of a search (ADR 0014).
    """

    async def related(self, keys: Sequence[RecordKey], limit: int) -> Sequence[RelatedRecord]:
        """At most `limit` Records linked to the `keys` through a node they share,
        strongest first, none of them one of the `keys`. A key it does not hold has none.
        """
        ...


class MentionFinder(Protocol):
    """Finds the Indicators a piece of text mentions (ADR 0012).

    A graph Sink asks it about each Chunk of a Record and links the Record to
    what it finds. The first one matches Indicator names; one that reads text
    more loosely (with a model, say) can replace it behind this interface.
    """

    async def find(self, text: str) -> Set[str]:
        """The codes of the Indicators `text` mentions, such as `SP.POP.TOTL`."""
        ...


class StateStore(Protocol):
    """Remembers what has been ingested, separately from the Sinks (ADR 0004)."""

    async def get(self, key: RecordKey) -> RecordState | None: ...

    async def put(self, state: RecordState) -> None: ...

    async def keys(self, source: str) -> Sequence[RecordKey]:
        """Every Record of this Source the store holds state for, in any order."""
        ...

    async def delete(self, key: RecordKey) -> None:
        """Forget this Record. Deleting a Record with no state does nothing."""
        ...

    async def add_event(self, event: PipelineEvent) -> None:
        """Keep one event of an Ingestion Run, after the ones already kept."""
        ...

    async def runs(self) -> Sequence[str]:
        """The id of every run that has events, oldest first (by its first event kept)."""
        ...

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        """Every event kept for this run, in the order they were added."""
        ...


class Observer(Protocol):
    """Subscribes to the events of an Ingestion Run, in the order they happen.

    An observer only watches: if `notify` raises, the run stops, so an observer
    that can fail (one writing to a network, say) should catch its own errors.
    """

    async def notify(self, event: PipelineEvent) -> None:
        """Hear one event; the run waits for this to return before it goes on."""
        ...
