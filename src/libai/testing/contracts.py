"""Contract test suites: one per Protocol, inherited by every implementation's tests.

A contract is a pytest class whose name does not start with `Test`, so pytest
collects it only through a subclass. The subclass provides the component under
test by overriding a fixture, and inherits every check:

    class TestMemorySink(SinkContract):
        @pytest.fixture
        def sink(self) -> Sink:
            return MemorySink(MemorySinkConfig())

Checks are plain synchronous methods that run their async body with
`asyncio.run`, so the suites need only pytest (no async plugin), and a check can
also be called directly with a component to show it rejects a broken one.

Fixtures return components unopened. Each check opens a component that is an
async context manager, as the Pipeline does, and closes it at the end.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, date, datetime
from typing import Any

import pytest

from libai.core import (
    SECTION_JOINER,
    Chunk,
    Chunker,
    ChunksIndexed,
    Connector,
    Content,
    EmbeddedChunk,
    Embedder,
    EmbedderIdentity,
    EmbedderMismatchError,
    Expandable,
    Explorable,
    Extractor,
    FilterFields,
    Inspectable,
    KeywordSearchable,
    PipelineEvent,
    Position,
    Provenance,
    Record,
    RecordAware,
    RecordFailed,
    RecordKey,
    RecordRemoved,
    RecordSkipped,
    RecordState,
    RecordStatus,
    Reranker,
    RunFinished,
    RunStarted,
    Searchable,
    SearchFilters,
    SearchHit,
    Section,
    Sink,
    SkipReason,
    Stage,
    StageStarted,
    StateStore,
)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Run one check's async body on a fresh event loop."""
    return asyncio.run(coroutine)


@asynccontextmanager
async def opened[C](component: C) -> AsyncIterator[C]:
    """Open the component for the duration of the block if it holds resources."""
    if isinstance(component, AbstractAsyncContextManager):
        async with component:
            yield component
    else:
        yield component


def make_record(source_id: str = "record-1", source: str = "contract") -> Record:
    """A Record for checks that need one but do not care where it came from."""
    return Record(
        key=RecordKey(source=source, source_id=source_id),
        content_ref=f"contract://{source}/{source_id}",
        mime_type="text/plain",
        provenance=Provenance(fetched_at=datetime(2026, 1, 1, tzinfo=UTC), fetched_by="contract"),
    )


def _state(key: RecordKey, content_hash: str = "hash-1") -> RecordState:
    return RecordState(
        key=key, fingerprint="fp-1", content_hash=content_hash, status=RecordStatus.DONE
    )


class ConnectorContract:
    """What every Connector must do. Override the `connector` fixture.

    The `connector` fixture must point at a Source holding at least one Record,
    and the Source must not change while the checks run.
    """

    @pytest.fixture
    def connector(self) -> Connector:
        raise NotImplementedError("Override the `connector` fixture with the Connector under test")

    def test_records_have_unique_non_empty_keys(self, connector: Connector) -> None:
        records = run(_fetch_all(connector))
        assert records, "the `connector` fixture's Source must hold at least one Record"
        for record in records:
            assert record.key.source.strip(), f"{record.key!r} has no source name"
            assert record.key.source_id.strip(), f"{record.key!r} has no source id"
        keys = [record.key for record in records]
        assert len(set(keys)) == len(keys), "two Records share a key"

    def test_records_carry_the_connectors_source(self, connector: Connector) -> None:
        """The Pipeline removes a Source's vanished Records by this name, so it must match."""
        for record in run(_fetch_all(connector)):
            foreign = f"{record.key} does not belong to Source {connector.source!r}"
            assert record.key.source == connector.source, foreign

    def test_fingerprints_are_stable_across_fetches(self, connector: Connector) -> None:
        async def check() -> None:
            async with opened(connector) as c:
                first = {record.key: record.fingerprint async for record in c.fetch()}
                second = {record.key: record.fingerprint async for record in c.fetch()}
                assert first == second, "an unchanged Source must give the same Fingerprints"

        run(check())

    def test_every_record_loads(self, connector: Connector) -> None:
        async def check() -> None:
            async with opened(connector) as c:
                async for record in c.fetch():
                    payload = await c.load(record)
                    assert isinstance(payload, bytes), f"{record.key} did not load as bytes"

        run(check())

    def test_reopens_cleanly_after_a_partial_fetch(self, connector: Connector) -> None:
        """Stopping early and closing must release everything, so the next run starts fresh."""

        async def check() -> None:
            async with opened(connector) as c:
                records = c.fetch()
                first = await anext(records)
                aclose = getattr(records, "aclose", None)
                if aclose is not None:
                    await aclose()
            again = await _fetch_all(connector)
            assert first.key in {record.key for record in again}

        run(check())


async def _fetch_all(connector: Connector) -> list[Record]:
    async with opened(connector) as c:
        return [record async for record in c.fetch()]


class ExtractorContract:
    """What every Extractor must do. Override `extractor` and `payload`.

    `payload` is a sample of the bytes the extractor reads (a small PDF for a PDF
    extractor); override `record` too if the extractor looks at the Record.
    Offsets are checked only where a section has both `start` and `end`.
    """

    @pytest.fixture
    def extractor(self) -> Extractor:
        raise NotImplementedError("Override the `extractor` fixture with the Extractor under test")

    @pytest.fixture
    def payload(self) -> bytes:
        raise NotImplementedError("Override `payload` with sample bytes the extractor can read")

    @pytest.fixture
    def record(self) -> Record:
        return self.sample_record()

    @staticmethod
    def sample_record() -> Record:
        return make_record("sample")

    def test_payload_gives_non_blank_content(
        self, extractor: Extractor, record: Record, payload: bytes
    ) -> None:
        content = _extract(extractor, record, payload)
        assert any(section.text.strip() for section in content.sections)

    def test_same_payload_gives_same_content(
        self, extractor: Extractor, record: Record, payload: bytes
    ) -> None:
        first = _extract(extractor, record, payload)
        second = _extract(extractor, record, payload)
        unstable = "extraction must be deterministic, or every run would look like a change"
        assert first.content_hash() == second.content_hash(), unstable

    def test_section_offsets_match_their_text(
        self, extractor: Extractor, record: Record, payload: bytes
    ) -> None:
        for index, section in enumerate(_extract(extractor, record, payload).sections):
            start, end = section.position.start, section.position.end
            if start is not None and end is not None:
                held = len(section.text)
                assert end - start == held, f"section {index} spans {end - start} but holds {held}"

    def test_sections_are_in_order_without_overlap(
        self, extractor: Extractor, record: Record, payload: bytes
    ) -> None:
        previous_end = 0
        for index, section in enumerate(_extract(extractor, record, payload).sections):
            start, end = section.position.start, section.position.end
            if start is not None and end is not None:
                assert start >= previous_end, (
                    f"section {index} starts at {start}, before the previous one ends"
                    f" ({previous_end})"
                )
                previous_end = end


def _extract(extractor: Extractor, record: Record, payload: bytes) -> Content:
    async def go() -> Content:
        async with opened(extractor) as e:
            return await e.extract(record, payload)

    return run(go())


_FIRST_PAGE = (
    "The road to the northern districts was rebuilt in 2019, cutting the travel time "
    "from mountain villages to the nearest health post from four hours to ninety minutes."
)
_SECOND_PAGE = (
    "Girls' secondary school enrolment rose by a third once the stipend began.\n\n"
    "The stipend is paid each term to families whose daughters attend at least "
    "eighty percent of classes."
)


def _section(text: str, start: int, page: int) -> Section:
    return Section(text=text, position=Position(start=start, end=start + len(text), page=page))


class ChunkerContract:
    """What every Chunker must do. Override `chunker` and `max_chunk_size`.

    The checks cut `content` (by default a two-page sample with a blank section
    between the pages) from `record`; override those fixtures to use your own.
    Sizes are in characters unless you override `chunk_size` (and `size_unit`),
    for example to count a token chunker's tokens.
    """

    #: What `chunk_size` counts, for failure messages.
    size_unit = "characters"

    def chunk_size(self, text: str) -> int:
        """The size of one Chunk's text, in the units `max_chunk_size` uses."""
        return len(text)

    @pytest.fixture
    def chunker(self) -> Chunker:
        raise NotImplementedError("Override the `chunker` fixture with the Chunker under test")

    @pytest.fixture
    def max_chunk_size(self) -> int:
        """The largest Chunk, as `chunk_size` measures it, the `chunker` fixture may produce."""
        raise NotImplementedError("Override `max_chunk_size` to match the `chunker` fixture")

    @pytest.fixture
    def record(self) -> Record:
        return self.sample_record()

    @pytest.fixture
    def content(self) -> Content:
        return self.sample_content()

    @staticmethod
    def sample_record() -> Record:
        return make_record("report.pdf")

    @staticmethod
    def sample_content() -> Content:
        blank_start = len(_FIRST_PAGE)
        second_start = blank_start + 1000  # offsets need not be contiguous
        return Content(
            sections=(
                _section(_FIRST_PAGE, 0, page=1),
                _section("  \n\t ", blank_start, page=1),
                _section(_SECOND_PAGE, second_start, page=2),
            )
        )

    def test_chunks_trace_to_their_record(
        self, chunker: Chunker, record: Record, content: Content
    ) -> None:
        chunks = _chunk(chunker, record, content)
        assert chunks, "non-empty Content must give at least one Chunk"
        assert all(chunk.key == record.key for chunk in chunks)
        assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))

    def test_chunk_positions_point_at_their_text(
        self, chunker: Chunker, record: Record, content: Content
    ) -> None:
        for chunk in _chunk(chunker, record, content):
            assert _content_holds(content, chunk), (
                f"Chunk {chunk.ordinal} at {chunk.position} is not the text {chunk.text!r}"
                " of one section, nor of the sections it spans joined by '\\n'"
            )

    def test_no_chunk_is_empty(self, chunker: Chunker, record: Record, content: Content) -> None:
        for chunk in _chunk(chunker, record, content):
            assert chunk.text.strip(), f"Chunk {chunk.ordinal} is empty or only whitespace"

    def test_no_chunk_exceeds_the_size_limit(
        self, chunker: Chunker, record: Record, content: Content, max_chunk_size: int
    ) -> None:
        for chunk in _chunk(chunker, record, content):
            size = self.chunk_size(chunk.text)
            assert size <= max_chunk_size, f"Chunk {chunk.ordinal} has {size} {self.size_unit}"

    def test_blank_content_gives_no_chunks(self, chunker: Chunker, record: Record) -> None:
        assert _chunk(chunker, record, Content(sections=())) == []
        blank = Content(sections=(_section(" \n ", 0, page=1),))
        assert _chunk(chunker, record, blank) == []


def _chunk(chunker: Chunker, record: Record, content: Content) -> list[Chunk]:
    async def go() -> list[Chunk]:
        async with opened(chunker) as c:
            return list(await c.chunk(record, content))

    return run(go())


def _content_holds(content: Content, chunk: Chunk) -> bool:
    """True if the Chunk's text is what sits at its Position.

    A Chunk usually lies inside one section. One that spans sections holds the
    part of each section inside its `[start, end)`, joined by "\\n" (a page break
    reads as a line break), and its Position runs from the first section's page
    to the last one's.
    """
    return any(_section_holds(s, chunk) for s in content.sections) or _sections_hold(
        content.sections, chunk
    )


def _section_holds(section: Section, chunk: Chunk) -> bool:
    """True if the Chunk's Position lies in this section and its text is what sits there."""
    at, of = chunk.position, section.position
    if (at.page, at.page_end, at.row) != (of.page, of.page_end, of.row):
        return False
    if at.start is None or at.end is None or of.start is None or of.end is None:
        return at.start is None and chunk.text in section.text
    if not of.start <= at.start <= at.end <= of.end:
        return False
    return section.text[at.start - of.start : at.end - of.start] == chunk.text


def _sections_hold(sections: Sequence[Section], chunk: Chunk) -> bool:
    """True if the Chunk spans two or more sections and is their parts joined by "\\n"."""
    at = chunk.position
    if at.start is None or at.end is None:
        return False
    start, end = at.start, at.end
    spanned = [
        s
        for s in sections
        if s.position.start is not None
        and s.position.end is not None
        and s.position.start < end
        and start < s.position.end
    ]
    if len(spanned) < 2:
        return False
    first, last = spanned[0].position, spanned[-1].position
    assert first.start is not None and last.end is not None
    if not (first.start <= start and end <= last.end):
        return False
    if (at.page, at.page_end or at.page) != (first.page, last.page):
        return False
    parts = []
    for section in spanned:
        offset = section.position.start
        assert offset is not None
        parts.append(section.text[max(start, offset) - offset : end - offset])
    return SECTION_JOINER.join(parts) == chunk.text


_TEXTS = (
    "Rice harvest",
    "Rural roads cut travel time to health posts",
    "Girls' secondary school enrolment rose once the stipend began",
)


class EmbedderContract:
    """What every Embedder must do. Override the `embedder` fixture.

    `tolerance` allows for providers whose vectors vary slightly between calls.
    """

    tolerance = 1e-4

    @pytest.fixture
    def embedder(self) -> Embedder:
        raise NotImplementedError("Override the `embedder` fixture with the Embedder under test")

    def test_vectors_have_the_declared_dimensions(self, embedder: Embedder) -> None:
        async def check() -> None:
            async with opened(embedder) as e:
                dimensions = e.identity.dimensions
                for vector in await e.embed_documents(_TEXTS):
                    assert len(vector) == dimensions
                assert len(await e.embed_query(_TEXTS[0])) == dimensions

        run(check())

    def test_documents_get_one_vector_each_in_order(self, embedder: Embedder) -> None:
        async def check() -> None:
            async with opened(embedder) as e:
                batch = [list(vector) for vector in await e.embed_documents(_TEXTS)]
                assert len(batch) == len(_TEXTS), "one vector per text"
                for text, vector in zip(_TEXTS, batch, strict=True):
                    (alone,) = await e.embed_documents([text])
                    expected = pytest.approx(list(alone), abs=self.tolerance)
                    assert vector == expected, f"{text!r} embeds differently in a batch"

        run(check())

    def test_empty_batch_gives_no_vectors(self, embedder: Embedder) -> None:
        async def check() -> None:
            async with opened(embedder) as e:
                assert list(await e.embed_documents([])) == []

        run(check())


def _embedded(
    key: RecordKey,
    count: int,
    dimensions: int,
    label: str = "v1",
    filters: FilterFields | None = None,
    model: str = "model-a",
) -> list[EmbeddedChunk]:
    """`count` Chunks of one Record, each with a distinct non-zero vector from `model`."""
    chunks: list[EmbeddedChunk] = []
    for ordinal in range(count):
        vector = [0.1] * dimensions
        vector[ordinal % dimensions] = 1.0 + ordinal
        chunks.append(
            EmbeddedChunk(
                chunk=Chunk(
                    key=key,
                    ordinal=ordinal,
                    text=f"{label} chunk {ordinal} of {key}",
                    position=Position(start=ordinal * 10, end=ordinal * 10 + 10),
                    filters=filters or FilterFields(),
                ),
                vector=tuple(vector),
                embedder=_identity(dimensions, model),
            )
        )
    return chunks


def _identity(dimensions: int, model: str = "model-a") -> EmbedderIdentity:
    """The embedder the Sink checks write and search with, unless one says otherwise."""
    return EmbedderIdentity(provider="contract", model=model, dimensions=dimensions)


class SinkContract:
    """What every Sink must do. Override the `sink` fixture, and `dimensions` if needed.

    The checks observe a Sink through `Searchable.search`. A Sink that cannot
    search (a graph, say) must override `stored_chunks` to read back what it holds.
    A Sink that keeps no vectors sets `holds_vectors = False`: it is bound to no
    embedder, so the checks of the embedder binding (ADR 0003) skip it.
    """

    #: Enough to return every Chunk any check writes.
    search_limit = 1000

    #: Whether the Sink keeps vectors, and so is bound to one embedder.
    holds_vectors = True

    @pytest.fixture
    def sink(self) -> Sink:
        raise NotImplementedError("Override the `sink` fixture with the Sink under test")

    @pytest.fixture
    def dimensions(self) -> int:
        """Vector length the checks write; the `sink` fixture may depend on it."""
        return 4

    async def stored_chunks(
        self, sink: Sink, key: RecordKey, dimensions: int, model: str = "model-a"
    ) -> list[Chunk]:
        """Every Chunk the Sink holds for this Record, in ordinal order.

        `model` names the embedder the Sink's vectors came from (see `_identity`).
        """
        if not isinstance(sink, Searchable):
            raise NotImplementedError(
                f"{type(sink).__name__} is not Searchable: override stored_chunks()"
            )
        hits = await sink.search(
            [1.0] * dimensions, self.search_limit, embedder=_identity(dimensions, model)
        )
        return sorted((hit.chunk for hit in hits if hit.chunk.key == key), key=_by_ordinal)

    def test_replacing_a_record_twice_leaves_one_copy(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                key = make_record().key
                chunks = _embedded(key, 3, dimensions)
                await s.replace(key, chunks)
                await s.replace(key, chunks)
                assert await self.stored_chunks(s, key, dimensions) == [c.chunk for c in chunks]

        run(check())

    def test_replace_with_fewer_chunks_removes_the_rest(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                key = make_record().key
                await s.replace(key, _embedded(key, 3, dimensions, label="old"))
                newer = _embedded(key, 1, dimensions, label="new")
                await s.replace(key, newer)
                assert await self.stored_chunks(s, key, dimensions) == [newer[0].chunk]
                await s.replace(key, [])
                assert await self.stored_chunks(s, key, dimensions) == []

        run(check())

    def test_replacing_one_record_leaves_others_untouched(
        self, sink: Sink, dimensions: int
    ) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                kept, changed = make_record("kept").key, make_record("changed").key
                kept_chunks = _embedded(kept, 2, dimensions)
                await s.replace(kept, kept_chunks)
                await s.replace(changed, _embedded(changed, 2, dimensions))
                await s.replace(changed, _embedded(changed, 1, dimensions, label="v2"))
                assert await self.stored_chunks(s, kept, dimensions) == [
                    c.chunk for c in kept_chunks
                ]

        run(check())

    def test_writing_with_another_embedder_is_refused(self, sink: Sink, dimensions: int) -> None:
        """ADR 0003: vectors from two models are not comparable, so one index holds one."""
        self._skip_unless_it_holds_vectors()

        async def check() -> None:
            async with opened(sink) as s:
                first, second = make_record("first").key, make_record("second").key
                kept = _embedded(first, 2, dimensions)
                await s.replace(first, kept)
                with pytest.raises(EmbedderMismatchError):
                    await s.replace(second, _embedded(second, 2, dimensions, model="model-b"))
                with pytest.raises(EmbedderMismatchError):
                    await s.replace(first, _embedded(first, 1, dimensions, model="model-b"))
                assert await self.stored_chunks(s, first, dimensions) == [c.chunk for c in kept]
                assert await self.stored_chunks(s, second, dimensions) == []

        run(check())

    def test_a_refused_first_write_binds_nothing(self, sink: Sink, dimensions: int) -> None:
        self._skip_unless_it_holds_vectors()

        async def check() -> None:
            async with opened(sink) as s:
                key = make_record().key
                mixed = [
                    *_embedded(key, 1, dimensions),
                    *_embedded(make_record("other").key, 1, dimensions, model="model-b"),
                ]
                with pytest.raises(EmbedderMismatchError):
                    await s.replace(key, mixed)
                written = _embedded(key, 1, dimensions, model="model-b")
                await s.replace(key, written)  # the index is still free to bind
                assert await self.stored_chunks(s, key, dimensions, model="model-b") == [
                    c.chunk for c in written
                ]

        run(check())

    def _skip_unless_it_holds_vectors(self) -> None:
        if not self.holds_vectors:
            pytest.skip("the Sink keeps no vectors, so it is bound to no embedder")

    # -- RecordAware Sinks only --------------------------------------------

    def test_replace_record_replaces_like_replace(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                if not isinstance(s, RecordAware):
                    pytest.skip(f"{type(s).__name__} is not RecordAware")
                record = make_record()
                key = record.key
                await s.replace_record(record, _embedded(key, 3, dimensions, label="old"))
                newer = _embedded(key, 2, dimensions, label="new")
                await s.replace_record(record, newer)
                await s.replace_record(record, newer)
                assert await self.stored_chunks(s, key, dimensions) == [c.chunk for c in newer]
                await s.replace(key, [])
                assert await self.stored_chunks(s, key, dimensions) == []

        run(check())

    # -- Inspectable Sinks only --------------------------------------------

    def test_an_inspectable_sink_lists_what_it_holds_for_a_record(
        self, sink: Sink, dimensions: int
    ) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                if not isinstance(s, Inspectable):
                    pytest.skip(f"{type(s).__name__} is not Inspectable")
                key, other = make_record("one").key, make_record("two").key
                filters = FilterFields(country="Kenya", language="English", date=date(2020, 1, 2))
                written = _embedded(key, 3, dimensions, filters=filters)
                await s.replace(key, written)
                await s.replace(other, _embedded(other, 1, dimensions))
                assert list(await s.chunks(key)) == [c.chunk for c in written]
                await s.replace(key, [])
                assert list(await s.chunks(key)) == []
                assert len(await s.chunks(other)) == 1
                assert list(await s.chunks(make_record("never").key)) == []

        run(check())

    # -- Explorable Sinks only --------------------------------------------

    def test_an_explorable_sink_shows_the_neighbourhood_of_a_record_it_holds(
        self, sink: Sink, dimensions: int
    ) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                if not isinstance(s, Explorable):
                    pytest.skip(f"{type(s).__name__} is not Explorable")
                key = make_record("one").key
                assert await s.neighbourhood(key) is None
                await s.replace(key, _embedded(key, 2, dimensions))
                found = await s.neighbourhood(key)
                assert found is not None and found.key == key
                assert key in [node.key for node in found.nodes], "the Record is a node"
                await s.replace(key, [])
                assert await s.neighbourhood(key) is None

        run(check())

    # -- Expandable Sinks only ---------------------------------------------

    def test_an_expandable_sink_relates_nothing_to_records_without_links(
        self, sink: Sink, dimensions: int
    ) -> None:
        """Plain `replace` writes no links (ADR 0011), so nothing is related through them."""

        async def check() -> None:
            async with opened(sink) as s:
                if not isinstance(s, Expandable):
                    pytest.skip(f"{type(s).__name__} is not Expandable")
                one, two = make_record("one").key, make_record("two").key
                assert await s.related([one], 5) == [], "a Record it does not hold"
                for key in (one, two):
                    await s.replace(key, _embedded(key, 2, dimensions))
                assert await s.related([one, two], 5) == []

        run(check())

    # -- Searchable Sinks only ---------------------------------------------

    def test_searching_with_another_embedder_is_refused(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                searchable = _searchable_or_skip(s)
                key = make_record().key
                await s.replace(key, _embedded(key, 2, dimensions))
                with pytest.raises(EmbedderMismatchError):
                    await searchable.search(
                        [1.0] * dimensions, 2, embedder=_identity(dimensions, "model-b")
                    )

        run(check())

    def test_search_returns_at_most_k_hits(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                searchable = _searchable_or_skip(s)
                key = make_record().key
                await s.replace(key, _embedded(key, 3, dimensions))
                hits = await searchable.search(
                    [1.0] * dimensions, 2, embedder=_identity(dimensions)
                )
                assert len(hits) == 2

        run(check())

    def test_search_ranks_the_matching_vector_first(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                searchable = _searchable_or_skip(s)
                key = make_record().key
                chunks = _embedded(key, 3, dimensions)
                await s.replace(key, chunks)
                hits = await searchable.search(chunks[1].vector, 3, embedder=_identity(dimensions))
                assert hits[0].chunk == chunks[1].chunk
                scores = [hit.score for hit in hits]
                assert scores == sorted(scores, reverse=True), "hits must be best first"

        run(check())

    def test_search_keeps_only_chunks_the_filters_allow(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                searchable = _searchable_or_skip(s)
                kenya = FilterFields(
                    country="Kenya",
                    language="English",
                    document_type="Report",
                    date=date(2021, 3, 1),
                )
                peru = FilterFields(
                    country="Peru",
                    language="French",
                    document_type="Brief",
                    date=date(2019, 6, 30),
                )
                records = {
                    "kenya": (make_record("kenya").key, kenya),
                    "peru": (make_record("peru").key, peru),
                    "untagged": (make_record("untagged", source="other").key, FilterFields()),
                }
                for key, fields in records.values():
                    await s.replace(key, _embedded(key, 2, dimensions, filters=fields))

                async def found(filters: SearchFilters | None) -> set[str]:
                    hits = await searchable.search(
                        [1.0] * dimensions,
                        self.search_limit,
                        filters,
                        embedder=_identity(dimensions),
                    )
                    return {hit.chunk.key.source_id for hit in hits}

                assert await found(None) == set(records)
                assert await found(SearchFilters()) == set(records)
                assert await found(SearchFilters(sources=["other"])) == {"untagged"}
                assert await found(SearchFilters(countries=["Kenya"])) == {"kenya"}
                assert await found(SearchFilters(languages=["French"])) == {"peru"}
                assert await found(SearchFilters(document_types=["Report"])) == {"kenya"}
                assert await found(SearchFilters(date_from=date(2020, 1, 1))) == {"kenya"}
                assert await found(SearchFilters(date_to=date(2019, 6, 30))) == {"peru"}
                these = SearchFilters(records=[records["kenya"][0], records["untagged"][0]])
                assert await found(these) == {"kenya", "untagged"}
                both = SearchFilters(countries=["Kenya", "Peru"], languages=["French"])
                assert await found(both) == {"peru"}, "filters must all hold at once"
                hits = await searchable.search(
                    [1.0] * dimensions,
                    1,
                    SearchFilters(countries=["Peru"]),
                    embedder=_identity(dimensions),
                )
                assert [hit.chunk.filters for hit in hits] == [peru], "k applies after filtering"

        run(check())


def _by_ordinal(chunk: Chunk) -> int:
    return chunk.ordinal


def _searchable_or_skip(sink: Sink) -> Searchable:
    if not isinstance(sink, Searchable):
        pytest.skip(f"{type(sink).__name__} is not Searchable")
    return sink


def _keyword_chunks(
    key: RecordKey, texts: Sequence[str], dimensions: int, filters: FilterFields | None = None
) -> list[EmbeddedChunk]:
    """Chunks with the given texts; their vectors are placeholders keyword search never reads."""
    return [
        EmbeddedChunk(
            chunk=Chunk(
                key=key,
                ordinal=ordinal,
                text=text,
                position=Position(start=ordinal * 100, end=ordinal * 100 + len(text)),
                filters=filters or FilterFields(),
            ),
            vector=(1.0,) * dimensions,
            embedder=_identity(dimensions),
        )
        for ordinal, text in enumerate(texts)
    ]


def _keyword_searchable(sink: Sink) -> KeywordSearchable:
    if not isinstance(sink, KeywordSearchable):
        raise TypeError(f"{type(sink).__name__} is not KeywordSearchable")
    return sink


class KeywordSearchableContract:
    """What every KeywordSearchable Sink must do. Override the `sink` fixture.

    The checks write Chunks through `replace` and read them back through
    `search_text`, so the Sink under test must be both. A fixture that is not
    KeywordSearchable fails the checks loudly rather than skipping them.
    """

    #: Enough to return every Chunk any check writes.
    search_limit = 1000

    @pytest.fixture
    def sink(self) -> Sink:
        raise NotImplementedError("Override the `sink` fixture with the Sink under test")

    @pytest.fixture
    def dimensions(self) -> int:
        """Vector length the checks write; keyword search never reads the vectors."""
        return 4

    def test_an_exact_term_ranks_its_chunk_first(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                code = make_record("code").key
                rice = make_record("rice").key
                plain = make_record("plain").key
                await s.replace(
                    code, _keyword_chunks(code, ["The committee approved P174921."], dimensions)
                )
                await s.replace(
                    rice, _keyword_chunks(rice, ["Boro rice harvest rose in Sylhet."], dimensions)
                )
                await s.replace(
                    plain, _keyword_chunks(plain, ["Rice production rose sharply."], dimensions)
                )

                exact = await keyword.search_text("p174921", self.search_limit)
                assert [hit.chunk.key for hit in exact] == [code], (
                    "the exact term matches case-insensitively, and only its Chunk matches"
                )

                hits = await keyword.search_text("rice harvest", self.search_limit)
                assert [hit.chunk.key for hit in hits] == [rice, plain], (
                    "the Chunk with both query words outranks the one with only one"
                )
                scores = [hit.score for hit in hits]
                assert scores == sorted(scores, reverse=True), "hits must be best first"

        run(check())

    def test_search_text_returns_at_most_k_hits(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                for name in ("one", "two", "three"):
                    key = make_record(name).key
                    await s.replace(
                        key, _keyword_chunks(key, [f"Rural roads in {name}."], dimensions)
                    )
                hits = await keyword.search_text("roads", 2)
                assert len(hits) == 2

        run(check())

    def test_search_text_keeps_only_chunks_the_filters_allow(
        self, sink: Sink, dimensions: int
    ) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                kenya = FilterFields(
                    country="Kenya",
                    language="English",
                    document_type="Report",
                    date=date(2021, 3, 1),
                )
                peru = FilterFields(
                    country="Peru",
                    language="French",
                    document_type="Brief",
                    date=date(2019, 6, 30),
                )
                records = {
                    "kenya": (make_record("kenya").key, kenya, "Rural roads in Kenya."),
                    "peru": (make_record("peru").key, peru, "Rural roads in Peru."),
                    "untagged": (
                        make_record("untagged", source="other").key,
                        FilterFields(),
                        "Roads were rebuilt.",
                    ),
                }
                for key, fields, text in records.values():
                    await s.replace(key, _keyword_chunks(key, [text], dimensions, filters=fields))

                async def found(filters: SearchFilters | None) -> set[str]:
                    hits = await keyword.search_text("roads", self.search_limit, filters)
                    return {hit.chunk.key.source_id for hit in hits}

                assert await found(None) == set(records)
                assert await found(SearchFilters()) == set(records)
                assert await found(SearchFilters(sources=["other"])) == {"untagged"}
                assert await found(SearchFilters(countries=["Kenya"])) == {"kenya"}
                assert await found(SearchFilters(languages=["French"])) == {"peru"}
                assert await found(SearchFilters(document_types=["Report"])) == {"kenya"}
                assert await found(SearchFilters(date_from=date(2020, 1, 1))) == {"kenya"}
                assert await found(SearchFilters(date_to=date(2019, 6, 30))) == {"peru"}
                these = SearchFilters(records=[records["kenya"][0], records["untagged"][0]])
                assert await found(these) == {"kenya", "untagged"}
                both = SearchFilters(countries=["Kenya", "Peru"], languages=["French"])
                assert await found(both) == {"peru"}, "filters must all hold at once"
                hits = await keyword.search_text("roads", 1, SearchFilters(countries=["Peru"]))
                assert [hit.chunk.filters for hit in hits] == [peru], "k applies after filtering"

        run(check())

    def test_a_query_no_chunk_matches_returns_no_hits(self, sink: Sink, dimensions: int) -> None:
        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                key = make_record().key
                await s.replace(
                    key, _keyword_chunks(key, ["Rural roads cut travel time."], dimensions)
                )
                assert list(await keyword.search_text("aardvark", self.search_limit)) == []
                assert list(await keyword.search_text("", self.search_limit)) == []
                assert list(await keyword.search_text("  \n ", self.search_limit)) == []

        run(check())

    def test_a_rare_word_outweighs_a_common_one(self, sink: Sink, dimensions: int) -> None:
        """A word in most Chunks says little; one in a single Chunk says a lot (IDF)."""

        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                texts = {
                    "common": "The report said the plan met the target.",
                    "roads": "The roads were rebuilt.",
                    "harvest": "The harvest rose.",
                    "rare": "Zebra crossings were counted.",
                }
                for name, text in texts.items():
                    key = make_record(name).key
                    await s.replace(key, _keyword_chunks(key, [text], dimensions))
                hits = await keyword.search_text("the zebra", self.search_limit)
                assert hits[0].chunk.key.source_id == "rare", (
                    "the Chunk with the rare word outranks Chunks with only the common one,"
                    " however often it appears"
                )

        run(check())

    def test_a_short_chunk_beats_a_long_one_holding_the_word_once(
        self, sink: Sink, dimensions: int
    ) -> None:
        """Length normalisation: the same word once means more in a short Chunk."""

        async def check() -> None:
            async with opened(sink) as s:
                keyword = _keyword_searchable(s)
                long = make_record("long").key
                short = make_record("short").key
                await s.replace(
                    long, _keyword_chunks(long, ["Zebra " + "filler " * 30], dimensions)
                )
                await s.replace(short, _keyword_chunks(short, ["Zebra crossing."], dimensions))
                hits = await keyword.search_text("zebra", self.search_limit)
                assert [hit.chunk.key for hit in hits] == [short, long], (
                    "the long Chunk, written first, must not win on length alone"
                )

        run(check())


#: Candidates as retrieval might hand them over: the one that answers _RERANK_QUERY comes
#: last, with the lowest retrieval score, so a Reranker must read the text to lift it.
_RERANK_QUERY = "How much did the rice harvest in Bangladesh grow?"
_CANDIDATE_TEXTS = (
    ("roads", "Rural roads in Nepal cut travel time to health posts by half."),
    ("schools", "Girls' secondary school enrolment in Malawi rose once fees were removed."),
    ("rice", "Bangladesh's rice harvest grew by a fifth after irrigation was expanded."),
)


def _candidates() -> list[SearchHit]:
    hits: list[SearchHit] = []
    for rank, (name, text) in enumerate(_CANDIDATE_TEXTS):
        chunk = Chunk(
            key=make_record(name).key,
            ordinal=0,
            text=text,
            position=Position(start=0, end=len(text)),
        )
        hits.append(SearchHit(chunk=chunk, score=1.0 - rank / 10))
    return hits


class RerankerContract:
    """What every Reranker must do. Override the `reranker` fixture."""

    @pytest.fixture
    def reranker(self) -> Reranker:
        raise NotImplementedError("Override the `reranker` fixture with the Reranker under test")

    def test_returns_only_the_hits_it_was_given(self, reranker: Reranker) -> None:
        async def check() -> None:
            async with opened(reranker) as r:
                given = _candidates()
                hits = await r.rerank(_RERANK_QUERY, given, len(given))
                chunks = [hit.chunk for hit in hits]
                assert all(chunk in [hit.chunk for hit in given] for chunk in chunks), (
                    "every hit returned must hold a Chunk it was given, unchanged"
                )
                assert len(chunks) == len(given), "with k to spare, every hit comes back once"
                assert len({(c.key, c.ordinal) for c in chunks}) == len(chunks), "none twice"

        run(check())

    def test_returns_at_most_k_hits(self, reranker: Reranker) -> None:
        async def check() -> None:
            async with opened(reranker) as r:
                assert len(await r.rerank(_RERANK_QUERY, _candidates(), 2)) == 2
                assert len(await r.rerank(_RERANK_QUERY, _candidates(), 10)) == 3

        run(check())

    def test_ranks_the_chunk_that_answers_the_query_first(self, reranker: Reranker) -> None:
        async def check() -> None:
            async with opened(reranker) as r:
                hits = await r.rerank(_RERANK_QUERY, _candidates(), 3)
                assert hits[0].chunk.key.source_id == "rice", (
                    "the Chunk that answers the query comes first, whatever its retrieval rank"
                )
                scores = [hit.score for hit in hits]
                assert scores == sorted(scores, reverse=True), "hits must be best first"

        run(check())

    def test_no_hits_gives_no_hits(self, reranker: Reranker) -> None:
        async def check() -> None:
            async with opened(reranker) as r:
                assert list(await r.rerank(_RERANK_QUERY, [], 5)) == []

        run(check())


class StateStoreContract:
    """What every StateStore must do. Override the `state_store` fixture."""

    @pytest.fixture
    def state_store(self) -> StateStore:
        raise NotImplementedError("Override the `state_store` fixture with the store under test")

    def test_put_state_can_be_read_back(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                state = _state(make_record().key)
                await store.put(state)
                assert await store.get(state.key) == state

        run(check())

    def test_the_record_is_kept_with_its_state(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                record = Record.model_validate(
                    {
                        **make_record().model_dump(),
                        "fingerprint": "fp-1",
                        "metadata": {
                            "title": "Rice yields ünïcode",
                            "pages": 3,
                            "tags": ["a", "b"],
                        },
                    }
                )
                state = RecordState.model_validate(
                    {**_state(record.key).model_dump(), "record": record}
                )
                await store.put(state)
                assert await store.get(record.key) == state

        run(check())

    def test_unknown_record_has_no_state(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                assert await store.get(make_record("never-put").key) is None

        run(check())

    def test_later_put_replaces_earlier_state(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                key = make_record().key
                await store.put(_state(key, content_hash="old"))
                await store.put(_state(key, content_hash="new"))
                assert await store.get(key) == _state(key, content_hash="new")

        run(check())

    def test_keys_lists_every_record_of_one_source(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                first, second = make_record("one").key, make_record("two").key
                elsewhere = make_record("one", source="elsewhere").key
                for key in (first, second, elsewhere):
                    await store.put(_state(key))
                assert sorted(await store.keys(first.source), key=str) == [first, second]
                assert list(await store.keys("no-such-source")) == []

        run(check())

    def test_deleted_record_is_gone(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                gone, kept = make_record("gone").key, make_record("kept").key
                await store.put(_state(gone))
                await store.put(_state(kept))
                await store.delete(gone)
                await store.delete(make_record("never-put").key)  # not an error
                assert await store.get(gone) is None
                assert await store.get(kept) == _state(kept)
                assert list(await store.keys(gone.source)) == [kept]

        run(check())

    def test_records_from_different_sources_are_kept_apart(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                first = make_record("same-id", source="source-a").key
                second = make_record("same-id", source="source-b").key
                await store.put(_state(first, content_hash="a"))
                await store.put(_state(second, content_hash="b"))
                assert await store.get(first) == _state(first, content_hash="a")
                assert await store.get(second) == _state(second, content_hash="b")

        run(check())

    def test_events_are_read_back_per_run_in_order(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                first, second = _run_events("run-a"), _run_events("run-b")
                for pair in zip(first, second, strict=True):  # two runs, interleaved
                    for event in pair:
                        await store.add_event(event)
                assert list(await store.events("run-a")) == first
                assert list(await store.events("run-b")) == second
                assert list(await store.events("no-such-run")) == []

        run(check())

    def test_event_text_comes_back_unchanged(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                # Exception messages can hold anything, a NUL character included.
                event = RunFinished(run_id="run-a", aborted='Error: "a\x00b" \\ \u00e9 \U0001f600')
                await store.add_event(event)
                assert list(await store.events("run-a")) == [event]

        run(check())

    def test_runs_are_listed_oldest_first(self, state_store: StateStore) -> None:
        async def check() -> None:
            async with opened(state_store) as store:
                assert list(await store.runs()) == []
                for run_id in ("run-b", "run-a", "run-c"):  # not in alphabetical order
                    await store.add_event(RunStarted(run_id=run_id))
                await store.add_event(RunFinished(run_id="run-b"))
                assert list(await store.runs()) == ["run-b", "run-a", "run-c"]

        run(check())


def _run_events(run_id: str) -> list[PipelineEvent]:
    """One of every event type, with every field set, as one run would emit them."""
    key = make_record(f"{run_id}-record").key
    at = datetime(2026, 1, 1, 12, 30, 15, 123456, tzinfo=UTC)
    return [
        RunStarted(run_id=run_id, at=at),
        StageStarted(run_id=run_id, at=at, key=key, stage=Stage.EMBEDDING),
        RecordSkipped(run_id=run_id, at=at, key=key, reason=SkipReason.SAME_CONTENT),
        ChunksIndexed(run_id=run_id, at=at, key=key, chunks=3),
        RecordFailed(run_id=run_id, at=at, key=key, stage=Stage.SINK, reason="down", removing=True),
        RecordRemoved(run_id=run_id, at=at, key=key),
        RunFinished(run_id=run_id, at=at, aborted="SinkError: down"),
    ]
