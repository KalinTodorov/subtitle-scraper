"""Each contract check must be able to fail: a deliberately broken implementation trips it.

The real implementations pass their suites in test_component_contracts.py. These tests
show the suites are not vacuous, by calling one check directly with a component that
breaks exactly the rule that check enforces.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from libai.core import (
    Chunk,
    Content,
    EmbeddedChunk,
    EmbedderIdentity,
    PipelineEvent,
    Position,
    Provenance,
    Record,
    RecordKey,
    RecordState,
    RecordStatus,
    SearchFilters,
    SearchHit,
    Section,
)
from libai.testing import (
    ChunkerContract,
    ConnectorContract,
    EmbedderContract,
    ExtractorContract,
    KeywordSearchableContract,
    RerankerContract,
    SinkContract,
    StateStoreContract,
)


class ForgetfulStateStore:
    """Accepts every put and remembers none of them."""

    async def get(self, key: RecordKey) -> RecordState | None:
        return None

    async def put(self, state: RecordState) -> None:
        pass

    async def keys(self, source: str) -> Sequence[RecordKey]:
        return []

    async def delete(self, key: RecordKey) -> None:
        pass

    async def add_event(self, event: PipelineEvent) -> None:
        pass

    async def runs(self) -> Sequence[str]:
        return []

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        return []


def test_state_store_contract_catches_a_store_that_forgets() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_put_state_can_be_read_back(ForgetfulStateStore())


class DictStateStore:
    """A correct in-memory StateStore that the broken ones below each bend one way."""

    def __init__(self) -> None:
        self._states: dict[RecordKey, RecordState] = {}
        self._events: list[PipelineEvent] = []

    async def get(self, key: RecordKey) -> RecordState | None:
        return self._states.get(key)

    async def put(self, state: RecordState) -> None:
        self._states[state.key] = state

    async def keys(self, source: str) -> Sequence[RecordKey]:
        return [key for key in self._states if key.source == source]

    async def delete(self, key: RecordKey) -> None:
        self._states.pop(key, None)

    async def add_event(self, event: PipelineEvent) -> None:
        self._events.append(event)

    async def runs(self) -> Sequence[str]:
        return list(dict.fromkeys(event.run_id for event in self._events))

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        return [event for event in self._events if event.run_id == run_id]


def test_state_store_contract_accepts_the_well_behaved_fake() -> None:
    contract = StateStoreContract()
    contract.test_put_state_can_be_read_back(DictStateStore())
    contract.test_keys_lists_every_record_of_one_source(DictStateStore())
    contract.test_deleted_record_is_gone(DictStateStore())
    contract.test_events_are_read_back_per_run_in_order(DictStateStore())
    contract.test_runs_are_listed_oldest_first(DictStateStore())


class FirstWriteWinsStateStore(DictStateStore):
    """Ignores every put after the first one for a key."""

    async def put(self, state: RecordState) -> None:
        self._states.setdefault(state.key, state)


def test_state_store_contract_catches_a_store_that_never_overwrites() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_later_put_replaces_earlier_state(FirstWriteWinsStateStore())


class SourceIdOnlyStateStore(ForgetfulStateStore):
    """Keys states by source id alone, so two Sources with the same id collide."""

    def __init__(self) -> None:
        self._states: dict[str, RecordState] = {}

    async def get(self, key: RecordKey) -> RecordState | None:
        state = self._states.get(key.source_id)
        return state.model_copy(update={"key": key}) if state else None

    async def put(self, state: RecordState) -> None:
        self._states[state.key.source_id] = state


def test_state_store_contract_catches_keys_that_ignore_the_source() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_records_from_different_sources_are_kept_apart(
            SourceIdOnlyStateStore()
        )


class EverySourceStateStore(DictStateStore):
    """Lists the keys of every Source, whichever one was asked for."""

    async def keys(self, source: str) -> Sequence[RecordKey]:
        return list(self._states)


def test_state_store_contract_catches_keys_from_other_sources() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_keys_lists_every_record_of_one_source(EverySourceStateStore())


class UndeletableStateStore(DictStateStore):
    """Accepts every delete and keeps the state anyway."""

    async def delete(self, key: RecordKey) -> None:
        pass


def test_state_store_contract_catches_a_delete_that_keeps_the_state() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_deleted_record_is_gone(UndeletableStateStore())


class InventiveStateStore(ForgetfulStateStore):
    """Claims every Record was already ingested."""

    async def get(self, key: RecordKey) -> RecordState | None:
        return RecordState(key=key, fingerprint=None, content_hash="?", status=RecordStatus.DONE)


def test_state_store_contract_catches_a_store_that_invents_state() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_unknown_record_has_no_state(InventiveStateStore())


class NewestFirstStateStore(DictStateStore):
    """Hands a run's events back newest first."""

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        return list(reversed(await super().events(run_id)))


def test_state_store_contract_catches_events_out_of_order() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_events_are_read_back_per_run_in_order(NewestFirstStateStore())


class SortedRunsStateStore(DictStateStore):
    """Lists runs by id rather than by when they started."""

    async def runs(self) -> Sequence[str]:
        return sorted(await super().runs())


def test_state_store_contract_catches_runs_listed_out_of_order() -> None:
    with pytest.raises(AssertionError):
        StateStoreContract().test_runs_are_listed_oldest_first(SortedRunsStateStore())


class AppendingSink:
    """Adds a Record's Chunks to what it already holds instead of replacing them."""

    def __init__(self) -> None:
        self.items: list[EmbeddedChunk] = []

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        self.items.extend(chunks)

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        return [SearchHit(chunk=item.chunk, score=0.0) for item in self.items][:k]


def test_sink_contract_catches_a_sink_that_appends_on_replace() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_replacing_a_record_twice_leaves_one_copy(AppendingSink(), 4)


class ForgetEverythingSink(AppendingSink):
    """Treats each replace as a reset of everything the Sink holds."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        self.items = list(chunks)


def test_sink_contract_catches_a_sink_that_drops_other_records() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_replacing_one_record_leaves_others_untouched(ForgetEverythingSink(), 4)


def test_sink_contract_catches_a_sink_that_keeps_chunks_a_record_lost() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_replace_with_fewer_chunks_removes_the_rest(AppendingSink(), 4)


class UnrankedSink(AppendingSink):
    """Returns every Chunk in insertion order, ignoring both k and the query."""

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        return [SearchHit(chunk=item.chunk, score=float(i)) for i, item in enumerate(self.items)]


def test_sink_contract_catches_search_that_ignores_k() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_search_returns_at_most_k_hits(UnrankedSink(), 4)


def test_sink_contract_catches_search_that_does_not_rank() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_search_ranks_the_matching_vector_first(UnrankedSink(), 4)


class FilterAfterKSink(AppendingSink):
    """Filters, but only among the k best hits, so a filter can leave fewer than k."""

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        best = [SearchHit(chunk=item.chunk, score=0.0) for item in self.items][:k]
        return [hit for hit in best if (filters or SearchFilters()).matches(hit.chunk)]


def test_sink_contract_catches_a_sink_that_takes_any_embedder() -> None:
    with pytest.raises(pytest.fail.Exception):
        SinkContract().test_writing_with_another_embedder_is_refused(ForgetEverythingSink(), 4)


def test_sink_contract_catches_search_that_takes_any_embedder() -> None:
    with pytest.raises(pytest.fail.Exception):
        SinkContract().test_searching_with_another_embedder_is_refused(AppendingSink(), 4)


def test_sink_contract_catches_search_that_ignores_filters() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_search_keeps_only_chunks_the_filters_allow(AppendingSink(), 4)


def test_sink_contract_catches_filtering_after_taking_k() -> None:
    with pytest.raises(AssertionError):
        SinkContract().test_search_keeps_only_chunks_the_filters_allow(FilterAfterKSink(), 4)


_WORDS = re.compile(r"\w+")


class WordCountSink:
    """Scores a Chunk by how many of the query's words it holds, best first.

    Correct about replace, k, filters and empty answers; it knows nothing of
    IDF or Chunk length, which the last two keyword checks demand. Subclasses
    bend one of the other rules each.
    """

    def __init__(self) -> None:
        self.items: list[EmbeddedChunk] = []

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        self.items = [item for item in self.items if item.chunk.key != key] + list(chunks)

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        words = set(_WORDS.findall(self._fold(query)))
        hits: list[SearchHit] = []
        for item in self.items:
            if not (filters or SearchFilters()).matches(item.chunk):
                continue
            score = float(len(words & set(_WORDS.findall(self._fold(item.chunk.text)))))
            if score > 0:
                hits.append(SearchHit(chunk=item.chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]

    @staticmethod
    def _fold(text: str) -> str:
        return text.lower()


def test_keyword_contract_accepts_the_word_count_fake() -> None:
    contract = KeywordSearchableContract()
    contract.test_an_exact_term_ranks_its_chunk_first(WordCountSink(), 4)
    contract.test_search_text_returns_at_most_k_hits(WordCountSink(), 4)
    contract.test_search_text_keeps_only_chunks_the_filters_allow(WordCountSink(), 4)
    contract.test_a_query_no_chunk_matches_returns_no_hits(WordCountSink(), 4)


class CaseSensitiveKeywordSink(WordCountSink):
    """Matches words as written, so a lowercase query misses an uppercase code."""

    @staticmethod
    def _fold(text: str) -> str:
        return text


def test_keyword_contract_catches_case_sensitive_matching() -> None:
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_an_exact_term_ranks_its_chunk_first(
            CaseSensitiveKeywordSink(), 4
        )


class KIgnoringKeywordSink(WordCountSink):
    """Returns every matching Chunk, whatever k says."""

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        return await super().search_text(query, 1000, filters)


def test_keyword_contract_catches_search_text_that_ignores_k() -> None:
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_search_text_returns_at_most_k_hits(
            KIgnoringKeywordSink(), 4
        )


class FilterIgnoringKeywordSink(WordCountSink):
    """Returns matching Chunks of every Record, whatever the filters say."""

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        return await super().search_text(query, k, None)


def test_keyword_contract_catches_search_text_that_ignores_filters() -> None:
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_search_text_keeps_only_chunks_the_filters_allow(
            FilterIgnoringKeywordSink(), 4
        )


class FilterAfterKKeywordSink(WordCountSink):
    """Filters, but only among the k best hits, so a filter can leave fewer than k."""

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        best = await super().search_text(query, k, None)
        return [hit for hit in best if (filters or SearchFilters()).matches(hit.chunk)]


def test_keyword_contract_catches_filtering_after_taking_k() -> None:
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_search_text_keeps_only_chunks_the_filters_allow(
            FilterAfterKKeywordSink(), 4
        )


class ZeroScoreKeywordSink(WordCountSink):
    """Pads the answer with every other Chunk at score zero."""

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        hits = list(await super().search_text(query, k, filters))
        found = {hit.chunk.chunk_id for hit in hits}
        hits.extend(
            SearchHit(chunk=item.chunk, score=0.0)
            for item in self.items
            if item.chunk.chunk_id not in found and (filters or SearchFilters()).matches(item.chunk)
        )
        return hits


def test_keyword_contract_catches_hits_that_match_no_query_word() -> None:
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_a_query_no_chunk_matches_returns_no_hits(
            ZeroScoreKeywordSink(), 4
        )


def test_keyword_contract_catches_ranking_without_idf() -> None:
    # Every Chunk scores 1 for "the zebra"; without IDF the rare word says no
    # more than the common one, and the first-written Chunk wins the tie.
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_a_rare_word_outweighs_a_common_one(WordCountSink(), 4)


def test_keyword_contract_catches_ranking_without_length_normalisation() -> None:
    # Both Chunks hold "zebra" once; without length normalisation they tie,
    # and the long Chunk, written first, comes back first.
    with pytest.raises(AssertionError):
        KeywordSearchableContract().test_a_short_chunk_beats_a_long_one_holding_the_word_once(
            WordCountSink(), 4
        )


class SectionChunker:
    """One Chunk per section, cut to `size`, with switches that break one rule each."""

    def __init__(
        self,
        size: int = 10,
        *,
        wrong_key: bool = False,
        shift: int = 0,
        add_empty: bool = False,
    ) -> None:
        self.size, self.wrong_key, self.shift, self.add_empty = size, wrong_key, shift, add_empty

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        key = RecordKey(source="elsewhere", source_id="x") if self.wrong_key else record.key
        chunks: list[Chunk] = []
        for section in content.sections:
            if not section.text.strip():
                continue
            text = section.text[: self.size]
            start = (section.position.start or 0) + self.shift
            position = section.position.model_copy(
                update={"start": start, "end": start + len(text)}
            )
            chunks.append(Chunk(key=key, ordinal=len(chunks), text=text, position=position))
        if self.add_empty and chunks:
            last = chunks[-1].position
            chunks.append(Chunk(key=key, ordinal=len(chunks), text=" ", position=last))
        return chunks


def test_chunker_contract_accepts_the_well_behaved_fake() -> None:
    ChunkerContract().test_chunks_trace_to_their_record(
        SectionChunker(), ChunkerContract.sample_record(), ChunkerContract.sample_content()
    )


def test_chunker_contract_catches_chunks_of_another_record() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_chunks_trace_to_their_record(
            SectionChunker(wrong_key=True),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
        )


def test_chunker_contract_catches_positions_that_miss_the_text() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_chunk_positions_point_at_their_text(
            SectionChunker(shift=1),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
        )


def test_chunker_contract_catches_empty_chunks() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_no_chunk_is_empty(
            SectionChunker(add_empty=True),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
        )


def test_chunker_contract_catches_chunks_over_the_size_limit() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_no_chunk_exceeds_the_size_limit(
            SectionChunker(size=500),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
            10,
        )


class SpanningChunker:
    """One Chunk from the start of the first section to 20 characters into the last.

    Its text is each section's part, joined by "\\n". Switches break one rule each.
    """

    def __init__(self, *, forget_page_end: bool = False, joiner: str = "\n") -> None:
        self.forget_page_end, self.joiner = forget_page_end, joiner

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        *whole, last = content.sections
        text = self.joiner.join([*(s.text for s in whole), last.text[:20]])
        first = whole[0].position
        position = Position(
            start=first.start,
            end=(last.position.start or 0) + 20,
            page=first.page,
            page_end=None if self.forget_page_end else last.position.page,
        )
        return [Chunk(key=record.key, ordinal=0, text=text, position=position)]


def test_chunker_contract_accepts_a_chunk_spanning_pages_with_its_page_range() -> None:
    ChunkerContract().test_chunk_positions_point_at_their_text(
        SpanningChunker(), ChunkerContract.sample_record(), ChunkerContract.sample_content()
    )


def test_chunker_contract_catches_a_chunk_spanning_pages_without_its_page_range() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_chunk_positions_point_at_their_text(
            SpanningChunker(forget_page_end=True),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
        )


def test_chunker_contract_catches_a_spanning_chunk_whose_text_is_not_at_its_position() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_chunk_positions_point_at_their_text(
            SpanningChunker(joiner=" "),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
        )


class PlaceholderChunker:
    """Always returns one Chunk, even when there is nothing to cut."""

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        return [Chunk(key=record.key, ordinal=0, text="(nothing)", position=Position())]


def test_chunker_contract_catches_chunks_cut_from_blank_content() -> None:
    with pytest.raises(AssertionError):
        ChunkerContract().test_blank_content_gives_no_chunks(
            PlaceholderChunker(), ChunkerContract.sample_record()
        )


class LengthEmbedder:
    """Embeds a text as [length, 1, 1, ...]; switches break one rule each."""

    def __init__(
        self, *, claimed_dimensions: int = 3, reverse: bool = False, drop_last: bool = False
    ) -> None:
        self.claimed, self.reverse, self.drop_last = claimed_dimensions, reverse, drop_last

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(provider="test", model="length", dimensions=self.claimed)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = [self._embed(text) for text in texts]
        if self.reverse:
            vectors.reverse()
        return vectors[:-1] if self.drop_last else vectors

    async def embed_query(self, text: str) -> Sequence[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 1.0]


def test_embedder_contract_accepts_the_well_behaved_fake() -> None:
    EmbedderContract().test_documents_get_one_vector_each_in_order(LengthEmbedder())


def test_embedder_contract_catches_vectors_of_the_wrong_length() -> None:
    with pytest.raises(AssertionError):
        EmbedderContract().test_vectors_have_the_declared_dimensions(
            LengthEmbedder(claimed_dimensions=8)
        )


def test_embedder_contract_catches_a_reordered_batch() -> None:
    with pytest.raises(AssertionError):
        EmbedderContract().test_documents_get_one_vector_each_in_order(LengthEmbedder(reverse=True))


def test_embedder_contract_catches_a_missing_vector() -> None:
    with pytest.raises(AssertionError):
        EmbedderContract().test_documents_get_one_vector_each_in_order(
            LengthEmbedder(drop_last=True)
        )


class LineExtractor:
    """One section per line; switches break one rule each."""

    def __init__(
        self, *, unstable: bool = False, end_offset: int = 0, overlap: int = 0, blank: bool = False
    ) -> None:
        self.unstable, self.end_offset, self.overlap, self.blank = (
            unstable,
            end_offset,
            overlap,
            blank,
        )
        self.calls = 0

    async def extract(self, record: Record, payload: bytes) -> Content:
        self.calls += 1
        if self.blank:
            return Content(sections=())
        sections: list[Section] = []
        start = 0
        for line in payload.decode().splitlines(keepends=True):
            text = f"{line}{self.calls}" if self.unstable else line
            sections.append(
                Section(
                    text=text,
                    position=Position(start=start, end=start + len(text) + self.end_offset),
                )
            )
            start += len(text) - self.overlap
        return Content(sections=tuple(sections))


PAYLOAD = b"first line\nsecond line\nthird line\n"


def test_extractor_contract_accepts_the_well_behaved_fake() -> None:
    ExtractorContract().test_section_offsets_match_their_text(
        LineExtractor(), ExtractorContract.sample_record(), PAYLOAD
    )


def test_extractor_contract_catches_extraction_that_changes_between_calls() -> None:
    with pytest.raises(AssertionError):
        ExtractorContract().test_same_payload_gives_same_content(
            LineExtractor(unstable=True), ExtractorContract.sample_record(), PAYLOAD
        )


def test_extractor_contract_catches_offsets_that_do_not_span_the_text() -> None:
    with pytest.raises(AssertionError):
        ExtractorContract().test_section_offsets_match_their_text(
            LineExtractor(end_offset=1), ExtractorContract.sample_record(), PAYLOAD
        )


def test_extractor_contract_catches_overlapping_sections() -> None:
    with pytest.raises(AssertionError):
        ExtractorContract().test_sections_are_in_order_without_overlap(
            LineExtractor(overlap=2), ExtractorContract.sample_record(), PAYLOAD
        )


def test_extractor_contract_catches_extraction_that_finds_no_text() -> None:
    with pytest.raises(AssertionError):
        ExtractorContract().test_payload_gives_non_blank_content(
            LineExtractor(blank=True), ExtractorContract.sample_record(), PAYLOAD
        )


class ListConnector:
    """Serves three in-memory Records; switches break one rule each."""

    def __init__(
        self,
        *,
        blank_id: bool = False,
        duplicate: bool = False,
        unstable: bool = False,
        unloadable: bool = False,
        single_use: bool = False,
        foreign: bool = False,
    ) -> None:
        self.blank_id, self.duplicate, self.unstable = blank_id, duplicate, unstable
        self.foreign = foreign
        self.unloadable, self.single_use = unloadable, single_use
        self.fetches = self.opens = 0

    async def __aenter__(self) -> ListConnector:
        self.opens += 1
        if self.single_use and self.opens > 1:
            raise RuntimeError("cannot reopen")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        pass

    @property
    def source(self) -> str:
        return "list"

    async def fetch(self) -> AsyncIterator[Record]:
        self.fetches += 1
        for n in range(3):
            source_id = "" if self.blank_id else ("same" if self.duplicate else f"item-{n}")
            yield Record(
                key=RecordKey(source="other" if self.foreign else "list", source_id=source_id),
                content_ref=f"mem://{n}",
                mime_type="text/plain",
                fingerprint=f"fp-{self.fetches}" if self.unstable else f"fp-{n}",
                provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="list"),
            )

    async def load(self, record: Record) -> bytes:
        if self.unloadable:
            raise FileNotFoundError(record.content_ref)
        return record.content_ref.encode()


def test_connector_contract_accepts_the_well_behaved_fake() -> None:
    contract = ConnectorContract()
    contract.test_records_have_unique_non_empty_keys(ListConnector())
    contract.test_records_carry_the_connectors_source(ListConnector())
    contract.test_fingerprints_are_stable_across_fetches(ListConnector())
    contract.test_every_record_loads(ListConnector())
    contract.test_reopens_cleanly_after_a_partial_fetch(ListConnector())


def test_connector_contract_catches_records_of_another_source() -> None:
    with pytest.raises(AssertionError):
        ConnectorContract().test_records_carry_the_connectors_source(ListConnector(foreign=True))


def test_connector_contract_catches_a_blank_source_id() -> None:
    with pytest.raises(AssertionError):
        ConnectorContract().test_records_have_unique_non_empty_keys(ListConnector(blank_id=True))


def test_connector_contract_catches_duplicate_keys() -> None:
    with pytest.raises(AssertionError):
        ConnectorContract().test_records_have_unique_non_empty_keys(ListConnector(duplicate=True))


def test_connector_contract_catches_fingerprints_that_change_on_every_fetch() -> None:
    with pytest.raises(AssertionError):
        ConnectorContract().test_fingerprints_are_stable_across_fetches(
            ListConnector(unstable=True)
        )


def test_connector_contract_catches_records_whose_payload_will_not_load() -> None:
    with pytest.raises(FileNotFoundError):
        ConnectorContract().test_every_record_loads(ListConnector(unloadable=True))


def test_connector_contract_catches_a_connector_that_cannot_reopen() -> None:
    with pytest.raises(RuntimeError, match="cannot reopen"):
        ConnectorContract().test_reopens_cleanly_after_a_partial_fetch(
            ListConnector(single_use=True)
        )


class WordLimitContract(ChunkerContract):
    """Measures Chunks in words, as a token chunker's contract test would."""

    size_unit = "words"

    def chunk_size(self, text: str) -> int:
        return len(text.split())


def test_chunker_contract_measures_size_with_the_chunk_size_hook() -> None:
    # Ten characters fit a limit of 10, but hold several words, over a limit of 1.
    with pytest.raises(AssertionError, match=r"has \d+ words"):
        WordLimitContract().test_no_chunk_exceeds_the_size_limit(
            SectionChunker(size=10),
            ChunkerContract.sample_record(),
            ChunkerContract.sample_content(),
            1,
        )


class OverlapReranker:
    """Scores a hit by the query words its Chunk holds; switches break one rule each."""

    def __init__(
        self,
        *,
        rewrite: bool = False,
        duplicate: bool = False,
        ignore_k: bool = False,
        drop_last: bool = False,
        keep_order: bool = False,
        worst_first: bool = False,
        invent: bool = False,
    ) -> None:
        self.rewrite, self.duplicate, self.ignore_k = rewrite, duplicate, ignore_k
        self.drop_last, self.keep_order, self.worst_first = drop_last, keep_order, worst_first
        self.invent = invent

    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        if self.invent and not hits:
            text = "An invented answer."
            chunk = Chunk(
                key=RecordKey(source="x", source_id="x"),
                ordinal=0,
                text=text,
                position=Position(start=0, end=len(text)),
            )
            return [SearchHit(chunk=chunk, score=1.0)]
        asked = set(query.lower().split())
        scored = [
            SearchHit(
                chunk=hit.chunk, score=float(len(asked & set(hit.chunk.text.lower().split())))
            )
            for hit in hits
        ]
        if not self.keep_order:
            scored.sort(key=lambda hit: hit.score, reverse=True)
        if self.worst_first:  # the best Chunk first, but its score the lowest
            scored = [
                SearchHit(chunk=hit.chunk, score=float(rank)) for rank, hit in enumerate(scored)
            ]
        if self.rewrite:
            scored = [
                SearchHit(chunk=hit.chunk.model_copy(update={"text": "changed"}), score=hit.score)
                for hit in scored
            ]
        if self.duplicate and scored:
            scored = [scored[0], *scored[:-1]]
        if self.drop_last:
            scored = scored[:-1]
        return scored if self.ignore_k else scored[:k]


def test_reranker_contract_accepts_the_well_behaved_fake() -> None:
    contract = RerankerContract()
    contract.test_returns_only_the_hits_it_was_given(OverlapReranker())
    contract.test_returns_at_most_k_hits(OverlapReranker())
    contract.test_ranks_the_chunk_that_answers_the_query_first(OverlapReranker())
    contract.test_no_hits_gives_no_hits(OverlapReranker())


@pytest.mark.parametrize(
    "broken",
    [
        OverlapReranker(rewrite=True),
        OverlapReranker(duplicate=True),
        OverlapReranker(drop_last=True),
    ],
    ids=["changes a chunk", "returns one twice", "drops one"],
)
def test_reranker_contract_catches_hits_it_was_not_given(broken: OverlapReranker) -> None:
    with pytest.raises(AssertionError):
        RerankerContract().test_returns_only_the_hits_it_was_given(broken)


def test_reranker_contract_catches_more_than_k_hits() -> None:
    with pytest.raises(AssertionError):
        RerankerContract().test_returns_at_most_k_hits(OverlapReranker(ignore_k=True))


def test_reranker_contract_catches_a_reranker_that_keeps_retrieval_order() -> None:
    with pytest.raises(AssertionError):
        RerankerContract().test_ranks_the_chunk_that_answers_the_query_first(
            OverlapReranker(keep_order=True)
        )


def test_reranker_contract_catches_scores_that_are_not_best_first() -> None:
    with pytest.raises(AssertionError, match="best first"):
        RerankerContract().test_ranks_the_chunk_that_answers_the_query_first(
            OverlapReranker(worst_first=True)
        )


def test_reranker_contract_catches_hits_invented_from_none() -> None:
    with pytest.raises(AssertionError):
        RerankerContract().test_no_hits_gives_no_hits(OverlapReranker(invent=True))
