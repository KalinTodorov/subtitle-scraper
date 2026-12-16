"""Retrieval: a query becomes ranked SearchHits, apart from ingestion.

The Retriever owns the search path the Pipeline used to. In semantic mode it
embeds the query with the configured Embedder, then asks the first Searchable
Sink for the nearest Chunks; in keyword mode it asks the first KeywordSearchable
Sink for the Chunks whose words match, with no embedder involved; in hybrid mode
it does both and fuses the two candidate lists by rank (Reciprocal Rank Fusion).
Given a Reranker, it then re-scores the top candidates of whichever mode ran and
returns the Reranker's best. The Pipeline delegates its search helpers here, so
retrieval features plug into the Retriever instead of growing the Pipeline.

Like the components it uses, the Retriever is an async context manager that
opens its Embedder, Sinks and Reranker. `search()` assumes they are already open (the
Pipeline opens its own components before delegating); `search_sync()` opens
them for the duration of one call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Self

from pydantic import NonNegativeInt, PositiveInt

from libai.core import (
    Chunk,
    ComponentConfig,
    Embedder,
    KeywordSearchable,
    RecordKey,
    Reranker,
    Searchable,
    SearchFilters,
    SearchHit,
    SearchMode,
    Sink,
    open_components,
)


class SearchUnavailableError(RuntimeError):
    """This Retriever cannot search in the requested mode: no configured Sink supports it."""


class RetrievalConfig(ComponentConfig):
    """The `retrieval:` section of the YAML: how hybrid search gathers and fuses, and
    how many candidates a Reranker re-scores.

    Hybrid search asks semantic search for `semantic_candidates` Chunks and
    keyword search for `keyword_candidates` (each at least the `k` asked for),
    then fuses the two lists by rank with the constant `rrf_k`. 60 is the value
    the RRF paper (Cormack et al., 2009) found robust. With a Reranker, the
    search gathers `rerank_candidates` Chunks (at least `k`) for it to re-score;
    without one, `rerank_candidates` is unused. An unknown key is an error
    rather than a silent typo.
    """

    semantic_candidates: PositiveInt = 20
    keyword_candidates: PositiveInt = 20
    rrf_k: NonNegativeInt = 60
    rerank_candidates: PositiveInt = 20


def reciprocal_rank_fusion(rankings: Sequence[Sequence[SearchHit]], rrf_k: int) -> list[SearchHit]:
    """Merge ranked candidate lists into one, by rank alone (Reciprocal Rank Fusion).

    A Chunk at 1-based rank `r` in a list earns `1 / (rrf_k + r)` from it; its
    fused score is the sum over the lists that hold it. Raw scores are ignored,
    so a cosine similarity and a BM25 score need no normalising to be combined.
    A Chunk found by several lists appears once (the same Record and ordinal is
    the same Chunk). A larger `rrf_k` flattens the curve, so agreement between
    lists counts for more than one list's top rank. Ties keep first-seen order.
    A fused hit was found by every search that found it in any list.
    """
    scores: dict[tuple[RecordKey, int], float] = {}
    chunks: dict[tuple[RecordKey, int], Chunk] = {}
    found_by: dict[tuple[RecordKey, int], frozenset[SearchMode]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            identity = _identity(hit)
            chunks.setdefault(identity, hit.chunk)
            scores[identity] = scores.get(identity, 0.0) + 1.0 / (rrf_k + rank)
            found_by[identity] = found_by.get(identity, frozenset()) | hit.found_by
    ordered = sorted(scores, key=lambda identity: scores[identity], reverse=True)
    return [
        SearchHit(chunk=chunks[identity], score=scores[identity], found_by=found_by[identity])
        for identity in ordered
    ]


def _identity(hit: SearchHit) -> tuple[RecordKey, int]:
    """What makes two hits the same Chunk: its Record and its ordinal."""
    return (hit.chunk.key, hit.chunk.ordinal)


def _found_by(hits: Sequence[SearchHit], mode: SearchMode) -> list[SearchHit]:
    """`hits`, each marked as found by `mode`."""
    return [hit.model_copy(update={"found_by": frozenset({mode})}) for hit in hits]


class Retriever:
    """Turns a query into ranked SearchHits: by meaning with an Embedder and a
    Searchable Sink, or by exact words with a KeywordSearchable Sink, then
    optionally re-scored by a Reranker.

    Use it as `async with retriever:` to keep its components open across several
    searches. `search()` also works on components the caller has already opened;
    `search_sync()` opens them for one call, for callers without an event loop.

    Mind who owns the components. The factory builds a Retriever over the
    Pipeline's own Embedder and Sinks, which the Pipeline opens before delegating
    here, so enter such a Retriever yourself only when the Pipeline is not open
    (entering it twice would open the same components twice). A Retriever you
    build over other components owns them: open it, or open them, before search.
    The Reranker is the Retriever's alone (`owned_components()`); a Pipeline opens
    it with its own components, so do not also enter a Retriever you hand to one.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        sinks: Sequence[Sink],
        config: RetrievalConfig | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.embedder = embedder
        self.sinks = tuple(sinks)
        self.config = config if config is not None else RetrievalConfig()
        #: Re-scores the candidates each search finds; None returns them as found.
        self.reranker = reranker
        self._stack: AsyncExitStack | None = None

    # -- lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> Self:
        if self._stack is not None:
            raise RuntimeError("Retriever is already open")
        self._stack = await open_components(self.components())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

    def components(self) -> list[object]:
        """What this Retriever opens: its Embedder, its Sinks and what it owns."""
        return [self.embedder, *self.sinks, *self.owned_components()]

    def owned_components(self) -> list[object]:
        """What this Retriever has that a Pipeline it serves does not: its Reranker, if any."""
        return [] if self.reranker is None else [self.reranker]

    # -- retrieval ---------------------------------------------------------

    @property
    def default_mode(self) -> SearchMode:
        """Hybrid when a Sink can search by keyword, semantic otherwise."""
        if any(isinstance(sink, KeywordSearchable) for sink in self.sinks):
            return SearchMode.HYBRID
        return SearchMode.SEMANTIC

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | None = None,
        mode: SearchMode | None = None,
        *,
        rerank: bool | None = None,
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best answer `query`, best first, among those `filters` keeps.

        Semantic mode ranks by closeness to the query's embedding; keyword mode
        ranks by the query's exact words (BM25), needing no Embedder; hybrid mode
        runs both and fuses their candidates by rank, so a hit's score is its
        fused RRF score. Without a mode, the Retriever's `default_mode` answers.

        With a Reranker, the mode gathers `rerank_candidates` Chunks (at least
        `k`) and the Reranker returns its best `k` of them, scored by it.
        `rerank` chooses per search: False returns the mode's hits as found,
        True insists on reranking (SearchUnavailableError without a Reranker),
        None reranks when there is a Reranker. Each hit says which searches found
        it (`found_by`), reranked or not.
        The components must be open: enter the Retriever, or open them
        yourself, as the Pipeline does before it delegates here.
        """
        mode = self.default_mode if mode is None else SearchMode(mode)
        if rerank and self.reranker is None:
            raise SearchUnavailableError(
                "This Retriever cannot rerank: no Reranker is configured under retrieval"
            )
        if self.reranker is None or rerank is False:
            return await self._candidates(query, k, filters, mode)
        candidates = await self._candidates(
            query, max(k, self.config.rerank_candidates), filters, mode
        )
        found_by = {_identity(hit): hit.found_by for hit in candidates}
        reranked = await self.reranker.rerank(query, candidates, k)
        # A Reranker keeps each Chunk but need not keep what found it.
        return [hit.model_copy(update={"found_by": found_by[_identity(hit)]}) for hit in reranked]

    async def _candidates(
        self, query: str, k: int, filters: SearchFilters | None, mode: SearchMode
    ) -> Sequence[SearchHit]:
        """The `k` best Chunks by `mode` alone, before any reranking."""
        if mode is SearchMode.KEYWORD:
            return await self._keyword(self._keyword_index(), query, k, filters)
        if mode is SearchMode.HYBRID:
            return await self._hybrid(query, k, filters)
        return await self._semantic(query, k, filters)

    async def _semantic(
        self, query: str, k: int, filters: SearchFilters | None
    ) -> Sequence[SearchHit]:
        index = self._index()
        vector = await self.embedder.embed_query(query)
        hits = await index.search(vector, k, filters, embedder=self.embedder.identity)
        return _found_by(hits, SearchMode.SEMANTIC)

    @staticmethod
    async def _keyword(
        index: KeywordSearchable, query: str, k: int, filters: SearchFilters | None
    ) -> Sequence[SearchHit]:
        return _found_by(await index.search_text(query, k, filters), SearchMode.KEYWORD)

    async def _hybrid(
        self, query: str, k: int, filters: SearchFilters | None
    ) -> Sequence[SearchHit]:
        keyword_index = self._keyword_index()  # fail before embedding if there is none
        semantic, keyword = await asyncio.gather(
            self._semantic(query, max(k, self.config.semantic_candidates), filters),
            self._keyword(keyword_index, query, max(k, self.config.keyword_candidates), filters),
        )
        return reciprocal_rank_fusion([semantic, keyword], self.config.rrf_k)[:k]

    def _index(self) -> Searchable:
        for sink in self.sinks:
            if isinstance(sink, Searchable):
                return sink
        raise SearchUnavailableError(
            "This Retriever cannot search: none of the configured Sinks supports search"
        )

    def _keyword_index(self) -> KeywordSearchable:
        for sink in self.sinks:
            if isinstance(sink, KeywordSearchable):
                return sink
        raise SearchUnavailableError(
            "This Retriever cannot search by keyword: none of the configured Sinks"
            " supports keyword search"
        )

    # -- sync entry point (ADR 0001) ---------------------------------------

    def search_sync(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | None = None,
        mode: SearchMode | None = None,
        *,
        rerank: bool | None = None,
    ) -> Sequence[SearchHit]:
        """`search()` for callers without an event loop, opening the components for the call."""
        return asyncio.run(self._search_opened(query, k, filters, mode, rerank))

    async def _search_opened(
        self,
        query: str,
        k: int,
        filters: SearchFilters | None,
        mode: SearchMode | None,
        rerank: bool | None,
    ) -> Sequence[SearchHit]:
        async with self:
            return await self.search(query, k, filters, mode, rerank=rerank)
