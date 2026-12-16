"""Retrieval: a query becomes ranked SearchHits, apart from ingestion.

The Retriever owns the search path the Pipeline used to. In semantic mode it
embeds the query with the configured Embedder, then asks the first Searchable
Sink for the nearest Chunks; in keyword mode it asks the first KeywordSearchable
Sink for the Chunks whose words match, with no embedder involved. The Pipeline
delegates its search helpers here, so later retrieval features (fusion,
reranking) plug into the Retriever instead of growing the Pipeline.

Like the components it uses, the Retriever is an async context manager that
opens its Embedder and Sinks. `search()` assumes they are already open (the
Pipeline opens its own components before delegating); `search_sync()` opens
them for the duration of one call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Self

from libai.core import (
    ComponentConfig,
    Embedder,
    KeywordSearchable,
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
    """The `retrieval:` section of the YAML.

    Empty today: semantic search needs no settings. It is the seam the later
    retrieval tickets join (candidate counts and the fusion constant, a
    reranker), so an unknown key is an error rather than a silent typo.
    """


class Retriever:
    """Turns a query into ranked SearchHits: by meaning with an Embedder and a
    Searchable Sink, or by exact words with a KeywordSearchable Sink.

    Use it as `async with retriever:` to keep its components open across several
    searches. `search()` also works on components the caller has already opened;
    `search_sync()` opens them for one call, for callers without an event loop.

    Mind who owns the components. The factory builds a Retriever over the
    Pipeline's own Embedder and Sinks, which the Pipeline opens before delegating
    here, so enter such a Retriever yourself only when the Pipeline is not open
    (entering it twice would open the same components twice). A Retriever you
    build over other components owns them: open it, or open them, before search.
    """

    def __init__(self, *, embedder: Embedder, sinks: Sequence[Sink]) -> None:
        self.embedder = embedder
        self.sinks = tuple(sinks)
        self._stack: AsyncExitStack | None = None

    # -- lifecycle ---------------------------------------------------------

    async def __aenter__(self) -> Self:
        if self._stack is not None:
            raise RuntimeError("Retriever is already open")
        self._stack = await open_components([self.embedder, *self.sinks])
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

    # -- retrieval ---------------------------------------------------------

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | None = None,
        mode: SearchMode = SearchMode.SEMANTIC,
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best answer `query`, best first, among those `filters` keeps.

        Semantic mode (the default) ranks by closeness to the query's embedding;
        keyword mode ranks by the query's exact words (BM25), needing no Embedder.
        The Embedder and Sinks must be open: enter the Retriever, or open them
        yourself, as the Pipeline does before it delegates here.
        """
        mode = SearchMode(mode)
        if mode is SearchMode.KEYWORD:
            return await self._keyword_index().search_text(query, k, filters)
        index = self._index()
        vector = await self.embedder.embed_query(query)
        return await index.search(vector, k, filters, embedder=self.embedder.identity)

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
        mode: SearchMode = SearchMode.SEMANTIC,
    ) -> Sequence[SearchHit]:
        """`search()` for callers without an event loop, opening the components for the call."""
        return asyncio.run(self._search_opened(query, k, filters, mode))

    async def _search_opened(
        self, query: str, k: int, filters: SearchFilters | None, mode: SearchMode
    ) -> Sequence[SearchHit]:
        async with self:
            return await self.search(query, k, filters, mode)
