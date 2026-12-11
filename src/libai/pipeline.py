"""The Pipeline: Source → Record → Content → Chunk → vector → Sinks → StateStore.

The Pipeline knows only the Protocols in `libai.core`. It never names a
concrete component; the factory in `libai.config` decides which ones it gets.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from enum import Enum, auto
from types import TracebackType
from typing import Self

from pydantic import BaseModel, ConfigDict

from libai.core import (
    Chunker,
    Connector,
    EmbeddedChunk,
    Embedder,
    Extractor,
    Record,
    RecordKey,
    RecordState,
    RecordStatus,
    Searchable,
    SearchHit,
    Sink,
    StateStore,
)


class _Outcome(Enum):
    """What an Ingestion Run did with one Record."""

    SKIPPED = auto()  # same Fingerprint: not even loaded
    SAME_CONTENT = auto()  # loaded and extracted, but the Content Hash matched
    INGESTED = auto()  # chunked, embedded and replaced in every Sink


class RunSummary(BaseModel):
    """What one Ingestion Run did."""

    model_config = ConfigDict(frozen=True)

    records: int  # every Record the Sources yielded, skipped ones included
    skipped: int  # Records left alone because their Fingerprint had not changed
    same_content: int  # Fingerprint changed but Content Hash did not: not re-chunked or embedded
    removed: int  # Records gone from their Source, so taken out of every Sink
    chunks: int  # Chunks written to the Sinks

    @property
    def ingested(self) -> int:
        """Records taken through every stage this run."""
        return self.records - self.skipped - self.same_content


class Pipeline:
    """Wires one component per stage and runs Records through them.

    Use it as `async with pipeline:` to keep components open across several
    calls. `run()` and `search()` also work on their own: they open the
    components for the duration of the call and close them afterwards.
    """

    def __init__(
        self,
        *,
        connectors: Sequence[Connector],
        extractor: Extractor,
        chunker: Chunker,
        embedder: Embedder,
        sinks: Sequence[Sink],
        state: StateStore,
    ) -> None:
        if not connectors:
            raise ValueError("A Pipeline needs at least one Connector")
        if not sinks:
            raise ValueError("A Pipeline needs at least one Sink")
        names = [connector.source for connector in connectors]
        if len(set(names)) != len(names):
            # Each Connector's removal pass would delete the other's Records.
            raise ValueError(f"Two Connectors share a Source name: {names}")
        self.connectors = tuple(connectors)
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.sinks = tuple(sinks)
        self.state = state
        self._stack: AsyncExitStack | None = None

    # -- lifecycle ---------------------------------------------------------

    def _components(self) -> list[object]:
        return [
            *self.connectors,
            self.extractor,
            self.chunker,
            self.embedder,
            *self.sinks,
            self.state,
        ]

    async def __aenter__(self) -> Self:
        if self._stack is not None:
            raise RuntimeError("Pipeline is already open")
        stack = AsyncExitStack()
        try:
            for component in self._components():
                # Only resource-holding components are context managers.
                if isinstance(component, AbstractAsyncContextManager):
                    await stack.enter_async_context(component)
        except BaseException:
            await stack.aclose()  # close whatever did open, in reverse order
            raise
        self._stack = stack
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

    @asynccontextmanager
    async def _opened(self) -> AsyncIterator[None]:
        """Open the components unless the caller already has."""
        if self._stack is not None:
            yield
            return
        async with self:
            yield

    # -- ingestion ---------------------------------------------------------

    async def run(self) -> RunSummary:
        """Bring every Sink in line with every Source.

        Each Record goes through every stage it needs (see `_process`). Once a
        Source's fetch has finished, its Records that the StateStore knows but
        the fetch no longer yielded are removed (see `_remove_vanished`).
        """
        outcomes: Counter[_Outcome] = Counter()
        chunks = removed = 0
        async with self._opened():
            for connector in self.connectors:
                seen: set[RecordKey] = set()
                async for record in connector.fetch():
                    if record.key.source != connector.source:
                        raise ValueError(
                            f"{record.key} does not belong to Source {connector.source!r}"
                        )
                    seen.add(record.key)
                    outcome, written = await self._process(connector, record)
                    outcomes[outcome] += 1
                    chunks += written
                removed += await self._remove_vanished(connector.source, seen)
        return RunSummary(
            records=outcomes.total(),
            skipped=outcomes[_Outcome.SKIPPED],
            same_content=outcomes[_Outcome.SAME_CONTENT],
            removed=removed,
            chunks=chunks,
        )

    async def _process(self, connector: Connector, record: Record) -> tuple[_Outcome, int]:
        """Take one Record as far as it needs to go; return what happened and Chunks written.

        A Record that is done with the same Fingerprint is skipped before its
        payload is loaded, so skipping costs no download. A Record without a
        Fingerprint is never skipped that way. A Record whose Content Hash
        matches is not chunked or embedded again; only its new Fingerprint is
        stored. Anything else replaces all of the Record's Chunks in every Sink.

        Only a done Record is trusted: a pending one may sit in some Sinks and
        not others, so it is written again whatever its hashes say.
        """
        known = await self.state.get(record.key)
        if known is not None and known.status is not RecordStatus.DONE:
            known = None
        fingerprint_unchanged = (
            known is not None
            and record.fingerprint is not None
            and known.fingerprint == record.fingerprint
        )
        if fingerprint_unchanged:
            return _Outcome.SKIPPED, 0

        payload = await connector.load(record)
        content = await self.extractor.extract(record, payload)
        content_hash = content.content_hash()
        if known is not None and known.content_hash == content_hash:
            await self.state.put(known.model_copy(update={"fingerprint": record.fingerprint}))
            return _Outcome.SAME_CONTENT, 0

        chunks = await self.chunker.chunk(record, content)
        vectors = await self.embedder.embed_documents([chunk.text for chunk in chunks])
        embedded = [
            EmbeddedChunk(chunk=chunk, vector=tuple(vector))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        state = RecordState(
            key=record.key,
            fingerprint=record.fingerprint,
            content_hash=content_hash,
            status=RecordStatus.PENDING,
        )
        # Pending before any Sink is written: if one fails, the next run neither
        # trusts the old Content Hash nor loses track of a Record to remove.
        await self.state.put(state)
        for sink in self.sinks:
            await sink.replace(record.key, embedded)
        # Only after every Sink accepted the Record is it done (ADR 0004).
        await self.state.put(state.model_copy(update={"status": RecordStatus.DONE}))
        return _Outcome.INGESTED, len(embedded)

    async def _remove_vanished(self, source: str, seen: set[RecordKey]) -> int:
        """Remove the Records of `source` that its completed fetch did not yield.

        Called only after a fetch ran to the end: a fetch that fails raises
        before this, so a Source that is unreachable never empties the Sinks.
        Each Record leaves every Sink first and the StateStore last, so if a
        Sink fails, the StateStore still knows it and the next run retries.
        """
        removed = 0
        for key in await self.state.keys(source):
            if key in seen:
                continue
            for sink in self.sinks:
                await sink.replace(key, [])
            await self.state.delete(key)
            removed += 1
        return removed

    # -- retrieval ---------------------------------------------------------

    async def search(self, query: str, k: int = 5) -> Sequence[SearchHit]:
        """Return the `k` Chunks closest to `query`, best first."""
        index = self._search_index()
        async with self._opened():
            vector = await self.embedder.embed_query(query)
            return await index.search(vector, k)

    def _search_index(self) -> Searchable:
        for sink in self.sinks:
            if isinstance(sink, Searchable):
                return sink
        raise TypeError("None of the configured Sinks supports search")

    # -- sync entry points (ADR 0001) ------------------------------------------

    def run_sync(self) -> RunSummary:
        """`run()` for callers without an event loop."""
        return asyncio.run(self.run())

    def search_sync(self, query: str, k: int = 5) -> Sequence[SearchHit]:
        """`search()` for callers without an event loop."""
        return asyncio.run(self.search(query, k))
