"""The Pipeline: Source → Record → Content → Chunk → vector → Sinks → StateStore.

The Pipeline knows only the Protocols in `libai.core`. It never names a
concrete component; the factory in `libai.config` decides which ones it gets.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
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
    RecordState,
    RecordStatus,
    Searchable,
    SearchHit,
    Sink,
    StateStore,
)


class RunSummary(BaseModel):
    """What one Ingestion Run did."""

    model_config = ConfigDict(frozen=True)

    records: int  # every Record the Sources yielded, skipped ones included
    skipped: int  # Records left alone because their Fingerprint had not changed
    chunks: int  # Chunks written to the Sinks

    @property
    def ingested(self) -> int:
        """Records taken through every stage this run."""
        return self.records - self.skipped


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
        """Run every Record of every Source through every stage."""
        records = skipped = chunks = 0
        async with self._opened():
            for connector in self.connectors:
                async for record in connector.fetch():
                    records += 1
                    if await self._unchanged(record):
                        skipped += 1
                    else:
                        chunks += await self._ingest(connector, record)
        return RunSummary(records=records, skipped=skipped, chunks=chunks)

    async def _unchanged(self, record: Record) -> bool:
        """True if the StateStore holds this Record, done, with the same Fingerprint.

        Checked before the payload is loaded, so skipping costs no download.
        A Record without a Fingerprint is never skipped.
        """
        if record.fingerprint is None:
            return False
        state = await self.state.get(record.key)
        return (
            state is not None
            and state.status is RecordStatus.DONE
            and state.fingerprint == record.fingerprint
        )

    async def _ingest(self, connector: Connector, record: Record) -> int:
        payload = await connector.load(record)
        content = await self.extractor.extract(record, payload)
        chunks = await self.chunker.chunk(record, content)
        vectors = await self.embedder.embed_documents([chunk.text for chunk in chunks])
        embedded = [
            EmbeddedChunk(chunk=chunk, vector=tuple(vector))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for sink in self.sinks:
            await sink.replace(record.key, embedded)
        # Only after every Sink accepted the Record is it done (ADR 0004).
        await self.state.put(
            RecordState(
                key=record.key,
                fingerprint=record.fingerprint,
                content_hash=content.content_hash(),
                status=RecordStatus.DONE,
            )
        )
        return len(embedded)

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
