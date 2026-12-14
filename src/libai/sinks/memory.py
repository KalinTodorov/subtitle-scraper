"""An in-memory vector Sink, optionally snapshotted to a JSON file.

The snapshot lets one CLI process ingest and a later one search. It is loaded
when the Sink opens and written when it closes, which is why this Sink is an
async context manager.

The Sink is bound to the first embedder that writes to it, and the snapshot
keeps that binding, so a later process cannot mix in another model's vectors
or query with one (ADR 0003).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from libai.core import (
    BaseComponent,
    ComponentConfig,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    RecordKey,
    SearchFilters,
    SearchHit,
)


class _Snapshot(BaseModel):
    embedder: EmbedderIdentity | None = None  # None until the first vector is written
    records: dict[str, list[EmbeddedChunk]] = {}


class MemorySinkConfig(ComponentConfig):
    path: Path | None = None  # where to keep the snapshot; None means memory only


class MemorySink(BaseComponent[MemorySinkConfig]):
    def __init__(self, config: MemorySinkConfig) -> None:
        super().__init__(config)
        self._index = _Snapshot()
        self._dirty = False

    async def open(self) -> None:
        path = self.config.path
        if path is not None and path.exists():
            data = await asyncio.to_thread(path.read_bytes)
            self._index = _Snapshot.model_validate_json(data)
        self._dirty = False

    async def close(self) -> None:
        path = self.config.path
        if path is not None and self._dirty:
            path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(path.write_text, self._index.model_dump_json(), "utf-8")
            self._dirty = False

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if chunks:
            bound = self._index.embedder or chunks[0].embedder
            for chunk in chunks:
                EmbedderMismatchError.check(bound, chunk.embedder, "write")
            self._index.embedder = bound
            self._index.records[str(key)] = list(chunks)
        else:
            self._index.records.pop(str(key), None)  # a removed Record leaves nothing behind
        self._dirty = True

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        if self._index.embedder is None:
            return []  # nothing written yet, so nothing to compare with
        EmbedderMismatchError.check(self._index.embedder, embedder, "search")
        filters = filters or SearchFilters()
        hits = [
            SearchHit(chunk=item.chunk, score=_cosine(vector, item.vector))
            for items in self._index.records.values()
            for item in items
            if filters.matches(item.chunk)
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length {len(a)} does not match index length {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0
