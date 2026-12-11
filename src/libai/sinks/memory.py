"""An in-memory vector Sink, optionally snapshotted to a JSON file.

The snapshot lets one CLI process ingest and a later one search. It is loaded
when the Sink opens and written when it closes, which is why this Sink is an
async context manager.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter

from libai.core import BaseComponent, ComponentConfig, EmbeddedChunk, RecordKey, SearchHit

_Snapshot = TypeAdapter(dict[str, list[EmbeddedChunk]])


class MemorySinkConfig(ComponentConfig):
    path: Path | None = None  # where to keep the snapshot; None means memory only


class MemorySink(BaseComponent[MemorySinkConfig]):
    def __init__(self, config: MemorySinkConfig) -> None:
        super().__init__(config)
        self._chunks: dict[str, list[EmbeddedChunk]] = {}
        self._dirty = False

    async def open(self) -> None:
        path = self.config.path
        if path is not None and path.exists():
            data = await asyncio.to_thread(path.read_bytes)
            self._chunks = _Snapshot.validate_json(data)
        self._dirty = False

    async def close(self) -> None:
        path = self.config.path
        if path is not None and self._dirty:
            path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(path.write_bytes, _Snapshot.dump_json(self._chunks))
            self._dirty = False

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if chunks:
            self._chunks[str(key)] = list(chunks)
        else:
            self._chunks.pop(str(key), None)  # a removed Record leaves nothing behind
        self._dirty = True

    async def search(self, vector: Sequence[float], k: int) -> Sequence[SearchHit]:
        hits = [
            SearchHit(chunk=item.chunk, score=_cosine(vector, item.vector))
            for items in self._chunks.values()
            for item in items
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length {len(a)} does not match index length {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0
