"""An in-memory Sink: vector search (cosine) and keyword search (BM25),
optionally snapshotted to a JSON file.

The snapshot lets one CLI process ingest and a later one search. It is loaded
when the Sink opens and written when it closes, which is why this Sink is an
async context manager.

The vector index is bound to the first embedder that writes to it, and the
snapshot keeps that binding, so a later process cannot mix in another model's
vectors or query with one (ADR 0003). Keyword search reads only the Chunks'
text, so it is bound to no embedder.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from libai.core import (
    BaseComponent,
    Chunk,
    ComponentConfig,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    RecordKey,
    SearchFilters,
    SearchHit,
)

#: Words are what `\w+` finds, lowercased: the same tokenizer the fake embedder
#: counts with. No stemming: a project code or a rare name must match as written.
_WORD = re.compile(r"\w+")

#: Okapi BM25's usual defaults: k1 saturates term frequency, b normalises length.
_BM25_K1 = 1.2
_BM25_B = 0.75


class _Snapshot(BaseModel):
    embedder: EmbedderIdentity | None = None  # None until the first vector is written
    records: dict[str, list[EmbeddedChunk]] = {}


class MemorySinkConfig(ComponentConfig):
    path: Path | None = None  # where to keep the snapshot; None means memory only


class MemorySink(BaseComponent[MemorySinkConfig]):
    def __init__(self, config: MemorySinkConfig) -> None:
        super().__init__(config)
        self._snapshot = _Snapshot()
        self._dirty = False

    async def open(self) -> None:
        path = self.config.path
        if path is not None and path.exists():
            data = await asyncio.to_thread(path.read_bytes)
            self._snapshot = _Snapshot.model_validate_json(data)
        self._dirty = False

    async def close(self) -> None:
        path = self.config.path
        if path is not None and self._dirty:
            path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(path.write_text, self._snapshot.model_dump_json(), "utf-8")
            self._dirty = False

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if chunks:
            self._snapshot.embedder = EmbedderMismatchError.check_write(
                self._snapshot.embedder, chunks
            )
            self._snapshot.records[str(key)] = list(chunks)
        else:
            self._snapshot.records.pop(str(key), None)  # a removed Record leaves nothing behind
        self._dirty = True

    async def chunks(self, key: RecordKey) -> Sequence[Chunk]:
        """The Chunks held for `key`, in the order written (ordinal order)."""
        return [item.chunk for item in self._snapshot.records.get(str(key), [])]

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        if self._snapshot.embedder is None:
            return []  # nothing written yet, so nothing to compare with
        EmbedderMismatchError.check(self._snapshot.embedder, embedder, "search")
        filters = filters or SearchFilters()
        hits = [
            SearchHit(chunk=item.chunk, score=_cosine(vector, item.vector))
            for items in self._snapshot.records.values()
            for item in items
            if filters.matches(item.chunk)
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best match `query`'s words by BM25, best first.

        The statistics (Chunk count, document frequencies, average length) are
        worked out over the Chunks `filters` keeps, so they describe the corpus
        being ranked. A Chunk holding none of the query's words is not a hit.
        """
        terms = list(dict.fromkeys(_WORD.findall(query.lower())))
        if not terms:
            return []
        filters = filters or SearchFilters()
        corpus = [
            (item.chunk, Counter(_WORD.findall(item.chunk.text.lower())))
            for items in self._snapshot.records.values()
            for item in items
            if filters.matches(item.chunk)
        ]
        if not corpus:
            return []
        count = len(corpus)
        average_length = sum(sum(counts.values()) for _, counts in corpus) / count
        document_frequency = {
            term: sum(1 for _, counts in corpus if term in counts) for term in terms
        }
        hits: list[SearchHit] = []
        for chunk, counts in corpus:
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency[term]
                idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                score += (
                    idf
                    * frequency
                    * (_BM25_K1 + 1)
                    / (frequency + _BM25_K1 * (1 - _BM25_B + _BM25_B * length / average_length))
                )
            if score > 0:
                hits.append(SearchHit(chunk=chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length {len(a)} does not match index length {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0
