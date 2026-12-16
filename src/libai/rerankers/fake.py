"""A deterministic, dependency-free Reranker for tests and local development.

It scores each candidate by the share of the query's distinct words its Chunk
holds (case ignored), so a Chunk with more of the query's words moves up. Like
the FakeEmbedder, it knows nothing about meaning: it is a stand-in that keeps
reranking testable without downloading a model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from libai.core import BaseComponent, ComponentConfig, SearchHit

_WORD = re.compile(r"\w+")


class FakeRerankerConfig(ComponentConfig):
    pass


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class FakeReranker(BaseComponent[FakeRerankerConfig]):
    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        asked = _words(query)
        scored = [
            SearchHit(
                chunk=hit.chunk,
                score=len(asked & _words(hit.chunk.text)) / len(asked) if asked else 0.0,
            )
            for hit in hits
        ]
        # sorted() is stable: equal scores keep the order retrieval gave them.
        return sorted(scored, key=lambda hit: hit.score, reverse=True)[:k]
