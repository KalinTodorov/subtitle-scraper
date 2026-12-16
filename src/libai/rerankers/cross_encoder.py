"""Reranking with a sentence-transformers cross-encoder.

Optional: `pip install libai[sentence-transformers]`.

A bi-encoder (the Embedder) turns the query and each Chunk into vectors apart,
so every Chunk is embedded once at ingestion and search only compares vectors.
A cross-encoder reads the query and one Chunk together, as one input, and
outputs how well that Chunk answers the query. It sees how the words of the two
relate, so it ranks better; but it must run once per (query, Chunk) pair at
search time, so it only re-scores the few candidates retrieval already found.

The default, mmarco-mMiniLMv2-L12-H384-v1, is a small MiniLM trained on MS MARCO
translated into many languages: a French query can rerank English Chunks. Its
score is a relevance from 0 to 1 (sentence-transformers applies a sigmoid).

The model loads on the first rerank, not when the Reranker is opened: the
Pipeline opens it with its other components for ingestion too, which never
reranks, and loading reads hundreds of megabytes. Closing releases it, so keep
the Pipeline open across searches: each `search_sync()` call loads it again.
"""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Sequence
from typing import Any

from pydantic import PositiveInt

from libai.core import BaseComponent, ComponentConfig, SearchHit


class CrossEncoderRerankerConfig(ComponentConfig):
    #: A sentence-transformers cross-encoder on the Hugging Face Hub, or a local path.
    model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    #: (query, Chunk) pairs given to the model at once.
    batch_size: PositiveInt = 32


class CrossEncoderReranker(BaseComponent[CrossEncoderRerankerConfig]):
    """Re-scores candidates with a cross-encoder, loaded on the first rerank.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than at the first search.
    """

    def __init__(self, config: CrossEncoderRerankerConfig) -> None:
        super().__init__(config)
        try:
            self._library: Any = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise ImportError(
                "the 'cross_encoder' reranker needs sentence-transformers:"
                " pip install libai[sentence-transformers]"
            ) from exc
        self._model: Any = None
        # Concurrent first searches (the server's) load the model once, not once each.
        self._loading = asyncio.Lock()

    async def close(self) -> None:
        self._model = None
        # A fresh lock: the next use may be on another event loop (search_sync runs each
        # call on its own), and a lock that has waited is bound to the loop it waited on.
        self._loading = asyncio.Lock()

    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        if not hits:
            return []
        model = await self._load_model()
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = await asyncio.to_thread(self._predict, model, pairs)
        rescored = [
            SearchHit(chunk=hit.chunk, score=score) for hit, score in zip(hits, scores, strict=True)
        ]
        # sorted() is stable: equal scores keep the order retrieval gave them.
        return sorted(rescored, key=lambda hit: hit.score, reverse=True)[:k]

    async def _load_model(self) -> Any:
        """The model, loaded the first time it is asked for."""
        async with self._loading:
            if self._model is None:
                self._model = await asyncio.to_thread(self._library.CrossEncoder, self.config.model)
            return self._model

    def _predict(self, model: Any, pairs: list[tuple[str, str]]) -> list[float]:
        scores = model.predict(pairs, batch_size=self.config.batch_size, show_progress_bar=False)
        return [float(score) for score in scores]
