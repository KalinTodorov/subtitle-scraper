"""End-to-end: one hybrid query finds the exact-term Chunk and the paraphrase Chunk.

Keyword search alone misses the paraphrase (it shares no word with the query);
semantic search alone misses the exact term (a project code means nothing to an
embedder). The fast test uses ConceptEmbedder, a bag-of-concepts stand-in that
knows a few synonyms, so the paraphrase is close by meaning without a real model;
the `model` test runs the same query on the real sentence-transformers model.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from libai import build_pipeline
from libai.chunkers.whole import WholeRecordChunker, WholeRecordChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import EmbedderIdentity, SearchHit, SearchMode
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

QUERY = "rural electrification P166238"

TEXTS = {
    # The exact term, with no word about electricity or villages.
    "code.txt": "The board approved P166238 last spring after a long appraisal.",
    # The paraphrase: no word in common with the query.
    "paraphrase.txt": "Remote villages were connected to the power grid for the first time.",
    # Near the query's meaning by a concept or two, with none of its words.
    "outages.txt": "Countryside power cuts grew longer in the dry season.",
    "tariffs.txt": "Electricity tariffs for farming households were reviewed.",
    "solar.txt": "Village solar kits brought light to the schools.",
}

#: Words that mean the same concept for ConceptEmbedder.
CONCEPTS = {
    "rural": "rural",
    "remote": "rural",
    "villages": "rural",
    "village": "rural",
    "countryside": "rural",
    "farming": "rural",
    "electrification": "electricity",
    "electricity": "electricity",
    "power": "electricity",
    "grid": "electricity",
    "connected": "electricity",
    "solar": "electricity",
    "light": "electricity",
}

_WORD = re.compile(r"\w+")


class ConceptEmbedder:
    """A hashing bag of concepts: synonyms in CONCEPTS share one bucket, other words their own."""

    dimensions = 512

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(provider="test", model="concepts", dimensions=self.dimensions)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> Sequence[float]:
        return self._embed(text)

    def count_tokens(self, text: str) -> int:
        return len(_WORD.findall(text))

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            concept = CONCEPTS.get(word, word)
            digest = int.from_bytes(hashlib.blake2b(concept.encode(), digest_size=8).digest())
            vector[digest % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm else vector


def folder_of(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, text in TEXTS.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def found(hits: Sequence[SearchHit]) -> list[str]:
    return [hit.chunk.key.source_id for hit in hits]


def assert_traceable(hits: Sequence[SearchHit], folder: Path) -> None:
    """Every hit names its Record, and its Position cuts its text out of the file."""
    for hit in hits:
        chunk = hit.chunk
        assert chunk.key.source == "docs"
        original = (folder / chunk.key.source_id).read_text(encoding="utf-8")
        assert chunk.position.start is not None and chunk.position.end is not None
        assert original[chunk.position.start : chunk.position.end] == chunk.text


async def test_one_hybrid_query_finds_the_exact_term_and_the_paraphrase(tmp_path: Path) -> None:
    folder = folder_of(tmp_path)
    embedder = ConceptEmbedder()
    pipeline = Pipeline(
        connectors=[FileConnector(FileConnectorConfig(name="docs", path=folder))],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=WholeRecordChunker(WholeRecordChunkerConfig(), embedder),
        embedder=embedder,
        sinks=[MemorySink(MemorySinkConfig())],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )

    async with pipeline:
        await pipeline.run()
        semantic = await pipeline.search(QUERY, k=2, mode=SearchMode.SEMANTIC)
        keyword = await pipeline.search(QUERY, k=2, mode=SearchMode.KEYWORD)
        hybrid = await pipeline.search(QUERY, k=2)  # hybrid: the memory Sink searches by keyword

    assert "code.txt" not in found(semantic), "semantic alone misses the exact code"
    assert "paraphrase.txt" not in found(keyword), "keyword alone misses the paraphrase"
    assert sorted(found(hybrid)) == ["code.txt", "paraphrase.txt"]
    assert_traceable(hybrid, folder)


@pytest.mark.model
def test_one_hybrid_query_finds_both_with_a_real_model(tmp_path: Path) -> None:
    folder = folder_of(tmp_path)
    pipeline = build_pipeline(
        {
            "sources": [{"type": "files", "name": "docs", "path": str(folder)}],
            "extractor": {"type": "text"},
            "chunker": {"type": "whole"},
            "embedder": {"type": "sentence_transformers"},
            "sinks": [{"type": "memory"}],
            "state": {"type": "memory"},
            "retrieval": {"semantic_candidates": 2, "keyword_candidates": 2},
        }
    )
    pipeline.run_sync()

    hybrid = pipeline.search_sync(QUERY, k=3, mode=SearchMode.HYBRID)

    assert {"code.txt", "paraphrase.txt"} <= set(found(hybrid))
    assert_traceable(hybrid, folder)
