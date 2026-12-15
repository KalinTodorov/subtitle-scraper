"""The sentence-transformers Embedder, on the real default model (multilingual-e5-small).

The model is downloaded the first time (about 470 MB) and cached by Hugging Face.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from libai import build_pipeline
from libai.embedders.sentence_transformers import (
    SentenceTransformerEmbedder,
    SentenceTransformerEmbedderConfig,
)

pytest.importorskip(
    "sentence_transformers", reason="needs the optional extra libai[sentence-transformers]"
)

pytestmark = pytest.mark.model

ENGLISH_DOCS = {
    "roads.txt": "The rural roads programme in Nepal connected remote mountain villages to"
    " district markets. Travel times to the nearest health post fell by half.",
    "rice.txt": "Rice production in Bangladesh rose sharply after irrigation schemes were"
    " expanded. The dry-season boro crop became the country's largest harvest.",
    "schools.txt": "Girls' secondary school enrolment in Malawi increased after the stipend"
    " programme removed school fees.",
}


def english_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, text in ENGLISH_DOCS.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def config(folder: Path, chunker: dict[str, object]) -> dict[str, object]:
    return {
        "sources": [{"type": "files", "name": "docs", "path": str(folder)}],
        "extractor": {"type": "text"},
        "chunker": chunker,
        "embedder": {"type": "sentence_transformers"},
        "sinks": [{"type": "memory"}],
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Combien de temps faut-il pour aller au centre de santé ?", "roads.txt"),
        ("la récolte de riz au Bangladesh", "rice.txt"),
        ("les bourses pour la scolarisation des filles", "schools.txt"),
    ],
)
async def test_a_french_query_finds_the_relevant_english_chunk(
    tmp_path: Path, query: str, expected: str
) -> None:
    pipeline = build_pipeline(config(english_folder(tmp_path), {"type": "fixed", "size": 400}))
    async with pipeline:
        await pipeline.run()
        hits = await pipeline.search(query, k=3)

    assert hits[0].chunk.key.source_id == expected


async def test_documents_are_embedded_in_batches_of_the_configured_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sentence_transformers import SentenceTransformer

    batches: list[int] = []
    encode = SentenceTransformer.encode

    def spy(model: SentenceTransformer, sentences: list[str], **kwargs: Any) -> Any:
        batches.append(len(sentences))
        return encode(model, sentences, **kwargs)

    monkeypatch.setattr(SentenceTransformer, "encode", spy)
    texts = [f"sentence number {n}" for n in range(5)]

    async with SentenceTransformerEmbedder(SentenceTransformerEmbedderConfig(batch_size=2)) as e:
        vectors = await e.embed_documents(texts)

    assert batches == [2, 2, 1]
    assert len(vectors) == 5


async def test_counts_the_tokens_the_model_sees_for_a_document() -> None:
    async with SentenceTransformerEmbedder(SentenceTransformerEmbedderConfig()) as e:
        # <s> passage : hello world </s>: the prefix and special tokens fill the model's
        # sequence too, so a Chunk of max_seq_length tokens is never truncated.
        assert e.count_tokens("hello world") == 7


async def test_token_chunkers_size_chunks_with_the_models_tokens(tmp_path: Path) -> None:
    chunker = {"type": "recursive", "max_tokens": 16, "overlap": 0}
    pipeline = build_pipeline(config(english_folder(tmp_path), chunker))
    async with pipeline:
        summary = await pipeline.run()

    # roads.txt alone is about 35 tokens: more than one 16-token Chunk.
    assert summary.chunks > len(ENGLISH_DOCS)
