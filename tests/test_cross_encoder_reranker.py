"""The cross-encoder Reranker, end to end on the real default model.

Retrieval by words ranks a Chunk that repeats the query's words above the one
that answers it; the cross-encoder reads each Chunk with the query and puts the
answer first. A French query, sharing no word with any Chunk, finds the English
answer only through the reranker. The model (about 470 MB) is downloaded
the first time and cached by Hugging Face.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from libai import SearchMode, build_pipeline

pytest.importorskip(
    "sentence_transformers", reason="needs the optional extra libai[sentence-transformers]"
)

pytestmark = pytest.mark.model

TEXTS = {
    # Every word of the English query, and no answer.
    "echo.txt": "Which crop became the largest harvest? The survey asked which crop became"
    " the largest harvest, but the report gives no answer.",
    "rice.txt": "After irrigation was expanded, dry-season boro rice overtook every other"
    " crop in Bangladesh to become the country's biggest harvest.",
    "roads.txt": "Rural roads in Nepal halved travel times to the nearest health post.",
}


def config(folder: Path, reranker: bool) -> dict[str, object]:
    retrieval: dict[str, object] = {"reranker": {"type": "cross_encoder"}} if reranker else {}
    return {
        "sources": [{"type": "files", "name": "docs", "path": str(folder)}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 400},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
        "retrieval": retrieval,
    }


#: For the French query: other topics only. The echo Chunk fools the small multilingual
#: model across languages too, since it holds the question's exact translation.
FRENCH_TEXTS = {
    "fees.txt": "Girls' secondary school enrolment in Malawi rose once fees were removed.",
    "rice.txt": TEXTS["rice.txt"],
    "roads.txt": TEXTS["roads.txt"],
}


def write(folder: Path, texts: dict[str, str] = TEXTS) -> Path:
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


async def test_the_cross_encoder_lifts_the_chunk_that_answers_above_one_that_echoes(
    tmp_path: Path,
) -> None:
    query = "Which crop became the largest harvest?"
    plain = build_pipeline(config(write(tmp_path), reranker=False))
    reranked = build_pipeline(config(tmp_path, reranker=True))
    async with plain, reranked:
        await plain.run()
        await reranked.run()
        before = await plain.search(query, k=1)
        after = await reranked.search(query, k=1)

    assert before[0].chunk.key.source_id == "echo.txt", "retrieval by words alone is fooled"
    assert after[0].chunk.key.source_id == "rice.txt"


async def test_the_default_model_reranks_english_chunks_for_a_french_query(
    tmp_path: Path,
) -> None:
    # No word in common with any Chunk: the fake embedder ranks them all alike.
    query = "Quelle culture est devenue la plus grande récolte ?"
    plain = build_pipeline(config(write(tmp_path, FRENCH_TEXTS), reranker=False))
    reranked = build_pipeline(config(tmp_path, reranker=True))
    async with plain, reranked:
        await plain.run()
        await reranked.run()
        before = await plain.search(query, k=1, mode=SearchMode.SEMANTIC)
        after = await reranked.search(query, k=1, mode=SearchMode.SEMANTIC)

    assert before[0].chunk.key.source_id != "rice.txt", "retrieval alone cannot tell"
    assert after[0].chunk.key.source_id == "rice.txt"
