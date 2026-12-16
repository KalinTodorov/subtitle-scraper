"""Reciprocal Rank Fusion: candidate lists merge by rank, never by raw score."""

from __future__ import annotations

import pytest

from libai.core import Chunk, Position, RecordKey, SearchHit
from libai.retrieval import reciprocal_rank_fusion


def hit(source_id: str, score: float, ordinal: int = 0) -> SearchHit:
    text = f"text of {source_id}"
    chunk = Chunk(
        key=RecordKey(source="docs", source_id=source_id),
        ordinal=ordinal,
        text=text,
        position=Position(start=0, end=len(text)),
    )
    return SearchHit(chunk=chunk, score=score)


def ids(hits: list[SearchHit]) -> list[str]:
    return [f"{h.chunk.key.source_id}#{h.chunk.ordinal}" for h in hits]


def test_a_chunk_ranked_well_in_both_lists_beats_one_ranked_first_in_one() -> None:
    semantic = [hit("a", 0.9), hit("b", 0.8)]
    keyword = [hit("d", 12.0), hit("b", 11.0)]

    fused = reciprocal_rank_fusion([semantic, keyword], rrf_k=60)

    # b: 1/62 + 1/62; a: 1/61; d: 1/61 (a tie keeps first-seen order)
    assert ids(fused) == ["b#0", "a#0", "d#0"]
    assert fused[0].score == pytest.approx(2 / 62)
    assert fused[1].score == pytest.approx(1 / 61)


def test_a_chunk_found_by_both_modes_appears_once_with_its_position() -> None:
    semantic = [hit("a", 0.9), hit("a", 0.5, ordinal=1)]
    keyword = [hit("a", 7.0, ordinal=1)]

    fused = reciprocal_rank_fusion([semantic, keyword], rrf_k=60)

    assert ids(fused) == ["a#1", "a#0"], "the same Record's other Chunk stays apart"
    assert fused[0].chunk.position == Position(start=0, end=len("text of a"))


def test_raw_scores_do_not_matter_only_ranks_do() -> None:
    # Keyword scores dwarf cosine scores; fusing must not notice.
    semantic = [hit("a", 0.99), hit("b", 0.01)]
    keyword = [hit("b", 1000.0), hit("a", 999.0)]
    rescaled = [hit("b", 0.2), hit("a", 0.1)]

    fused = reciprocal_rank_fusion([semantic, keyword], rrf_k=60)
    same = reciprocal_rank_fusion([semantic, rescaled], rrf_k=60)

    assert [h.score for h in fused] == [h.score for h in same]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_the_constant_controls_how_much_a_single_top_rank_dominates() -> None:
    # x is first in one list only; y is third in both.
    one = [hit("x", 1.0), hit("p", 0.9), hit("y", 0.8)]
    two = [hit("q", 1.0), hit("r", 0.9), hit("y", 0.8)]

    small = reciprocal_rank_fusion([one, two], rrf_k=0)  # x: 1/1; y: 1/3 + 1/3
    large = reciprocal_rank_fusion([one, two], rrf_k=1000)  # x: 1/1001; y: 2/1003

    assert ids(small)[0] == "x#0"
    assert ids(large)[0] == "y#0"


def test_empty_lists_fuse_to_nothing() -> None:
    assert reciprocal_rank_fusion([[], []], rrf_k=60) == []
