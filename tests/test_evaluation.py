"""Retrieval evaluation: recall@k and MRR of a search over labelled questions.

The search is faked: each question's hits are given outright, so the numbers
expected here are worked out by hand from those rankings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from libai.core import Chunk, Position, RecordKey, SearchHit
from libai.evaluation import LabelledQuestion, evaluate


def hit(source_id: str, text: str) -> SearchHit:
    chunk = Chunk(
        key=RecordKey(source="docs", source_id=source_id),
        ordinal=0,
        text=text,
        position=Position(start=0, end=len(text)),
    )
    return SearchHit(chunk=chunk, score=0.5)


def question(text: str, source_id: str, *evidence: str) -> LabelledQuestion:
    return LabelledQuestion(
        question=text,
        key=RecordKey(source="docs", source_id=source_id),
        evidence=list(evidence),
    )


class FakeSearch:
    """Answers each question with the hits given for it, and records the `k` asked for."""

    def __init__(self, rankings: Mapping[str, Sequence[SearchHit]]) -> None:
        self.rankings = rankings
        self.asked: list[int] = []

    async def __call__(self, query: str, k: int) -> Sequence[SearchHit]:
        self.asked.append(k)
        return list(self.rankings[query])[:k]


async def test_the_evidence_at_rank_two_counts_for_recall_at_five_and_scores_half() -> None:
    search = FakeSearch(
        {
            "How many schools?": [
                hit("a", "Roads were built in three districts."),
                hit("a", "The project built 40 schools in Turkana."),
                hit("b", "Unrelated text."),
            ]
        }
    )

    result = await evaluate(
        search, [question("How many schools?", "a", "built 40 schools")], ks=(1, 5)
    )

    assert result.recall(1) == 0.0
    assert result.recall(5) == 1.0
    assert result.mrr == 0.5


async def test_a_quote_matches_whatever_the_case_and_line_breaks_of_the_chunk() -> None:
    search = FakeSearch({"Q": [hit("a", "The project BUILT 40\nschools  in Turkana.")]})

    result = await evaluate(search, [question("Q", "a", "built 40 schools")], ks=(1,))

    assert result.recall(1) == 1.0


async def test_the_same_quote_from_another_record_is_not_the_evidence() -> None:
    search = FakeSearch({"Q": [hit("b", "It built 40 schools."), hit("a", "It built 40 schools.")]})

    result = await evaluate(search, [question("Q", "a", "built 40 schools")], ks=(1, 2))

    assert result.recall(1) == 0.0
    assert result.mrr == 0.5


async def test_averages_over_questions_and_a_miss_scores_nothing() -> None:
    search = FakeSearch(
        {
            "Q1": [hit("a", "built 40 schools")],  # rank 1
            "Q2": [hit("x", "-"), hit("x", "-"), hit("x", "-"), hit("b", "paved 12 km")],  # 4
            "Q3": [hit("c", "a different passage of the right Record")],  # missed
        }
    )
    questions = [
        question("Q1", "a", "built 40 schools"),
        question("Q2", "b", "paved 12 km"),
        question("Q3", "c", "the answer"),
    ]

    result = await evaluate(search, questions, ks=(1, 5))

    assert search.asked == [5, 5, 5]  # the deepest k, once per question
    assert result.recall(1) == pytest.approx(1 / 3)
    assert result.recall(5) == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx((1 + 1 / 4 + 0) / 3)
    assert [r.rank for r in result.results] == [1, 4, None]
    # Q3's Record came back, though not the passage that answers it.
    assert [r.record_rank for r in result.results] == [1, 4, 1]
    assert result.record_recall(1) == pytest.approx(2 / 3)
    assert result.record_recall(5) == 1.0


async def test_recall_deeper_than_the_search_went_is_refused() -> None:
    search = FakeSearch({"Q": [hit("a", "built 40 schools")]})

    result = await evaluate(search, [question("Q", "a", "built 40 schools")], ks=(1, 5))

    with pytest.raises(ValueError, match="10"):
        result.recall(10)


async def test_no_questions_is_refused() -> None:
    with pytest.raises(ValueError, match="question"):
        await evaluate(FakeSearch({}), [], ks=(1,))
