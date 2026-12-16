"""Retrieval evaluation: how well a search finds the answers to labelled questions.

A labelled question names the Record that answers it and one or more evidence
quotes: short excerpts of that Record's Content that hold the answer. A hit is
relevant when its Chunk comes from that Record and contains one of the quotes.
Labels never name Chunks, so one labelled set scores indexes built with any
chunker, which is what comparing chunkers needs.
"""

from __future__ import annotations

import statistics
import time
import unicodedata
from collections.abc import Awaitable, Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from libai.core import Chunk, RecordKey, SearchHit

#: A search to evaluate: the `k` best hits for a query, best first (`Pipeline.search`, say).
type Search = Callable[[str, int], Awaitable[Sequence[SearchHit]]]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LabelledQuestion(_Model):
    """A question, and where its answer is: a Record and quotes from its Content."""

    question: str
    key: RecordKey
    #: Excerpts of the Record's Content that answer the question; any one is enough.
    evidence: list[str] = Field(min_length=1)
    #: What sort of question it is (say, "exact" when it names a code or a name the
    #: answer uses, "paraphrase" when it shares few words with it): `Evaluation.of_kind`
    #: scores each kind apart, since search modes differ most between them.
    kind: str | None = None


class QuestionResult(_Model):
    """How one question fared: ranks count from 1, and None means not in the hits."""

    question: LabelledQuestion
    #: The rank of the first hit that holds the evidence.
    rank: int | None
    #: The rank of the first hit from the right Record, evidence or not.
    record_rank: int | None
    #: How long the search took to answer, in seconds.
    seconds: float


class Evaluation(_Model):
    """The results of one evaluation, question by question, with their averages."""

    results: list[QuestionResult] = Field(min_length=1)
    #: How many hits the search was asked for per question: no k beyond it can be scored.
    depth: int

    def of_kind(self, kind: str) -> Evaluation:
        """The same evaluation over the questions of one kind only."""
        results = [r for r in self.results if r.question.kind == kind]
        if not results:
            raise ValueError(f"No question is of kind {kind!r}")
        return Evaluation(results=results, depth=self.depth)

    def recall(self, k: int) -> float:
        """The share of questions with a relevant hit in the top `k`.

        Each question has one answer (any of its quotes), so this is also
        called the hit rate.
        """
        return self._share(k, lambda r: r.rank)

    def record_recall(self, k: int) -> float:
        """The share of questions whose Record is in the top `k`, by any of its Chunks.

        Above `recall(k)`, the gap is the right Record found at the wrong Chunk.
        """
        return self._share(k, lambda r: r.record_rank)

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank over the top `depth` hits; a question missed there scores 0."""
        return sum(1 / r.rank for r in self.results if r.rank is not None) / len(self.results)

    @property
    def mean_seconds(self) -> float:
        """How long a search took on average, in seconds."""
        return statistics.fmean(r.seconds for r in self.results)

    @property
    def median_seconds(self) -> float:
        """How long the middle search took, in seconds: one slow outlier moves it little."""
        return statistics.median(r.seconds for r in self.results)

    def _share(self, k: int, rank: Callable[[QuestionResult], int | None]) -> float:
        if k > self.depth:
            raise ValueError(f"The search was asked for {self.depth} hits, not {k}")
        found = sum(1 for result in self.results if (n := rank(result)) is not None and n <= k)
        return found / len(self.results)


def is_from_record(chunk: Chunk, question: LabelledQuestion) -> bool:
    """Whether a Chunk comes from the Record that answers the question."""
    return chunk.key == question.key


def is_evidence(chunk: Chunk, question: LabelledQuestion) -> bool:
    """Whether a Chunk answers the question: from its Record, holding one of its quotes.

    A quote cut in two by a Chunk boundary is in neither Chunk, so a chunker
    can make a question unanswerable however good the search is.
    """
    if not is_from_record(chunk, question):
        return False
    text = _comparable(chunk.text)
    return any(_comparable(quote) in text for quote in question.evidence)


def _comparable(text: str) -> str:
    """Text compared without case, and with every run of whitespace as one space.

    PDF text breaks lines inside sentences, and a Chunk that spans pages joins
    them with a line break (ADR 0009): neither should hide a quote.
    """
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


async def evaluate(
    search: Search,
    questions: Sequence[LabelledQuestion],
    ks: Sequence[int] = (1, 5, 10),
    clock: Callable[[], float] = time.perf_counter,
) -> Evaluation:
    """Ask `search` each question for its top `max(ks)` hits and rank the first relevant one.

    Each search is timed with `clock` (seconds), one question at a time, so
    the times are comparable between searches evaluated the same way.
    """
    if not questions:
        raise ValueError("An evaluation needs at least one labelled question")
    depth = max(ks)
    results: list[QuestionResult] = []
    for question in questions:
        start = clock()
        hits = await search(question.question, depth)
        seconds = clock() - start
        results.append(
            QuestionResult(
                question=question,
                rank=_first(hits, question, is_evidence),
                record_rank=_first(hits, question, is_from_record),
                seconds=seconds,
            )
        )
    return Evaluation(results=results, depth=depth)


def _first(
    hits: Sequence[SearchHit],
    question: LabelledQuestion,
    wanted: Callable[[Chunk, LabelledQuestion], bool],
) -> int | None:
    """The rank of the first hit whose Chunk `wanted` accepts for this question, from 1."""
    return next((n for n, hit in enumerate(hits, start=1) if wanted(hit.chunk, question)), None)
