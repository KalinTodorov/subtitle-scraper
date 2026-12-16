"""Compare chunkers and retrieval modes: recall@k and MRR over a labelled question set.

    uv run python benchmarks/retrieval.py benchmarks/retrieval.yaml

or one chunker per process, gathering the outcomes in one file:

    uv run python benchmarks/retrieval.py benchmarks/retrieval.yaml \
        --results .libai/retrieval.json --only recursive-200

The YAML holds a pipeline without a chunker, the chunkers to compare, the
retrieval modes to compare, and the labelled questions (see
benchmarks/retrieval.yaml). For each chunker the same Records are ingested into
a fresh memory Sink, which searches both by vector and by keyword, and every
question is asked once per retrieval mode of that one index. Payloads are
downloaded once and kept in memory for the later chunkers.

Besides recall and MRR it reports, per chunker, how many questions are
reachable at all: whether some Chunk holds the evidence whole. A quote cut by
a Chunk boundary cannot be found, however good the search. Per mode it reports
how long a search took (median and mean over the questions), the scores of each
kind of question apart (exact terms against paraphrases), and how much time a
Reranker adds to the same mode without it.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from libai import Pipeline, Retriever, build_pipeline
from libai.config import resolve_env
from libai.core import Chunk, Content, Record, RecordKey, SearchHit, SearchMode
from libai.evaluation import Evaluation, LabelledQuestion, evaluate, is_evidence


class _Question(BaseModel):
    """One labelled question as the YAML writes it: its Source comes from the file."""

    model_config = ConfigDict(extra="forbid")

    question: str
    source_id: str
    evidence: list[str] = Field(min_length=1)
    #: Checked here, so a typo in the YAML is an error rather than a new kind.
    kind: Literal["exact", "paraphrase"] | None = None


class _Mode(BaseModel):
    """A way to search the same index: a SearchMode, with or without the Reranker."""

    model_config = ConfigDict(extra="forbid")

    mode: SearchMode
    #: Re-score with the Reranker the pipeline's `retrieval:` section names.
    rerank: bool = False


class _Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline: dict[str, Any]
    chunkers: dict[str, dict[str, Any]] = Field(min_length=1)
    modes: dict[str, _Mode] = Field(
        default={"semantic": _Mode(mode=SearchMode.SEMANTIC)}, min_length=1
    )
    ks: list[int] = Field(default=[1, 3, 5, 10], min_length=1)
    source: str
    questions: list[_Question] = Field(min_length=1)

    def labelled(self) -> list[LabelledQuestion]:
        return [
            LabelledQuestion(
                question=question.question,
                key=RecordKey(source=self.source, source_id=question.source_id),
                evidence=question.evidence,
                kind=question.kind,
            )
            for question in self.questions
        ]

    @property
    def kinds(self) -> list[str]:
        """The kinds of question in the set, in the order they first appear."""
        return list(dict.fromkeys(q.kind for q in self.questions if q.kind is not None))


class _CachingConnector:
    """Wraps a Connector so each payload is downloaded once across all the runs."""

    def __init__(self, inner: Any, cache: dict[str, bytes]) -> None:
        self.inner = inner
        self.cache = cache

    async def __aenter__(self) -> _CachingConnector:
        await self.inner.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.inner.__aexit__(*exc)

    @property
    def source(self) -> str:
        source: str = self.inner.source
        return source

    def fetch(self) -> AsyncIterator[Record]:
        records: AsyncIterator[Record] = self.inner.fetch()
        return records

    async def load(self, record: Record) -> bytes:
        if record.content_ref not in self.cache:
            self.cache[record.content_ref] = await self.inner.load(record)
        return self.cache[record.content_ref]


class _RecordingChunker:
    """Wraps the chunker to keep every Chunk it makes, for the reachability check."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.chunks: dict[RecordKey, Sequence[Chunk]] = {}

    async def __aenter__(self) -> _RecordingChunker:
        if hasattr(self.inner, "__aenter__"):
            await self.inner.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if hasattr(self.inner, "__aexit__"):
            await self.inner.__aexit__(*exc)

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        chunks: Sequence[Chunk] = await self.inner.chunk(record, content)
        self.chunks[record.key] = chunks
        return chunks


class _Outcome(BaseModel):
    name: str
    #: One evaluation of the chunker's index per retrieval mode, by mode name.
    evaluations: dict[str, Evaluation]
    chunks: int
    mean_chars: float
    reachable: int
    ingest_seconds: float
    failed: int


class _SavedOutcomes(BaseModel):
    """Outcomes kept between runs (`--results`), by chunker name."""

    outcomes: dict[str, _Outcome] = {}


async def run_one(
    benchmark: _Benchmark, name: str, cache: dict[str, bytes], questions: list[LabelledQuestion]
) -> _Outcome:
    raw = {
        **benchmark.pipeline,
        "chunker": benchmark.chunkers[name],
        "state": {"type": "memory"},
        "sinks": [{"type": "memory"}],
    }
    pipeline = build_pipeline(raw)
    pipeline.connectors = tuple(
        _CachingConnector(connector, cache) for connector in pipeline.connectors
    )
    recorder = _RecordingChunker(pipeline.chunker)
    pipeline.chunker = recorder
    async with pipeline:
        start = time.perf_counter()
        report = await pipeline.run()
        seconds = time.perf_counter() - start
        for failure in report.failed:
            print(f"  failed: {failure.key} at {failure.stage}: {failure.reason}")
        evaluations = {
            mode: await evaluate_mode(pipeline, spec, questions, benchmark.ks)
            for mode, spec in benchmark.modes.items()
        }
    chunks = [chunk for record in recorder.chunks.values() for chunk in record]
    reachable = sum(
        1 for question in questions if any(is_evidence(chunk, question) for chunk in chunks)
    )
    return _Outcome(
        name=name,
        evaluations=evaluations,
        chunks=len(chunks),
        mean_chars=sum(len(c.text) for c in chunks) / max(len(chunks), 1),
        reachable=reachable,
        ingest_seconds=seconds,
        failed=len(report.failed),
    )


async def evaluate_mode(
    pipeline: Pipeline, spec: _Mode, questions: list[LabelledQuestion], ks: Sequence[int]
) -> Evaluation:
    """Ask every question of the open pipeline's index in one retrieval mode.

    One search runs first, untimed, so loading a model on first use (the
    cross-encoder's) is not charged to the first question.
    """
    configured = pipeline.retriever
    if spec.rerank:
        if configured is None or configured.reranker is None:
            raise SystemExit("A mode with rerank: true needs a reranker under pipeline.retrieval")
        retriever = configured
    else:
        # Over the pipeline's own open components, with its fusion settings but no Reranker.
        retriever = Retriever(
            embedder=pipeline.embedder,
            sinks=pipeline.sinks,
            config=None if configured is None else configured.config,
        )

    async def ask(query: str, k: int) -> Sequence[SearchHit]:
        return await retriever.search(query, k, mode=spec.mode)

    await ask(questions[0].question, max(ks))
    return await evaluate(ask, questions, ks=ks)


def _rows(outcomes: Sequence[_Outcome]) -> list[tuple[str, Evaluation]]:
    """Every (chunker, mode) evaluation, labelled "chunker mode", chunker by chunker."""
    return [
        (f"{outcome.name} {mode}", evaluation)
        for outcome in outcomes
        for mode, evaluation in outcome.evaluations.items()
    ]


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.0f}"


def print_indexes(outcomes: Sequence[_Outcome], questions: int) -> None:
    print(f"\n{'chunker':<16} {'chunks':>6} {'chars':>6} {'reach':>5}  ingest")
    for outcome in outcomes:
        print(
            f"{outcome.name:<16} {outcome.chunks:>6} {outcome.mean_chars:>6.0f}"
            f" {outcome.reachable:>2}/{questions:<2}  {outcome.ingest_seconds:5.0f}s"
        )


def print_scores(rows: Sequence[tuple[str, Evaluation]], ks: Sequence[int], title: str) -> None:
    depth = max(ks)
    recall = "  ".join(f"R@{k:<3}" for k in ks)
    print(f"\n{title}")
    print(
        f"{'chunker mode':<32} {'n':>3}  {recall}  MRR@{depth:<3} Doc@1  Doc@{depth:<3}"
        " ms(med) ms(mean)"
    )
    for label, scores in rows:
        recalls = "  ".join(f"{scores.recall(k):5.2f}" for k in ks)
        print(
            f"{label:<32} {len(scores.results):>3}  {recalls}  {scores.mrr:6.3f}"
            f"  {scores.record_recall(1):5.2f}  {scores.record_recall(depth):6.2f}"
            f"  {_ms(scores.median_seconds):>7} {_ms(scores.mean_seconds):>8}"
        )


def print_rerank_latency(outcomes: Sequence[_Outcome], modes: dict[str, _Mode]) -> None:
    """What each reranked mode adds to the same SearchMode without reranking, per search."""
    pairs = [
        (reranked, plain)
        for reranked, spec in modes.items()
        if spec.rerank
        for plain, plain_spec in modes.items()
        if not plain_spec.rerank and plain_spec.mode is spec.mode
    ]
    if not pairs:
        return
    print("\nTime reranking adds per search:")
    for outcome in outcomes:
        for reranked, plain in pairs:
            after, before = outcome.evaluations[reranked], outcome.evaluations[plain]
            print(
                f"  {outcome.name}: {plain} -> {reranked}: median"
                f" +{_ms(after.median_seconds - before.median_seconds)} ms"
                f" ({_ms(before.median_seconds)} -> {_ms(after.median_seconds)}),"
                f" mean +{_ms(after.mean_seconds - before.mean_seconds)} ms"
            )


def print_ranks(rows: Sequence[tuple[str, Evaluation]]) -> None:
    """Each question's rank of its first relevant hit, per chunker and mode ('-' when missed)."""
    print("\nRank of the first relevant hit, question by question. Columns:")
    for column, (label, _) in enumerate(rows, start=1):
        print(f"  {column:>2}: {label}")
    header = "".join(f"{column:>4}" for column in range(1, len(rows) + 1))
    print(f"{'':>3} {'kind':<10}{header}  question")
    results = zip(*(evaluation.results for _, evaluation in rows), strict=True)
    for n, row in enumerate(results, start=1):
        cells = "".join(f"{'-' if result.rank is None else result.rank:>4}" for result in row)
        kind = row[0].question.kind or ""
        print(f"{n:>3} {kind:<10}{cells}  {row[0].question.question[:70]}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--only", nargs="*", help="run only these chunkers (none: just report)")
    parser.add_argument(
        "--results",
        type=Path,
        help="a JSON file of earlier outcomes: these runs are added to it, and the report"
        " covers every chunker in it (to run chunkers in separate processes)",
    )
    args = parser.parse_args()

    data = resolve_env(yaml.safe_load(args.benchmark.read_text(encoding="utf-8")))
    benchmark = _Benchmark.model_validate(data)
    questions = benchmark.labelled()
    names = list(benchmark.chunkers) if args.only is None else args.only
    saved = _SavedOutcomes()
    if args.results is not None and args.results.exists():
        saved = _SavedOutcomes.model_validate_json(args.results.read_text(encoding="utf-8"))
    cache: dict[str, bytes] = {}
    for name in names:
        print(f"{name}: ingesting and asking {len(questions)} questions...", flush=True)
        saved.outcomes[name] = await run_one(benchmark, name, cache, questions)
        if args.results is not None:
            args.results.write_text(saved.model_dump_json(indent=1), encoding="utf-8")
    # In the YAML's order, then any saved chunker the YAML no longer has.
    order = [n for n in benchmark.chunkers if n in saved.outcomes]
    order += [n for n in saved.outcomes if n not in order]
    outcomes = [saved.outcomes[name] for name in order]
    rows = _rows(outcomes)
    print_indexes(outcomes, len(questions))
    print_scores(rows, benchmark.ks, "All questions:")
    for kind in benchmark.kinds:
        print_scores(
            [(label, evaluation.of_kind(kind)) for label, evaluation in rows],
            benchmark.ks,
            f"Questions of kind {kind!r}:",
        )
    print_rerank_latency(outcomes, benchmark.modes)
    print_ranks(rows)


if __name__ == "__main__":
    asyncio.run(main())
