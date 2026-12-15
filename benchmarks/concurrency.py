"""Time one Ingestion Run of a config at several concurrency levels.

    uv run python benchmarks/concurrency.py benchmarks/documents.yaml 1 4 8

Each run starts from nothing: the config's state and sinks are replaced with
memory ones, so every Record is fetched, extracted, chunked and embedded each
time. The embedder is wrapped to count its `embed_documents` calls.

`--notes N` writes N generated text files into a temporary folder first and
points a `files` Source named `notes` at it (for a config that has none).
"""

from __future__ import annotations

import argparse
import asyncio
import random
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from libai import build_pipeline
from libai.config import load_config
from libai.core import EmbedderIdentity
from libai.embedders.batching import BatchingEmbedder

_WORDS = [
    "rice",
    "harvest",
    "irrigation",
    "district",
    "farmers",
    "yield",
    "school",
    "enrolment",
    "stipend",
    "girls",
    "road",
    "health",
    "post",
    "travel",
    "time",
    "poverty",
    "household",
    "survey",
    "loan",
    "project",
    "country",
    "report",
    "credit",
    "water",
    "sanitation",
    "energy",
    "grid",
    "tariff",
    "reform",
    "growth",
    "inflation",
    "budget",
    "debt",
]


class _CountingEmbedder:
    """Wraps the configured embedder, counting calls and texts."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls = 0
        self.texts = 0

    async def __aenter__(self) -> _CountingEmbedder:
        if hasattr(self.inner, "__aenter__"):
            await self.inner.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if hasattr(self.inner, "__aexit__"):
            await self.inner.__aexit__(*exc)

    @property
    def identity(self) -> EmbedderIdentity:
        identity: EmbedderIdentity = self.inner.identity
        return identity

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls += 1
        self.texts += len(texts)
        result: Sequence[Sequence[float]] = await self.inner.embed_documents(texts)
        return result

    async def embed_query(self, text: str) -> Sequence[float]:
        result: Sequence[float] = await self.inner.embed_query(text)
        return result


def write_notes(folder: Path, count: int) -> None:
    rng = random.Random(16)
    for n in range(count):
        paragraphs = [
            " ".join(rng.choice(_WORDS) for _ in range(rng.randint(40, 120))) + "."
            for _ in range(rng.randint(3, 8))
        ]
        (folder / f"note{n:04}.txt").write_text("\n\n".join(paragraphs), "utf-8")


async def time_run(raw: dict[str, Any], concurrency: int) -> str:
    pipeline = build_pipeline({**raw, "concurrency": concurrency})
    # Count the calls that reach the real embedder, under the batcher if there is one.
    if isinstance(pipeline.embedder, BatchingEmbedder):
        counter = _CountingEmbedder(pipeline.embedder.inner)
        pipeline.embedder.inner = counter
    else:
        counter = _CountingEmbedder(pipeline.embedder)
        pipeline.embedder = counter
    async with pipeline:  # opening (loading a model, say) is not timed
        start = time.perf_counter()
        report = await pipeline.run()
        seconds = time.perf_counter() - start
    if report.failed:
        print("first failure:", report.failed[0].stage, report.failed[0].reason)
    return (
        f"concurrency {concurrency:>2}: {seconds:7.2f}s  {report.records} Records,"
        f" {report.chunks} Chunks, {len(report.failed)} failed,"
        f" {counter.calls} embedder calls ({counter.texts / max(counter.calls, 1):.1f} texts each)"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("levels", type=int, nargs="+")
    parser.add_argument("--notes", type=int, default=0)
    args = parser.parse_args()

    raw = load_config(args.config).model_dump()
    raw["state"] = {"type": "memory"}
    raw["sinks"] = [{"type": "memory"}]
    with tempfile.TemporaryDirectory() as folder:
        if args.notes:
            write_notes(Path(folder), args.notes)
            raw["sources"] = [{"type": "files", "name": "notes", "path": folder}]
        for level in args.levels:
            print(await time_run(raw, level), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
