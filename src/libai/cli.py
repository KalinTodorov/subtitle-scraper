"""Command-line entry point: `libai ingest`, `libai retry`, `libai runs` and `libai search`.

The CLI is a thin consumer of the public API (build_pipeline, run, retry, runs,
search). Its progress display is an observer of the run's events.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from libai.config import ConfigError, build_pipeline
from libai.core import (
    ChunksIndexed,
    Observer,
    PipelineEvent,
    RecordFailed,
    RecordRemoved,
    RecordSkipped,
    SearchMode,
    SkipReason,
    StageError,
)
from libai.report import RunReport
from libai.retrieval import SearchUnavailableError


class ProgressDisplay:
    """Prints one line per Record as the run's events arrive."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream

    async def notify(self, event: PipelineEvent) -> None:
        line = self.describe(event)
        if line is not None:
            print(f"  {line}", file=self.stream, flush=True)

    @staticmethod
    def describe(event: PipelineEvent) -> str | None:
        """One line for an event about a Record; None for the rest."""
        match event:
            case RecordSkipped(reason=SkipReason.FINGERPRINT):
                return f"skipped  {event.key} (unchanged)"
            case RecordSkipped(reason=SkipReason.SAME_CONTENT):
                return f"skipped  {event.key} (same content)"
            case ChunksIndexed():
                return f"indexed  {event.key} ({event.chunks} chunks)"
            case RecordRemoved():
                return f"removed  {event.key} (gone from its Source)"
            case RecordFailed():
                doing = " while removing it" if event.removing else ""
                return f"FAILED   {event.key} at {event.stage}{doing}: {event.reason}"
            case _:
                return None


def _counts(report: RunReport) -> str:
    return (
        f"{report.records} records: {report.ingested} ingested, {report.skipped} skipped"
        f" (unchanged), {report.same_content} with the same content (not re-embedded);"
        f" {report.removed} removed (gone from their Source); {len(report.failed)} failed;"
        f" {report.chunks} chunks written."
    )


def _outcome(report: RunReport) -> str:
    if report.aborted is not None:
        outcome = f"stopped: {report.aborted}"
    else:
        outcome = "finished" if report.finished else "unfinished (the process ended mid-run)"
    return f"{outcome} (retry of {report.retry_of})" if report.retry_of else outcome


def _run_and_print(start: Callable[[Sequence[Observer]], RunReport]) -> int:
    """Start a run with a progress display; print its counts and return the exit code."""
    try:
        report = start([ProgressDisplay(sys.stderr)])
    except StageError as exc:
        print(f"libai: run stopped at {exc.stage}: {exc}", file=sys.stderr)
        return 1
    print(_counts(report))
    return 1 if report.failed else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="libai", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help)
        command.add_argument(
            "-c", "--config", type=Path, default=Path("libai.yaml"), help="YAML config file"
        )
        return command

    ingest = add("ingest", "Run an Ingestion Run over every configured Source")
    ingest.add_argument("--fail-fast", action="store_true", help="stop at the first Failed Record")
    retry = add("retry", "Run again only the Failed Records of one Ingestion Run")
    retry.add_argument("run_id", help="the run whose Failed Records to retry (see `libai runs`)")
    retry.add_argument("--fail-fast", action="store_true", help="stop at the first Failed Record")
    runs = add("runs", "List the Ingestion Runs the StateStore kept, oldest first")
    runs.add_argument("run_id", nargs="?", help="list this run's events instead")
    search = add("search", "Find the Chunks that best answer a query")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    search.add_argument(
        "--mode",
        choices=[mode.value for mode in SearchMode],
        help="rank by meaning (semantic), by exact words (keyword), or both fused by rank"
        " (hybrid); default: hybrid when a Sink searches by keyword, semantic otherwise",
    )
    search.add_argument(
        "--expand",
        action="store_true",
        help="also bring in Records a graph Sink relates to the ones found (graph expansion)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        pipeline = build_pipeline(args.config)
    except ConfigError as exc:
        print(f"libai: config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ingest":
        return _run_and_print(
            lambda observers: pipeline.run_sync(observers=observers, fail_fast=args.fail_fast)
        )

    if args.command == "retry":
        try:
            return _run_and_print(
                lambda observers: pipeline.retry_sync(
                    args.run_id, observers=observers, fail_fast=args.fail_fast
                )
            )
        except ValueError as exc:  # no such run, or a Source no longer configured
            print(f"libai: {exc}", file=sys.stderr)
            return 1

    if args.command == "runs" and args.run_id:
        events = pipeline.events_sync(args.run_id)
        if not events:
            print(f"libai: no run {args.run_id!r}", file=sys.stderr)
            return 1
        for event in events:
            line = ProgressDisplay.describe(event)
            if line is not None:
                print(f"  {line}")
        print(_outcome(RunReport.from_events(events)))
        return 0

    if args.command == "runs":
        reports = pipeline.runs_sync()
        if not reports:
            print("No runs yet.")
        for report in reports:
            started = f"{report.started_at:%Y-%m-%d %H:%M:%S}" if report.started_at else "?"
            print(f"{report.run_id}  {started}  {_outcome(report)}  {_counts(report)}")
        return 0

    try:
        hits = pipeline.search_sync(
            args.query,
            k=args.k,
            mode=SearchMode(args.mode) if args.mode else None,
            expand=args.expand,
        )
    except SearchUnavailableError as exc:
        print(f"libai: {exc}", file=sys.stderr)
        return 1
    if not hits:
        print("No results. Has anything been ingested?")
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        print(f"{rank}. {hit.score:.3f}  {chunk.key}  ({chunk.position})")
        snippet = " ".join(chunk.text.split())
        print(textwrap.indent(textwrap.shorten(snippet, width=160), "   "))
        if hit.related is not None:
            via = hit.related.via
            print(f"   related to {hit.related.seed} through {via.kind} {via.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
