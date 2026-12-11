"""Command-line entry point: `libai ingest` and `libai search`.

The CLI is a thin consumer of the public API (build_pipeline, run, search).
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

from libai.config import ConfigError, build_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="libai", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help)
        command.add_argument(
            "-c", "--config", type=Path, default=Path("libai.yaml"), help="YAML config file"
        )
        return command

    add("ingest", "Run an Ingestion Run over every configured Source")
    search = add("search", "Find the Chunks closest to a query")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        pipeline = build_pipeline(args.config)
    except ConfigError as exc:
        print(f"libai: config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ingest":
        summary = pipeline.run_sync()
        print(
            f"{summary.records} records: {summary.ingested} ingested, {summary.skipped} skipped"
            f" (unchanged), {summary.same_content} with the same content (not re-embedded);"
            f" {summary.removed} removed (gone from their Source); {summary.chunks} chunks"
            " written."
        )
        return 0

    hits = pipeline.search_sync(args.query, k=args.k)
    if not hits:
        print("No results. Has anything been ingested?")
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        print(f"{rank}. {hit.score:.3f}  {chunk.key}  ({chunk.position})")
        snippet = " ".join(chunk.text.split())
        print(textwrap.indent(textwrap.shorten(snippet, width=160), "   "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
