"""`libai-server`: serve the web UI over the Pipeline a config file describes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from libai import ConfigError, build_pipeline, load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="libai-server", description=__doc__)
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("libai.yaml"), help="YAML config file"
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        pipeline = build_pipeline(config)
    except ConfigError as exc:
        print(f"libai-server: config error: {exc}", file=sys.stderr)
        return 2

    import uvicorn  # the `server` extra

    from libai_server.app import create_app
    from libai_server.config import build_answerer

    try:
        answerer = build_answerer(config.answerer)
    except ConfigError as exc:
        print(f"libai-server: config error: {exc}", file=sys.stderr)
        return 2
    if answerer is None:
        print("libai-server: answering is off: OPENROUTER_API_KEY is not set", file=sys.stderr)

    # An open Run view streams until its run ends; past this many seconds, shutting down
    # stops waiting for it, so the run is cancelled and kept as aborted (ADR 0007).
    uvicorn.run(
        create_app(pipeline, answerer, config=config, config_path=args.config),
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
