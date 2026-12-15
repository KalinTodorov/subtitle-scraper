"""`libai-server`: serve the web UI over the Pipeline a config file describes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from libai import ConfigError, build_pipeline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="libai-server", description=__doc__)
    parser.add_argument(
        "-c", "--config", type=Path, default=Path("libai.yaml"), help="YAML config file"
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    args = parser.parse_args(argv)
    try:
        pipeline = build_pipeline(args.config)
    except ConfigError as exc:
        print(f"libai-server: config error: {exc}", file=sys.stderr)
        return 2

    import uvicorn  # the `server` extra

    from libai_server.app import create_app

    # An open Run view streams until its run ends; past this many seconds, shutting down
    # stops waiting for it, so the run is cancelled and kept as aborted (ADR 0007).
    uvicorn.run(create_app(pipeline), host=args.host, port=args.port, timeout_graceful_shutdown=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
