"""Start LibAI for local work with one command:  uv run scripts/start.py

`uv run` installs the dependencies first. This script then
1. copies libai.example.yaml to libai.yaml if there is none yet,
2. starts the Docker databases (`docker compose up -d --wait`) when the config uses a
   pgvector, postgres or neo4j component, and
3. runs libai-server and opens the web UI in the browser once it answers.

Arguments go on to libai-server (`--port 8001`, `-c other.yaml`); `--no-browser` keeps the
browser closed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from libai import ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent
DOCKER_TYPES = {"pgvector", "postgres", "neo4j"}


def ensure_config(config: Path) -> None:
    if config.exists():
        return
    example = ROOT / "libai.example.yaml"
    shutil.copyfile(example, config)
    print(f"start: created {config} from {example.name}")


def needs_docker(config: Path) -> bool:
    try:
        loaded = load_config(config)
    except ConfigError:
        return False  # libai-server reports the error itself
    specs = [*loaded.sinks, loaded.state]
    return any(spec.get("type") in DOCKER_TYPES for spec in specs)


def start_docker() -> None:
    print("start: the config uses Docker databases: docker compose up -d --wait")
    try:
        subprocess.run(["docker", "compose", "up", "-d", "--wait"], cwd=ROOT, check=True)
    except FileNotFoundError:
        sys.exit("start: docker is not installed or not on PATH")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"start: docker compose failed ({exc.returncode}); is Docker running?")


def open_when_ready(host: str, port: int) -> None:
    def wait_and_open() -> None:
        for _ in range(120):
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            return
        webbrowser.open(f"http://{host}:{port}")

    threading.Thread(target=wait_and_open, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", type=Path, default=ROOT / "libai.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    args.config = args.config.resolve()
    os.chdir(ROOT)  # the config's relative paths (.libai/, ./tests/...) are from here

    ensure_config(args.config)
    if needs_docker(args.config):
        start_docker()
    if not args.no_browser:
        open_when_ready(args.host, args.port)
    command = [sys.executable, "-m", "libai_server", "-c", str(args.config)]
    server = subprocess.Popen([*command, "--host", args.host, "--port", str(args.port)])
    try:
        return server.wait()
    except KeyboardInterrupt:  # Ctrl+C reaches the server too: let it shut down cleanly
        return server.wait()


if __name__ == "__main__":
    raise SystemExit(main())
