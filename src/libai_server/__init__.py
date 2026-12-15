"""The LibAI web UI: run history, a live Run view, a Record inspector and search.

It sits outside the library and uses only what `libai` itself exports (ADR 0005):
`build_pipeline`, the Pipeline's `run`, `runs`, `events`, `record_keys`,
`inspect` and `search`, the events a run sends its observers, and the search
models and errors. When the UI needs more, the library's public API grows; the
server never reaches inside.
"""

from libai_server.app import create_app

__all__ = ["create_app"]
