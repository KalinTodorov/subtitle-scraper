"""The LibAI web UI: run history and a live Run view, outside the library (ADR 0005).

It uses only what `libai` itself exports: `build_pipeline`, the Pipeline's
`run`, `runs` and `events`, and the events a run sends its observers. When the
UI needs more, the library's public API grows; the server never reaches inside.
"""

from libai_server.app import create_app

__all__ = ["create_app"]
