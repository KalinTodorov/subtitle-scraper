"""The LibAI web UI: run history, a live Run view and a Record inspector, outside the library.

It uses only what `libai` itself exports (ADR 0005): `build_pipeline`, the
Pipeline's `run`, `runs`, `events`, `record_keys` and `inspect`, and the events
a run sends its observers. When the
UI needs more, the library's public API grows; the server never reaches inside.
"""

from libai_server.app import create_app

__all__ = ["create_app"]
