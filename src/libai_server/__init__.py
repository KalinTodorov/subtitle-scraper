"""The LibAI web UI: run history, a live Run view, a Record inspector, a graph view, search
and answers.

It sits outside the library and uses only what `libai` itself exports (ADR 0005):
`build_pipeline` and `build_connector`, the Pipeline's `run`, `retry`, `runs`,
`events`, `record_keys`, `inspect`, `neighbourhood` and `search`, the events a
run sends its observers, and the search and graph models and errors. When the
UI needs more, the library's public API grows; the server never reaches inside.

Answers come from an Answerer, which asks a Provider (OpenRouter by default)
to answer from the Chunks a search returned and to cite them by number.
"""

from libai_server.answering import Answer, Answerer, AnswerError, Citation, Provider
from libai_server.app import create_app

__all__ = ["Answer", "AnswerError", "Answerer", "Citation", "Provider", "create_app"]
