# The web server and answer generation live outside the library

The ingestion library stops at indexing and `search()`. The web UI (a FastAPI app with HTMX pages and SSE) and LLM answer generation (an `Answerer` behind a provider interface, OpenRouter by default with Ollama as an optional offline provider) live in a separate `server` package. That package uses only the library's public API: `build_pipeline`, pipeline events, StateStore queries and `search`. If the UI needs something the public API doesn't offer, the public API is extended; the server never reaches into internals. This keeps web and LLM dependencies out of the library, and gives the library a second real consumer (after the CLI) that tests whether its public API is complete.

## Consequences

- Pipeline events must be serialisable, and Ingestion Runs and their events are stored in the StateStore so the UI can show history and retry Failed Records.
- Runs started from the UI execute as background tasks in the server process. A job queue is deliberately out of scope.
