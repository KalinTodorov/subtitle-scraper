# Async-native component interfaces

Connectors, embedders and indexers spend most of their time waiting on networks and databases, so every public component interface is `async` (for example, `fetch()` returns an `AsyncIterator[Record]`). `Pipeline.run_sync()` is the convenience entry point for callers that are not async. We chose this up front because adding async later would mean changing the signature of every interface and every third-party plugin.

## Considered Options

- **Sync interfaces with thread pools**: simpler to write, but batching and concurrency control end up spread across every implementation.
- **Both sync and async variants of each interface**: twice the surface area to keep consistent, and implementers end up writing everything twice.
