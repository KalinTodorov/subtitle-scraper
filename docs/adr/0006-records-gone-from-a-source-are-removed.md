# Records gone from a Source are removed from every Sink

When a Source's fetch runs to the end without yielding a Record that the StateStore knows, the Record has been deleted from the Source. The Ingestion Run removes it: first from every Sink (`replace(key, [])`, the same idempotent write used for edits), then from the StateStore. Search then never returns text that no longer exists at its Source, which an Ingestion Run's promise ("bring the indexes in line with the Sources") requires.

To find vanished Records, each Connector names its Source (`Connector.source`), and the StateStore lists the Records it holds for a Source (`StateStore.keys(source)`).

## Considered Options

- **Keep them**: needs no Protocol changes, but stale Chunks stay searchable forever and an answer could cite a report that was withdrawn.
- **Tombstone them** (mark removed, keep the Chunks, filter at search time): keeps history, but every Sink and every query would have to honour the mark. Nothing needs that history yet.

## Consequences

- Removal happens only after a fetch finishes. A fetch that raises (an unreachable API, a missing folder) stops the run before the removal step, so an outage can never empty the Sinks.
- A Connector must yield *every* Record of its Source on each fetch. A Connector that fetches only part of a Source (a date filter, say, or "changed since") would have everything else removed. Such a Connector needs its own Source name, or a different removal rule.
- That rule exists for one run at a time: `Pipeline.run(connectors=[...])` takes a Connector that is not one of the Pipeline's own as a **narrowed** stand-in for its Source's (the UI's "Kenya, 2020+, 50 docs"), and the run removes none of that Source's Records. What the narrowed fetch does not yield waits for the next full run, which removes it if it is really gone. `RunStarted.narrowed` keeps which Sources a run narrowed (ticket 27).
- Two Connectors cannot share a Source name; the Pipeline rejects that when it is built. A Record whose key names a different Source than its Connector stops the run.
- Removal only covers the Sources of the configured Connectors. Taking a Connector out of the config, or renaming its Source, leaves the old Source's Records in the Sinks; a renamed Source is ingested afresh under its new name.
- Removal is ordered like ingestion (ADR 0004): Sinks first, StateStore last. If a Sink fails, the StateStore still holds the Record and the next run removes it again. For the same reason a Record is put in the StateStore as `pending` before any Sink is written, so a new Record that reached only some Sinks is still found and removed.
