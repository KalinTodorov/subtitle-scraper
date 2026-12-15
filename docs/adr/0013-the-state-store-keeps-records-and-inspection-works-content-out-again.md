# The StateStore keeps each Record, and inspection works its Content out again

The Record inspector (ticket 23) shows one Record's metadata, its Content with Positions, where it was cut into Chunks, and which Sinks hold it. Before this, none of that could be read back: the StateStore kept only a Record's key, Fingerprint, Content Hash and status, a Connector can only list its whole Source, and a Sink could only be searched.

- **The StateStore keeps the Record.** `RecordState.record` holds the Record as it was last fetched: metadata, MIME type, `content_ref` and provenance. The SQLite and Postgres stores add a JSON column to an existing table when they open. A Record is kept whenever its state is written, and a Record skipped by its Fingerprint has it filled in if its state was kept before this change. Otherwise skipping still writes nothing.
- **`Pipeline.inspect(key)` works out the Content and Chunks again.** It loads the payload through the Record's Connector, then extracts and chunks it with the configured components, as a run would, but embeds and writes nothing. `content_changed` compares the result with the stored Content Hash. If any step fails, `problem` says why, and the metadata and Sinks are still shown.
- **Sinks may be `Inspectable`.** This optional Protocol, `chunks(key)`, lists what a Sink holds for a Record. The memory, pgvector and Neo4j Sinks implement it, and `SinkContract` checks it. A Sink that is not Inspectable is shown as "cannot tell".

## Considered Options

- **Look the Record up at its Source** (an optional `Connector.get(key)`): the metadata would always be current, but it would cost a live request per page for the World Bank Sources, and a Connector that cannot look up one Record could not be inspected at all.
- **Store the Content too**: the inspector would show exactly what was chunked, without downloading anything. But a PDF's Content is large, and the StateStore would grow by the size of the corpus. Instead, the Content Hash says whether what is shown today is what was ingested.
- **Show only the Chunks the Sinks hold**: nothing would be downloaded, but there would be no Content to draw the Chunk boundaries on.
- **Trust the StateStore about the Sinks**: a `done` Record is in every Sink by definition (ADR 0004), so the Sinks would not need to change. But the inspector is where you look when you suspect that is not true.

## Consequences

- A Record's metadata is stored as JSON, so it comes back as plain JSON: a model or a date in `Record.metadata` (a `DocumentSchema`, say) comes back as a dict or a string.
- Inspecting a World Bank Document downloads its PDF again, so a page can take seconds.
- The inspector shows only Records that have state. A Record that failed on its first run has none; its reason is in the run's Failed Records.
