# Ingestion state lives in a StateStore, separate from Sinks

What has been ingested (Record id, Fingerprint, Content Hash, status) is kept in a dedicated StateStore. Postgres is used in deployment and SQLite locally. The vector index and the knowledge graph are write-only Sinks. A Record is marked done only after every Sink has accepted it. If any Sink fails, the Record becomes a Failed Record and is retried on the next run, which is safe because each Sink's write is an idempotent "replace all data for this Record". This gives at-least-once delivery without distributed transactions.

## Considered Options

- **Use the vector index as the source of truth**: with two or more Sinks no single one can be authoritative, and the graph and vector index could drift apart without anyone noticing.
- **Two-phase commit across Sinks**: Postgres and Neo4j can't share a transaction, so this is out of proportion for a batch pipeline.
