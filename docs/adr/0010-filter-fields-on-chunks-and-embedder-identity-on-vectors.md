# Filter fields travel on each Chunk, and the embedder identity on each vector

A vector index filters by a Record's country, language, document type and date, but a Sink is only given `replace(key, chunks)`. So the Pipeline copies those fields from the Record's metadata onto every Chunk, as a typed `FilterFields`, right after chunking. A Connector that knows them puts them in `Record.metadata` under the same keys (`country`, `language`, `document_type`, `date`). The Source is not copied: every Chunk already has it in its key. `Searchable.search` takes a `SearchFilters` (any of several values per field, a date range) and must apply it before taking the best `k`.

To enforce ADR 0003, each `EmbeddedChunk` carries the `EmbedderIdentity` that made its vector, and `search` takes the identity of the query's embedder. A vector index binds itself to the first identity that writes to it, and raises `EmbedderMismatchError` (a `SinkError`) for any other, on every write and every query.

## Considered Options

- **Hand the Record to `Sink.replace`**: Chunks stay lean, but every Sink and the removal path (`replace(key, [])`, which has no Record) would change, and search hits could not show their country or date.
- **Copy the whole metadata dict onto each Chunk**: flexible, but untyped, and it copies everything a Source knows onto every Chunk.
- **The Pipeline binds a Sink to the embedder once, after opening it**: fewer arguments per call, but the check then relies on every caller remembering to bind; carried on each vector, it cannot be skipped.
- **The Sink's YAML names the embedder**: repeats the embedder's settings, and cannot see a YAML that disagrees with the embedder actually used.

## Consequences

- `Chunk` and `EmbeddedChunk` changed, so a `MemorySink` snapshot from before this change no longer loads. Ingest again.
- A malformed filter field (a date that is no date, say) fails its Record at the chunking stage.
- An index stays bound even after every Chunk is removed. Switching models means a new index (a new `table:` for pgvector, a new `path:` for the memory Sink), or deleting the old one.
- Typed fields fit the World Bank catalog. A Source with other filterable fields needs a new field here, which is a change to the core.
- This bends ADR 0002 a little: the core now names fields (`country`, `document_type`) that come from World Bank catalogs. They stay optional plain strings, so a Source without them leaves them None, and no World Bank schema is imported. The field is `document_type` because the catalog calls it that; it does not make every Record a Document.
- A vector index refuses a write before storing anything (`EmbedderMismatchError.check_write`), so a refused first write does not bind it. Once bound, it never changes embedder.
