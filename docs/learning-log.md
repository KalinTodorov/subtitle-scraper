# Learning log

What each piece of work taught, in a few lines. Decisions themselves live in `docs/adr/`.

## 12: OpenAI and Azure OpenAI embedders (implemented and drafted by Claude; rewrite it in your own words)

- **Fake at the transport, not the client.** `httpx.MockTransport` answers the embedder's real HTTP requests, so the tests see the URL, headers and JSON the embedder actually sends, and the `EmbedderContract` runs unchanged with no network.
- **Inject the clock.** Retries wait, and tests must not. The constructor takes a `sleep` function (`asyncio.sleep` by default), so a test records each wait instead of waiting, and can check that `Retry-After` was honoured to the millisecond.
- **Which failures to retry.** A 429 or a 5xx can succeed if you wait; a 400 or 401 will fail the same way every time. Retrying the second kind only adds delay and hides the real error.
- **Jitter.** Exponential backoff alone makes every rate-limited client retry at the same moment. A random factor in each wait spreads them out.
- **A SecretStr is not enough on its own.** It keeps the key out of reprs, but an API's error message can echo the key back, and that message ends up in exceptions and logs. The embedder removes the key from every failure message before it uses it.
- **Two providers, one template.** OpenAI and Azure differ only in the URL and the header the key goes in. A generic base class does the batching, retries and checks, and each subclass implements those two abstract methods (the Template Method pattern).
- **Identity is the model, not the deployment.** An Azure deployment's name is arbitrary, so the identity names the model it serves. Both providers report "openai", because the same model gives the same vectors wherever it runs.

## 11: Postgres StateStore (drafted by Claude; rewrite it in your own words)

- **A contract suite pays off on the second backend.** `StateStoreContract` was written against SQLite; the Postgres store had to pass it unchanged, so "same behaviour as SQLite" became a test run, not a claim.
- **Isolation is a fixture's job.** Every contract check writes the same keys, so each test gets its own tables through a random `prefix`, against one container shared by the whole session (`tests/conftest.py`).
- **Selection in YAML only.** Adding a backend was one `register("postgres", …)` line in the composition root: the Pipeline never learns which StateStore it has.
- **Ordering needs a column, not a clock.** Events come back in insertion order through an identity `seq` column, as SQLite's `AUTOINCREMENT` did; timestamps can tie.
- **Same suite, different database, different text rules.** Postgres `jsonb` and `text` refuse a NUL character; SQLite stores it. An exception message holding one would have stopped a Postgres run only. A contract check now sends one through every StateStore, and events are stored as `json`, which keeps text as written.
- **DDL races too.** Two processes opening a new store at once can collide in `CREATE TABLE IF NOT EXISTS`; a transaction-scoped advisory lock makes them take turns.

## 10: pgvector Sink (drafted by Claude; rewrite it in your own words)

- **Data a stage needs has to travel with what it receives.** A Sink only ever sees Chunks, so filtering by country meant putting the country on the Chunk. The Pipeline stamps a typed `FilterFields` on each one after chunking, so no chunker had to change (ADR 0010).
- **Enforce an invariant where it cannot be skipped.** The embedder identity rides on every `EmbeddedChunk` and every `search` call. A one-off "bind" call would have worked too, until some caller forgot it.
- **Two implementations keep a contract honest.** The new contract checks (filters, mismatched embedder) run against `MemorySink` and `PgVectorSink`. A sabotaged Sink that filters only after taking `k` proves the "filter before k" check can fail.
- **Approximate indexes and filters interact.** An HNSW index finds the nearest vectors and then filters them, so a narrow filter can return fewer than `k` hits. pgvector 0.8's `hnsw.iterative_scan` keeps walking the graph until enough rows pass the filter.
- **The event loop is part of a driver's contract.** psycopg's async mode cannot run on Windows' default (Proactor) loop, and a library cannot choose its caller's loop. A blocking connection in worker threads, as the SQLite store already does, works on any loop, and the Protocol stays async.
- **Schema follows the data.** The `vector(n)` column is created at the first write, when the embedder's dimensions are known, so the YAML never repeats them.

## 09: Sentence-transformers embedder (drafted by Claude; rewrite it in your own words)

- **An optional dependency, the same way twice.** Like PyMuPDF, sentence-transformers is an extra: the module imports it with `importlib` in the constructor, so a config naming it fails at `build_pipeline()` with the install command, and the core never imports it.
- **Constructor vs `open()`.** Loading the model takes seconds and hundreds of megabytes, so it happens in `open()`, in a thread. The cost is that `identity` (its dimensions come from the model) and `count_tokens` only work while the embedder is open, which the Pipeline guarantees.
- **The model's quirks stay inside the adapter.** E5 expects `query: ` and `passage: ` before its inputs. Callers and the Embedder Protocol never see that: `embed_query` and `embed_documents` already say which is which.
- **Counting what the model really sees.** `count_tokens` includes the passage prefix and the special tokens, so a Chunk sized to the model's `max_seq_length` is never truncated (ADR 0008's whole point).
- **Every setting that changes a vector belongs in the identity.** The first version let config override the prefixes. Reviewing it showed that two configs could then share an identity and write incomparable vectors to one index, the thing ADR 0003 forbids. The overrides went: the prefixes now follow from the model name.
- **Batching for the event loop too.** Each batch is its own `asyncio.to_thread` call, so a long Record does not hold the loop for the whole encode.

## 08: PageAwareChunker (drafted by Claude; rewrite it in your own words)

- **The Protocol did not change, but the contract did.** `Chunker.chunk(record, content)` stayed the same. What changed was the `ChunkerContract`'s idea of a correct Position: it used to demand that a Chunk lie in *one* section, which made a page-spanning Chunk impossible by definition. A contract suite encodes assumptions as well as rules, and a new implementation can expose one.
- **Extending a core model compatibly.** Adding `page_end: int | None = None` to `Position` left every existing caller working. Replacing `page` with a range would have been cleaner on paper and would have broken everything at once. The validator (`page_end > page`) keeps one way of writing each range.
- **Two jobs, kept apart.** The chunker (1) cuts a stream of text into windows and (2) maps stream offsets back to sections and pages. Job 1 already existed as the recursive chunker's private `_Cutter`; promoting it to `TokenCutter` let both chunkers share it, rather than importing a private name or copying the algorithm.
- **Non-contiguous offsets.** The contract's sample puts page 2 a thousand characters after page 1 ends. Mapping through the stream (a list of where each section starts, searched with `bisect`) never assumes Record offsets are contiguous.
- **Check that a test can actually fail.** The second contract class only proves the new rule if the sample really produces a page-spanning Chunk at that size, so that was checked by running it, not assumed.
