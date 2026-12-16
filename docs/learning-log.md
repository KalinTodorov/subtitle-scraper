# Learning log

What each piece of work taught, in a few lines. Decisions themselves live in `docs/adr/`.

## 30: Keyword search with BM25 (implemented and drafted by Qwen at the learner's request; rewrite it in your own words)

- **A capability beside `Searchable`, not a new kind of Sink.** `KeywordSearchable.search_text(query, k, filters)` takes the query's text and no embedder identity: ADR 0003 binds *vectors* to the model that made them, and words are comparable no matter who embedded them. One Sink can hold both capabilities — the memory Sink now, the pgvector Sink in ticket 33 — so hybrid search later asks one store two ways.
- **Extending the memory Sink beat a BM25-only Sink.** Its snapshot already keeps every Chunk's text, so keyword search works across processes with no second store and no config change; a separate Sink would hold the same Chunks twice and need both configured. The cost: the Sink's name says "memory", not "vector" — which it no longer is only.
- **BM25's parts, chosen plainly.** Okapi with the usual k1=1.2, b=0.75; IDF `ln(1 + (N − df + 0.5)/(df + 0.5))`, always positive, so "score > 0" is exactly "holds a query word" and a query nothing matches returns no hits (unlike cosine, which ranks everything). Words are `\w+` lowercased — the fake embedder's tokenizer — with no stemming (a project code or a rare name must match as written) and no stop-word list (IDF already downweights common words). Query terms count once each.
- **Statistics over the filtered candidates, worked out per query.** The corpus being ranked is what the filters keep, so IDF and average length describe it, not the whole store. Recomputing per query costs one scan — the Sink's cosine search already scans everything — and can never go stale after a `replace`.
- **The mode is a call, not a config.** `SearchMode` (`semantic`, `keyword`) is a parameter of `search()`/`search_sync()` and `libai search --mode`, default semantic, so the CLI and (later) the playground choose per query; the `retrieval:` section stays empty for ticket 31's fusion settings.
- **Two checks make it BM25 rather than word counting.** A fake that scores by how many query words a Chunk holds passes the mechanical checks (exact term first, k, filters before k, no match → no hits) but fails the rare-word check (no IDF) and the short-Chunk check (no length normalisation). Each of the six contract checks is shown to catch its own broken Sink in `tests/test_contracts_catch_violations.py`.
- **The motivating case, made deterministic.** With the hashing bag-of-words embedder, a query mixing a unique code (`P174921`) with words common to five other Chunks ranks the code's Chunk first by BM25 (the code's IDF is high, the common words' low) and not first semantically (the distractors share three query words, the code's Chunk one). The test asserts both, so it shows the gap keyword search fills, not just that keyword search works.

## 23: Record inspector (implemented and drafted by Claude; rewrite it in your own words)

- **A second consumer finds the gaps.** The CLI never needed to show one Record, so the public API had no way to: the StateStore forgot metadata, a Connector can only list its whole Source, and a Sink could only be searched. The server's import contract made each gap a library change (ADR 0013) instead of a workaround.
- **Keep what is small, work out again what is large.** The Record (metadata) is small and costly to fetch again, so the StateStore keeps it. The Content is large and cheap to rebuild with the same components, so the inspector rebuilds it, and the Content Hash says whether what it shows is still what was ingested.
- **An optional Protocol beats a new required method.** `Inspectable` sits beside `Searchable` and `RecordAware`: Sinks that can list their Chunks say so, and a third-party Sink that cannot still works, shown as "cannot tell".
- **Schema changes need a path for old data.** SQLite has no `ADD COLUMN IF NOT EXISTS`, so the store reads `PRAGMA table_info` first; Postgres has it. An old state row gets its Record on the next Fingerprint skip, without loading anything.
- **Offsets into the whole Record pay off.** Because Chunk and section offsets count in the whole Record (not per page), drawing Chunk boundaries, overlaps and page-spanning Chunks included, is a merge of sorted offsets.

## 21: CI and a TestPyPI release (implemented and drafted by Claude; rewrite it in your own words)

- **Split tests by what they need, not by what they test.** Markers already set apart the tests that need Docker (`postgres`, `neo4j`). A third, `model`, marks the ones that download a 470 MB embedding model. The unit job deselects all three and runs on three Python versions in about 20 seconds each; one integration job, with Docker and a cached model, runs the rest once.
- **A transitive dependency can cost more than all the direct ones.** On Linux, PyPI's torch brings several GB of CUDA libraries that CI never uses. uv applies `[tool.uv.sources]` only to direct dependencies, so torch is named in the dev group just to pin it to the CPU index on Linux. Windows and macOS keep PyPI's torch.
- **The release checks agreement, not intent.** A tag `vX.Y.Z` publishes only if `pyproject.toml` says `X.Y.Z` and the changelog has a section for it. Three places hold the version, and the workflow refuses to guess which one is right.
- **Test the artifact, not the checkout.** Tests run against the source tree. The release also installs the built wheel alone in a fresh environment and runs `libai --help`, which catches packaging mistakes (a missing module, a broken entry point) that the tests cannot see.
- **An sdist takes everything by default.** Hatchling's sdist held the issue tracker, benchmarks and design notes until `include` limited it to `src`, `tests`, the README and the changelog.
- **Trusted publishing instead of a token.** TestPyPI trusts this repository's `release.yml` in the `testpypi` environment through OIDC, so no API key is stored in GitHub. It can be configured only once the repository is on GitHub.
- **Reuse the CI workflow rather than copy it.** `release.yml` calls `ci.yml` (`workflow_call`), so a release runs exactly the checks a push does.

## 20: Retrieval evaluation comparing chunkers (implemented and drafted by Claude; rewrite it in your own words)

`benchmarks/retrieval.py benchmarks/retrieval.yaml` indexes 11 Kenya Documents (2 to 72 pages, about 1.1 million characters: briefs, working papers, ICRs, a report and an Economic Update) once per chunker and asks each index the same 26 labelled questions. Embedder: multilingual-e5-small on the CPU. Memory Sink, exact cosine search. December 2026. "Doc@k" is the share of questions whose Document is in the top k by any Chunk; R@k needs the Chunk that holds the answer.

| Chunker | Chunks | Mean chars | Reachable | R@1 | R@3 | R@5 | R@10 | MRR@10 | Doc@1 |
|---|---|---|---|---|---|---|---|---|---|
| recursive, 200 tokens, overlap 30 | 1533 | 692 | 26/26 | 0.50 | 0.65 | **0.77** | 0.88 | 0.597 | 0.88 |
| page_aware, 200, 30 | 1417 | 769 | 26/26 | 0.50 | 0.58 | 0.62 | 0.73 | 0.558 | 0.92 |
| recursive, 400, 50 | 810 | 1260 | 26/26 | 0.46 | **0.69** | 0.73 | **0.92** | **0.613** | **1.00** |
| page_aware, 400, 50 | 670 | 1591 | 26/26 | 0.46 | 0.65 | 0.73 | 0.88 | 0.586 | 0.96 |

What was observed:

- **The PageAwareChunker did not help here, and at 200 tokens it hurt.** It lost the most on the two working papers (questions 10 to 15), where none of the six answers made its top 10. The recursive chunker found five (ranks 1 to 9). `benchmarks/retrieval.py` prints every question's rank per chunker. In those papers a page ends with footnotes. A page-aware window starts wherever the last one ended, so the Chunk with "The business grant of $360…" opens with the previous page's footnote URLs, and the answer comes after them. The recursive chunker starts that Chunk at the top of the page, with the answer first. A page break in a report is often a boundary worth keeping.
- **The case page-aware chunking is built for never came up cleanly.** A sentence broken by a page break seldom lies next to its continuation in the extracted text. Running headers, page numbers, footnotes and photo captions sit between the two halves. In the clean-cooking note, "…sales growth over the pre-COVID / period, despite a newly imposed 14 percent value added tax" has a photo caption and the running title in the middle. Joining pages without removing headers and footers keeps them in the joined text. The noise travels into the Chunk with the sentence.
- **26 questions measure big differences only.** One question is 0.04 of recall. Most of the gaps above are one to three questions, and per-question ranks move both ways between chunkers. The page_aware-200 drop (four questions at R@5, six on two Documents) is the only gap that looks like more than noise. It also has a cause you can read in the Chunks.
- **Finding the Document is easy; finding the passage is not.** Doc@1 is 0.88 to 1.00 while R@1 is about 0.5. The embedder knows which report a question is about, but inside a 70-page report many Chunks are about the same thing. Larger Chunks raise Doc@1 (from 0.88 to 1.00 for the recursive chunker, from 0.92 to 0.96 for page_aware) and lower R@1 slightly: fewer, broader Chunks.
- **Exact figures are where a small embedder struggles.** Misses and low ranks cluster on questions whose answer is a number in running text ("median shortfall amounted to about $9,200", "82% of property owners were eligible for disconnection"), or a phrase far from the question's words. One question ("How did property owners pay for the higher water bills…") is missed by every chunker: its answer says "to counterbalance the increase in payments, property owners increased rental income". This is what keyword and hybrid search should fix, measured in ticket 34.
- **Some questions share words with their answer.** "Will Kenya vaccinate 40 percent…" against "will miss the target of vaccinating 40 percent", and "potato varieties from KALRO and KEPHIS" quoted back almost word for word. Those are easy for any search, and easier still for keyword search. Ticket 34's comparison of retrieval modes should paraphrase them, or count them apart.
- **Label by quote, not by Chunk.** A label names a Document and a short quote from its text, and a hit counts if its Chunk holds the quote. The same labels then score every chunker, and they give a free check: whether *any* Chunk holds the quote whole ("Reachable"). It was 26/26 everywhere. The quotes are short, and 30 to 50 tokens of overlap kept every one whole.
- **Extraction noise shows up as soon as you quote the text.** pypdfium2 turns a soft hyphen into a U+FFFE character inside the word ("voca?tional", with U+FFFE for the ?): 384 times across 10 of the 11 Documents. Two Documents split ligatures ("educati on", "fi rst"). The labels avoid those words, but embeddings and any keyword search see them. Dropping U+FFFE in the PDF extractor is a likely small fix.
- **A labelled set needs a fixed set of Documents.** "Kenya, newest 40" changes as the catalog grows. The connector got an `ids:` filter (`id=a^b` in the API), so the evaluation always reads the same 11 Documents.
- **Windows slows down a background process.** Run in the background, the benchmark took over an hour without finishing. In the foreground, each chunker took about a minute. `--results FILE` lets each chunker run in its own process and still reports them side by side.

## 16: Concurrency per Record, with embedding batched across Records (implemented and drafted by Claude; rewrite it in your own words)

Timings, from `benchmarks/concurrency.py` on this machine (20 logical CPUs, December 2026). Each run starts from empty state, so every Record does the whole job. Opening the components (loading a model, say) is not timed.

| Workload | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 40 live Kenya Documents (PDF downloads, pypdfium2, fake embedder): `benchmarks/documents.yaml` | 189 s | | 115 s | 113 s |
| 300 generated notes, multilingual-e5-small on the CPU: `benchmarks/notes.yaml --notes 300` | 45 s, 300 embedder calls | 59 s, 150 calls | 48 s, 75 calls | 48 s, 38 calls |
| 100 notes, same model, embedding vs `count_tokens` time measured separately | 27.8 s (21.5 embed, 5.6 count) | | 22.9 s (22.5 embed, 7.8 count) | |

What was observed:

- **Concurrency helps where Records wait.** The Documents run spends most of its time downloading PDFs. Four at a time gave 1.6×. Eight did no better, because the rest is serial: `PacedHttpClient` starts one request a second whatever the concurrency (the 40 downloads alone need 40 s), PDFium runs under one lock, and chunking runs on the event loop.
- **It does not help when the CPU is the bottleneck.** Embedding is about 78% of the notes run. Batching cut the embedder calls from 300 to 38, but the model still does the same work, and a larger batch pads every text to its longest one. On a GPU or a paid API, where each call has a fixed cost, fewer and larger calls should pay off. That was not measured. The spread between runs (45 s against 59 s at concurrency 2) is mostly noise from a busy machine. The 100-note run, measured with less else running, gained about 18%, from chunking one Record while another is embedded.
- **Batching only happens when callers wait together.** The fake embedder never yields to the event loop, so in the Documents run every Record's texts went alone (39 calls either way). The `BatchingEmbedder` gathers whatever arrives while the previous call runs. A slow embedder gets bigger batches with no timer or size to tune.
- **Bounded, and in a fixed order.** The semaphore slot is taken before the next Record is fetched, so nothing piles up in memory ahead of the slow stages. A lock in `_Run.emit` makes every observer and the StateStore hear one event order, even though events from different Records now interleave.
- **The same results was a test, and the test found one difference.** Chunks, vectors, counts and Failed Records match at concurrency 1 and 4. Search ties do not: two identical texts score the same and come back in the order they were written. That order depends on which Record finished first.
- **Cost of batching: one Record's error can't stay its own by default.** A provider refusing a combined request fails every text in it. The batcher sends each request again on its own after a failed batch, so only the Record whose text was refused fails, with its own error. The cost is the extra calls for the others.
- **Cancellation is a new way to stop halfway.** One at a time, a Record that failed with `fail_fast` was the only one in progress. Now its siblings are cancelled, and the review found one cancelled while its event was on the way: the StateStore had kept a `ChunksIndexed` that a slower observer never heard. `asyncio.shield` lets the delivery finish, so every recipient hears an event or none does. A test with a slow observer showed the gap before the fix.
- **Two copies of one Record race each other.** A catalog paged while it changes can yield a Record twice. One at a time, the last copy won. Concurrently, a slow first copy could finish last and overwrite the newer one, which a test reproduced. Now a copy waits for the one before it.
- **TaskGroup's ExceptionGroup is the wrong shape for callers.** `fail_fast` had promised to raise the StageError itself. The run unwraps the group and raises the first error, which keeps its own `__cause__`.
- **The components were ready because each had already met threads.** The StateStores and the pgvector Sink lock their connection, the PDF extractors lock their library, and the HTTP client paces itself. None of them needed a change.

## 15: WDI indicator connector (implemented and drafted by Claude; rewrite it in your own words)

What in the Connector interface helped or got in the way:

- **The lazy payload had nothing to be lazy about.** `fetch()` without payloads, then `load()`, pays off when the payload is a large PDF. For an indicator, the list answer already holds everything there is to read, so `load()` only writes text from the Record's metadata and makes no request. The interface still fit, but its two steps did no work here. `content_ref` became a pointer kept for traceability, not something `load()` follows.
- **A Fingerprint can be made when the Source gives none.** The Indicators API dates no indicator. A hash of the whole entry (keys sorted) changes exactly when the entry does, so an unchanged indicator is still skipped. The Content Hash would have saved the embedding anyway, but the Fingerprint skips the step before it.
- **The MIME type was enough for routing.** Ticket 07 kept "routing by Record kind" for later. Giving indicators their own MIME type let the routers that already exist send them to the `whole` chunker. A `kind` field on Record would have changed the core model for something a string the core already has could do.
- **`FilterFields` is shaped like a Document.** Country, document type and date mean nothing for an indicator, so only `language` is set. Filtering by Source (`SearchFilters.sources`) is what tells indicators and Documents apart in search.
- **"No truncation" shows up with real data.** About 1% of WDI definitions run past 400 words (counted on the live API in December 2026). With a tokenizer that counts more tokens than words, those go over a 512-token `max_tokens`, and the `WholeRecordChunker` fails them instead of cutting them short. The Run Report shows them, so it is a choice you can see.
- **The same HTTP client, unchanged.** `PacedHttpClient`, written for the Documents connector and shared with the txturl extractor, gave pacing and retries with no new code. Faking the API at the transport let one connector run against recorded pages in both its own tests and a whole Pipeline built from YAML.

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
