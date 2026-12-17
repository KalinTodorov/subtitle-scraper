# Architecture

Terms in **bold** are defined in [GLOSSARY.md](../GLOSSARY.md). Decisions are recorded in [adr/](adr/).
How the abstractions map onto LlamaIndex's is in [llamaindex-comparison.md](llamaindex-comparison.md).

## The pipeline

```
            ┌───────────┐  Record (no payload yet)
 Source ───▶│ Connector │──────────────┐
            └───────────┘              │ connector.load(record) → bytes   (lazy payload)
                                       ▼
                                ┌───────────┐  Content: sections with Positions
                                │ Extractor │──────────────┐
                                └───────────┘              ▼
                                                    ┌─────────┐  Chunks: text + Position + RecordKey
                                                    │ Chunker │──────────────┐
                                                    └─────────┘              ▼
                                                                      ┌──────────┐  vectors
                                                                      │ Embedder │─────┐
                                                                      └──────────┘     ▼
                     every Sink: replace(key, chunks), or replace_record(record, chunks)
                                                     ┌──────┐ ┌──────┐
                                                     │ Sink │ │ Sink │ …
                                                     └──────┘ └──────┘
                                                                │ only after all Sinks accepted
                                                                ▼
                                                         ┌────────────┐
                                                         │ StateStore │  RecordState: done
                                                         └────────────┘

 search(query, k, filters, mode) ─▶ the Retriever (a separate path; see Retrieval below) ─▶ ranked SearchHits
 inspect(key) ─▶ StateStore (state + Record) ─▶ Connector.load ─▶ Extractor ─▶ Chunker   (nothing written)
                                             └▶ every Sink that is Inspectable: chunks(key)
 neighbourhood(key) ─▶ first Sink that is Explorable ─▶ Neighbourhood (nodes and links)
```

An **Ingestion Run** (`Pipeline.run()`) brings every Sink in line with every **Source**,
taking each **Record** only as far as it needs to go:

1. **Fingerprint unchanged** → skipped. Before loading a Record's payload the Pipeline asks
   the StateStore what it remembers; a Record that is done with the same **Fingerprint** is
   neither downloaded nor extracted. A Record without a Fingerprint never skips here, so it
   is downloaded and extracted on every run (step 2 still spares the embedding).
2. **Content Hash unchanged** → the payload is loaded and extracted, but if the **Content
   Hash** matches the stored one (a file touched but not edited, say), nothing is chunked or
   embedded. Only the new Fingerprint is stored, so the next run skips at step 1.
3. **Content changed** (or new) → chunked (each Chunk gets a copy of the Record's filter
   fields), embedded, and every Sink's `replace(key, chunks)` swaps all of the Record's
   Chunks for the new ones. Chunks are never patched one by one, so
   no stale or duplicate Chunks survive an edit. The StateStore marks the Record `pending`
   before the first Sink write and `done` after the last. Steps 1 and 2 trust only `done`
   state, so a Record a Sink failed on is written again in full on the next run.
4. **Gone from the Source** → removed. Once a Source's fetch has run to the end, every Record
   of that Source the StateStore knows but the fetch did not yield is removed from every Sink
   (`replace(key, [])`) and then from the StateStore (ADR 0006). A fetch that fails raises
   before this step, so an unreachable Source never empties the Sinks.

Each Connector must name a different Source, or one's removal step would delete the other's
Records; the Pipeline refuses two Connectors with the same `source`, and stops a run if a
Connector yields a Record whose key names another Source.

### Retrieval through a Retriever (tickets 29–32)

Ingestion and retrieval are separate paths. The Pipeline ingests; a **Retriever**
(`libai/retrieval.py`) answers a query. It owns what used to be the Pipeline's search logic,
and the `mode` (`SearchMode`) chooses the path:

```
 search(query, k, filters, mode)
        │
        ▼
 ┌───────────┐  semantic: embed_query(query) → vector
 │ Retriever │──────────────┐
 └───────────┘              ▼
        │             first Sink that is Searchable ─▶ ranked SearchHits
        │             (search(vector, k, filters, embedder=…))
        │
        │  keyword: no Embedder
        ├────────────▶ first Sink that is KeywordSearchable ─▶ ranked SearchHits
        │             (search_text(query, k, filters))
        │
        │  hybrid: both at once, each for its candidates (at least k)
        └────────────▶ semantic list + keyword list
                         ─▶ reciprocal_rank_fusion(lists, rrf_k) ─▶ top k SearchHits

 with a Reranker, any mode gathers N = max(k, rerank_candidates) instead of k:
   top N SearchHits ─▶ reranker.rerank(query, hits, k) ─▶ its top k, with its scores
```

In **semantic** mode the Retriever embeds the query with the configured
**Embedder** and asks the first `Searchable` **Sink** for the nearest **Chunks** among those
the `SearchFilters` keep: any of several Sources, countries, languages or document types, and
a date range. In **keyword** mode it asks the first `KeywordSearchable` Sink for the Chunks
whose words match the query, ranked by BM25 — no Embedder is involved, and a keyword index is
bound to no embedder (ADR 0003 binds vector indexes only). `MemorySink` and `PgVectorSink`
answer both modes from the Chunks they hold: cosine over the vectors, BM25 over the text, so a
project code or a rare name is found even when semantic search ranks it badly. The pgvector
Sink keeps each Chunk's words in a generated `tsvector` column (configuration `simple`) with a
GIN index, and ranks the matches by BM25 in SQL. With no Sink supporting the
requested mode the Retriever raises `SearchUnavailableError`; the server's search page shows
that, or an `EmbedderMismatchError`, on the page instead of failing the request.

In **hybrid** mode the Retriever runs both searches concurrently — semantic for
`semantic_candidates` Chunks, keyword for `keyword_candidates`, each at least `k` — and fuses
the two lists with **Reciprocal Rank Fusion**: a Chunk at 1-based rank `r` in a list earns
`1 / (rrf_k + r)`, summed over the lists that hold it, and the top `k` fused hits are returned
with that sum as their score. Fusion reads ranks only, never raw scores, so a cosine
similarity and a BM25 score need no normalising. A Chunk found by both modes (the same
`RecordKey` and ordinal) appears once and keeps its Position. A larger `rrf_k` flattens the
curve, so agreement between the lists outweighs one list's top rank; 60 is the paper's value.
Without a `mode`, the Retriever's `default_mode` decides: hybrid when a Sink is
`KeywordSearchable`, semantic otherwise, so a Pipeline whose only index is a vector index
searches as before.

`Pipeline.search(query, k, filters, mode)` and `search_sync()` still work exactly as before,
but now delegate: the Pipeline opens its components and hands the query to its Retriever.
`build_pipeline()` builds that Retriever from the same Embedder and Sinks (the batched
Embedder when `concurrency > 1`), reading the optional `retrieval:` section. A Pipeline built
directly, without a Retriever, searches through a default one over its current Embedder and
Sinks. Either way the search logic lives in the Retriever, so retrieval features plug into it
instead of growing the Pipeline. The `retrieval:` section holds the hybrid and reranking
settings — the mode is chosen per search, not in the file — and an unknown key is a
`ConfigError`.

Like the components it uses, the Retriever is an async context manager that opens its Embedder and
Sinks; `search()` assumes they are open (the Pipeline opens its own), and `search_sync()` opens them
for one call.

**Reranking (ticket 32).** Every mode ranks all the Chunks a Sink holds, with vectors or word
counts worked out apart from the query: cheap, but blind to how the query's words relate to a
Chunk's. A `Reranker` (`core/protocols.py`) reads the query and each candidate together — a
cross-encoder, which runs a model once per (query, Chunk) pair — so it is too slow for the
whole index and is given only the top `N = max(k, rerank_candidates)` hits of whichever mode
ran. It returns at most `k` of them, best first, each with its own score; it never adds a Chunk
(`RerankerContract` checks exactly that). Because the Reranker comes after the mode, it works
with semantic, keyword and hybrid alike, and the modes know nothing about it. `search(...,
rerank=False)` skips it for one search, which is how the search playground's rerank checkbox
compares any mode with and without it.

Graph expansion (ADR 0014) sits between the mode and the Reranker. With `expand=True`, the
Retriever asks the first `Expandable` Sink (the Neo4j graph) for the Records related to
those of the top `k` hits: Records sharing a Report, Project, Topic or Indicator, each
shared node weighted 1 / its number of Records. For each of at most `related_records` of
them it runs the same mode again, restricted to that Record by `SearchFilters.records`,
and adds the best Chunk, marked with how it is related (`SearchHit.related`). Reranked,
these compete with the found Chunks; not reranked, they follow the `k`.

**Which searches found a hit (ticket 35).** A `SearchHit` carries `found_by`, the set of
searches whose candidates held its Chunk: `{semantic}`, `{keyword}` or both, never hybrid
(that is the two fused). Sinks leave it empty, since a Sink does not know which mode asked;
the Retriever marks each list it gets back, fusion merges the sets of a Chunk found twice, and
after reranking the Retriever puts each Chunk's set back, since a Reranker returns new hits
and owes nothing beyond the Chunk and its score. Two
implementations: `FakeReranker` (`rerankers/fake.py`, the share of the query's words a Chunk
holds) for tests, and `CrossEncoderReranker` (`rerankers/cross_encoder.py`, sentence-transformers'
`CrossEncoder`, default `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, multilingual).

The Reranker belongs to the Retriever alone, unlike the Embedder and Sinks it shares with the
Pipeline, so the Pipeline opens what its Retriever owns (`Retriever.owned_components()`, the
Reranker) with its own components — an injected Retriever's too, so do not also enter a
Retriever you hand to a Pipeline. That means ingestion opens it, which never reranks; so
`CrossEncoderReranker` loads its model on the first rerank (under a lock, so concurrent first
searches load it once), not on open, and closing releases it. The Embedder loads on open
instead, since every run uses it. Either way a model stays loaded only while its owner is
open: `search_sync()`, or `search()` on a Pipeline not entered, opens and closes the
components for the one call, so each such call loads the models again. Keep the Pipeline (or
Retriever) open across searches, as the server does.

### Inspecting one Record (ticket 23, ADR 0013)

The StateStore keeps each Record with its state (`RecordState.record`): it is written with the
`pending` state, again with the new Fingerprint when the Content Hash matches, and filled in on a
Fingerprint skip if the state was kept before Records were. `Pipeline.record_keys()` lists every
Record the StateStore knows. `Pipeline.inspect(key)` returns a `RecordInspection`: the state and
Record, the Content and Chunks worked out again through the Record's Connector and the configured
Extractor and Chunker (nothing is embedded or written), `content_changed` against the stored
Content Hash, and a `SinkHolding` per Sink with the Chunks it holds, or None if the Sink is not
`Inspectable` or fails to answer (with its `problem`); `in_step(holding)` says whether a Sink
holds exactly today's Chunks. If the Content cannot be worked out (no stored Record, no Connector for its Source,
a stage failing), `problem` says why and the rest is still there. The server's Record inspector
shows it, with each Chunk's start and end marked in the Content by character offset.

### A Record's neighbourhood (ticket 26)

`Pipeline.neighbourhood(key)` asks the first `Explorable` Sink (the Neo4j Sink) what it links
the Record to: a `Neighbourhood` of `GraphNode`s and `GraphLink`s, or None if the graph does not
hold the Record. For a Document that is its Countries, Projects and Report, the Indicators it
mentions, and the other Documents of its Report, linked to that Report; not its Topics, which
would link it to too many others to show. The model is a plain graph (a node has a kind and a
name, a Record node its key and title), so the core names no World Bank field. A Pipeline with
no `Explorable` Sink raises `GraphUnavailableError`. The server's graph view
(`/graph/<source>/<source id>`, linked from the Record inspector) draws it with cytoscape.js.

### Filter fields and the embedder binding (ADR 0010)

A Sink sees only Chunks, so whatever it filters by must be on them. Right after chunking, the
Pipeline gives every Chunk a copy of its Record's `FilterFields` (`country`, `language`,
`document_type`, `date`), read from `Record.metadata` under those keys. A Connector that knows
them puts them there. The Source is already in each Chunk's key.

Every `EmbeddedChunk` also says which embedder made its vector, and `search` is told which
embedder made the query's. A vector index binds itself to the first embedder that writes to
it and raises `EmbedderMismatchError` for any other, on writes and queries alike, because
vectors from different models are not comparable (ADR 0003). A write refused this way makes a
Failed Record; a refused query raises to the caller.

### Events, observers and Failed Records

A run reports what it does as typed, serialisable events (`core/events.py`), each carrying
the run's id and when it happened:

| Event | When |
|---|---|
| `RunStarted` | first, once per run; `retry_of` names the run a retry retries |
| `StageStarted` | a Record entering a `stage` (loading, extraction, chunking, embedding, the Sinks), before its outcome; for the live Run view |
| `RecordSkipped` | step 1 (`reason: fingerprint`) or step 2 (`reason: same_content`) |
| `ChunksIndexed` | step 3 finished: every Sink holds the Record's new Chunks |
| `RecordRemoved` | step 4 finished for one Record |
| `RecordFailed` | a **Failed Record**: the `stage` that failed and the `reason` |
| `RunFinished` | last, once per run; `aborted` says why if the run stopped early |

`run(observers=[...])` sends every event, in order, to each observer: anything with
`async notify(event)` (the `Observer` Protocol). The Pipeline does no counting and no
printing of its own. `RunReport` (`report.py`) is an observer that sums the events up, and
`run()` returns it. The CLI's progress display is another one. Before any observer hears an
event, the StateStore keeps it (`add_event`). So `Pipeline.runs()` can rebuild a `RunReport`
for every past run from its stored events (`RunReport.from_events`), and `Pipeline.events(run_id)`
lists one run's events (ADR 0007). `libai runs` lists the runs, and `libai runs RUN_ID` lists one
run's events.

Whatever a component raises is wrapped in the typed error for its stage, with the original as
`__cause__`: `ConnectorError`, `ExtractionError`, `ChunkingError`, `EmbeddingError` or
`SinkError`, all `StageError`s (`core/errors.py`). When one Record fails, it becomes a Failed
Record and the run goes on with the next. The Record is retried on the next run with no
extra bookkeeping. A new Record has no state. A changed Record still has its old Fingerprint
stored. A Record a Sink failed on stays `pending`. Until a run succeeds with it, a Record that was
ingested before keeps its old Chunks. `run(fail_fast=True)` (`libai ingest
--fail-fast`) instead stops at the first Failed Record and raises its StageError. Two things
always stop a run, because they are not about one Record:

- A fetch that fails raises `ConnectorError`, and that Source's Records are not removed.
- A StateStore that fails raises its own error.

So does an observer that raises. Either way, the run still sends `RunFinished` with `aborted` set,
to each recipient that will take it, and then raises the original error. `libai ingest` exits with
code 1 when any Record failed.

### Retrying Failed Records (ticket 17)

`Pipeline.retry(run_id)` (`libai retry RUN_ID`, an id from `libai runs`) runs again only
the Failed Records of one run. It reads them from that run's `RecordFailed` events (ADR 0007),
so no Record status or extra table is needed. It fetches again from only the Sources those
Records came from, because a Connector can only list its Source, not look up one Record. Of what
the fetch yields, it processes only the Failed Records, through the same steps as `run()`. Its
removal step removes only a Failed Record that the fetch no longer yields. Every other Record,
changed or gone, waits for the next full run. If a Failed Record's Source is no longer
configured, the retry refuses to start rather than retry only some of them.

A retry is an Ingestion Run of its own: it gets its own id and events, and its `RunStarted`
carries `retry_of`. So a Record that still fails can be retried from the retry, and `libai runs`
shows which run each retry retried. Retrying the same run twice is safe. A Record ingested by
the first retry is skipped by its Fingerprint, or else replaced whole in every Sink, so no Sink
ends up holding it twice.

### Runs of some Sources, and narrowed Sources (ticket 27)

`Pipeline.run(connectors=[...])` runs only the Sources it is given, in that order, and leaves
every other Source alone. Each Connector must name a Source of the Pipeline, and a Source only
once, or the run is refused before it starts. A Connector that is one of the Pipeline's own
runs its Source in full, removal included. Any other is a **narrowed** stand-in for its
Source's Connector, built with `build_connector(section)` from the Source's `sources:`
section with some settings changed. Its fetch does not list the whole Source, so the run
removes none of that Source's Records (ADR 0006). The run opens and closes such a Connector
itself. `RunStarted` (and so `RunReport`) carries `sources` (None for a full run) and
`narrowed`.

The server's run history page starts such runs. A checkbox per Source chooses the Sources. A
textarea per Source takes settings to change, as YAML (`country: Kenya`,
`start_date: 2020-01-01`, `max_records: 50`), merged into that Source's section
(`libai_server/starting.py`). So the server knows no Connector type. A setting the Connector
refuses, or a change to `type` or `name`, is shown on the page and nothing starts. The page
never shows a section's values, because their `${VAR}`s are already resolved and may be
secrets. A run with failures has a Retry button, on the history page and in its Run view,
that calls `Pipeline.retry`. Either kind of run executes as a background task in the server
process (`Runner`, one at a time), and its Run view streams it like any other.

### Sources changed while the server runs (ADR 0015)

The server's Sources page adds, changes and removes Sources. Its form is worked out from the
Connector's config model, like the run form's inputs, with one input per setting
(`libai_server/sources.py`). A change is checked by building every Connector it leaves, each
section's `${VAR}`s resolved. It is then handed to the open Pipeline with
`Pipeline.replace_connectors()`, which opens the new Connectors before it closes the dropped
ones, keeps the unchanged ones open, and refuses while an Ingestion Run is going on. Only
then is it written back to `libai.yaml` with ruamel.yaml. The file keeps its comments, and
each section is kept as it was written, `${VAR}`s and all. A Source cannot be renamed, since
its Records carry its name. A Source removed keeps its Records in the Sinks, and no run
fetches or removes them any more.

### Concurrency: Records at once, embedding in batches (ticket 16)

`concurrency: N` at the top of the YAML (default 1) lets a run process up to N Records at
once. `Pipeline._process_all` takes a slot of an `asyncio.Semaphore(N)` before it asks the
Connector for the next Record, and processes each Record as a task of an `asyncio.TaskGroup`.
So a fast Source never runs ahead of the slow stages, and with one slot a run does exactly
what it did before ticket 16. Removals (step 4) start only once every Record of the Source is
done, and they still go one by one.

What stays the same at any N:

- **The results.** Each Record goes through the same `_process` with the same checks. Only
  the order of the Records' events changes, and so the order in which equally scored Chunks
  come back from the memory Sink.
- **One order of events for everyone.** `_Run.emit` holds a lock while it hands an event to
  every recipient, so the StateStore, the RunReport and each observer hear the same order.
  The delivery is shielded from cancellation, and an aborted run's `RunFinished` waits for it:
  every recipient hears an event, or none does.
- **A Record yielded twice.** The second copy waits for the first, so the last copy is the one
  that stays, as it would be one at a time.
- **Errors.** A Failed Record still does not stop the others. With `fail_fast`, or when a
  fetch fails, the Records still in progress are cancelled, and the run raises the first
  error itself, not the `ExceptionGroup` a TaskGroup makes. A cancelled Record keeps the state
  it had reached, and a `pending` one is written again in full on the next run.

Above 1, `build_pipeline()` wraps the Embedder in a `BatchingEmbedder`
(`embedders/batching.py`, the Decorator pattern). Concurrent `embed_documents` calls are
gathered: whatever texts are waiting go to the real embedder in one call, and each caller
gets back its own vectors. Calls to the real embedder never overlap. Requests that arrive
during one call go together in the next. If a combined call fails, each request is sent on
its own, so a refused text fails only its own Record, with the error it would have had
unbatched. That costs at most one call more than no batching: the failed one. Closing the
embedder while requests wait fails them with `EmbeddingError`, so their Records become Failed
Records. The chunker still counts tokens with the unwrapped Embedder. The `BatchingEmbedder`
passes the `EmbedderContract` like any other Embedder.

The components already took concurrent callers: the StateStores and the pgvector Sink take
one call at a time (a lock around their connection), PDFium and PyMuPDF run under a lock,
and `PacedHttpClient` spaces out request starts but lets downloads overlap. Chunking and
the fake embedder run on the event loop, so they never overlap with each other.

### Retrieval evaluation (ticket 20)

`libai.evaluation` scores any search, a function from a query and `k` to `SearchHit`s
(`Pipeline.search`, say), against `LabelledQuestion`s. A label names the Record that answers
the question and one or more evidence quotes from its Content, never a Chunk. A hit is relevant
when its Chunk comes from that Record and holds a quote (`is_evidence`, ignoring case, with every
run of whitespace as one space), so one labelled set scores the Sinks built with any chunker.
`evaluate(search, questions, ks)` returns an `Evaluation`: recall@k, MRR, Record-level recall (the right Record
by any Chunk), each question's ranks, and each search's time (`clock`, `time.perf_counter` by
default). A question's optional `kind` lets `Evaluation.of_kind` score exact-term questions apart
from paraphrases (ticket 34).

`benchmarks/retrieval.py` builds a Pipeline from a YAML file with no chunker, ingests the same
Records once per chunker into a fresh memory Sink (downloading each payload once), and evaluates
each Sink's search once per retrieval mode the YAML lists (a `SearchMode`, with or without the
Reranker of the YAML's `retrieval:` section). Modes without reranking search through a Retriever
built over the Pipeline's own open components, with its fusion settings and no Reranker. One
untimed search per mode loads models before the timing starts. It also reports how many questions
are reachable at all: whether some Chunk holds the evidence whole. The results and what they taught are in [learning-log.md](learning-log.md).

## The server (`libai_server`, ADR 0005)

`libai-server` builds the Pipeline from `libai.yaml` with `build_pipeline`, builds the Answerer
from the same file's `answerer:` section, and serves `create_app(pipeline, answerer,
config=...)`: a FastAPI app rendering Jinja templates, with HTMX for the forms and Server-Sent
Events for live runs. The app keeps the Pipeline open while it serves. Every page is built from
the library's public API, and each one stands for a part of it:

| Page | Route | Uses |
|---|---|---|
| Run history; start runs, retry | `/`, `POST /runs`, `POST /runs/{id}/retry` | `runs()`, `run(connectors=...)`, `build_connector`, `retry()` |
| Run view, live or replayed | `/runs/{id}`, `/runs/{id}/events` (SSE) | `events(run_id)`; a live run's events reach a `LiveRun` observer |
| Records and the Record inspector | `/records`, `/records/{source}/{source id}` | `record_keys()`, `inspect()` |
| Graph view | `/graph/{source}/{source id}` | `neighbourhood()` |
| Search playground | `/search` | `search(query, k, filters)` |
| Answer view | `/answer` | `search()`, then the Answerer |

A run started from the UI is launched by the `Runner` (`live.py`) as a background task, one at a
time. Its only observer is a `LiveRun`, which keeps the run's events in memory and wakes whoever
follows them, so any number of pages can follow from wherever they joined. `RunView` (`view.py`)
folds events into one row per Record with the stage it reached. The Run view renders the events
so far; the SSE stream sends each later event as an HTML fragment with its place in the run as
its id, so a browser that reconnects resumes where it left off. A run that is not live is replayed
from the StateStore's events through the same `RunView`, so a past run looks like a live one.

The `Answerer` (`answering.py`) numbers the hits, asks a `Provider` (a Protocol:
`OpenRouterProvider` in `openrouter.py` is the only one) to answer from them citing `[1]`, `[2]`,
and links a citation only when its number names a Chunk that was sent. Without an
`OPENROUTER_API_KEY` there is no Answerer, and every other page works.

An error that is about the request is shown on its page, and the server goes on:
`SearchUnavailableError`, `EmbedderMismatchError`, `GraphUnavailableError`, `AnswerError`, a
refused run request (`RunRequestError`), a run already going (`RunInProgress`) or a run that
ended before its first event (`RunNotStarted`).

## Packages and the dependency rule

```
libai/
  core/         models + Protocols + optional BaseComponent      ← depends on nothing in libai
  connectors/   extractors/   chunkers/   embedders/   sinks/   state/   rerankers/
                concrete components                              ← depend on core (and http, for those that use it)
  pipeline.py   ingestion orchestration; search delegates        ← depends on core, report (RunReport) and retrieval
  retrieval.py  the Retriever: query → ranked SearchHits         ← depends on core only
  report.py     RunReport: an observer summing up a run          ← depends on core only
  http.py       PacedHttpClient: paced, retried GETs              ← depends on core only; shared by the World Bank components
  mentions.py   IndicatorNameMatcher: a MentionFinder             ← depends on core only; handed to a graph Sink
  evaluation.py recall@k and MRR of a search over labelled questions ← depends on core only
  config.py     composition root: YAML → wired Pipeline          ← the only module naming concrete classes
  cli.py        `libai ingest` / `retry` / `runs` / `search`   ← uses the public API
  testing/      contract test suites, one per Protocol           ← depends on core (and pytest)
libai_server/   web UI: run history, starting and retrying runs, a live Run view over SSE,
                Sources added and changed (written back to libai.yaml), the Record inspector, the graph view, search, answers ← uses only what `libai` exports (ADR 0005)
benchmarks/     scripts, not packaged: chunkers and retrieval modes compared by retrieval, concurrency timed
```

**The dependency rule:** dependencies point inward, towards `core`. `core` imports nothing
else from `libai`. `libai_server` sits outside the library: it imports only the `libai`
package itself (its public API), and `libai` never imports it. Import-linter contracts in
`pyproject.toml` enforce these rules (`uv run lint-imports`), so they fail the build
instead of relying on review.

Why it matters: `core` is the vocabulary every component shares. If it imported a concrete
component, every component would transitively depend on every other one, and swapping an
implementation would mean editing the core.

## How the pieces fit

### Models (`core/models.py`)

Frozen Pydantic models. A stage receives values and returns new ones; it cannot mutate what
an earlier stage produced.

| Model | Role |
|---|---|
| `RecordKey` | `source` + `source_id`: identifies a Record across runs. |
| `Record` | One item from a Source: key, `content_ref`, MIME type, optional **Fingerprint**, the Source's own metadata, provenance. Its payload is **lazy**: the Record only points at it, and `Connector.load()` fetches the bytes when the Pipeline needs them. This lets the Pipeline skip an unchanged Record before downloading anything. |
| `Content` / `Section` / `Position` | Extraction output: ordered sections, each with a **Position** (character offsets, page or row; a Chunk that runs across pages adds `page_end`, its last page). `Content.content_hash()` gives the **Content Hash**. |
| `Chunk` | A retrieval-sized piece of text, with its `RecordKey`, ordinal and Position, so every search hit traces back to where it came from. |
| `FilterFields`, `SearchFilters` | What a Chunk can be filtered by, copied from its Record; what a search keeps (ADR 0010). |
| `SearchMode` | How the Retriever ranks: `semantic` (nearest vectors), `keyword` (the query's exact words, BM25) or `hybrid` (both, fused by rank with RRF; the default when a Sink is KeywordSearchable). |
| `EmbeddedChunk`, `SearchHit`, `EmbedderIdentity`, `RecordState` | Vectors on their way to Sinks, with the identity of the embedder that made them; search results; what produced a vector (ADR 0003); and what the StateStore remembers (ADR 0004). |

### Protocols (`core/protocols.py`)

One `typing.Protocol` per stage. They are structural: any class with the right async methods
qualifies, without inheriting from anything. Every method is `async` (ADR 0001); the
Pipeline offers `run_sync()`, `retry_sync()`, `runs_sync()`, `events_sync()`, `record_keys_sync()`, `inspect_sync()`, `neighbourhood_sync()` and `search_sync()` for callers without an event loop.

| Protocol | Role | Skeleton implementation |
|---|---|---|
| `Connector` | `source` names its Source; `fetch()` yields that Source's Records; `load(record)` returns a payload's bytes. | `FileConnector`: one Record per file, source id = relative path, Fingerprint = modification time + size; the optional `DocumentsReportsConnector`: one Record per World Bank Document, paged from the v3 search API newest first, source id = catalog id, Fingerprint = `lupdate`, metadata with the filter fields, the Report's number, the `txt_url` of its text file and a `DocumentSchema` as `schema_metadata` (ADR 0002); its PDF is downloaded only in `load()`, following redirects, with requests paced `min_interval` apart and rate limits retried; the optional `WdiIndicatorConnector`: one Record per indicator of an Indicators API database (WDI by default), paged by code, source id = indicator code, Fingerprint = a hash of its entry (the API dates none), MIME type `text/x-wdi-indicator`, metadata with `language` (the one filter field it knows), `indicator` (its code, for the graph), `name`, `unit`, `topics`, `definition`, `source_organization`, `database`, `url` and a `TimeseriesSchema` as `schema_metadata`; `load()` writes the text from that metadata, with no request |
| `Extractor` | `extract(record, payload)` → Content. | `TextExtractor`: one section spanning the decoded text; `PdfExtractor` (pypdfium2) and the optional `PyMuPdfExtractor`: one section per page, with its page in its Position; `ExtractorRouter`: hands each Record to an extractor chosen by MIME type; `FallbackExtractor`: tries a `primary` extractor and, when it raises or finds no text, a `secondary`; the optional `TxtUrlExtractor`: ignores the payload and downloads the catalog's own text of a Document (`metadata["txt_url"]`), one section with offsets and no page |
| `Chunker` | `chunk(record, content)` → Chunks. | `FixedSizeChunker`: character windows with overlap; `RecursiveTokenChunker`: at most `max_tokens` tokens, cut at paragraphs, then lines, sentences, words; `WholeRecordChunker`: one Chunk per section, so a short Record is one Chunk; `PageAwareChunker`: cuts a PDF's pages as one stream like the `RecursiveTokenChunker`, so a Chunk may cross a page break and records `page`–`page_end` (ADR 0009); `ChunkerRouter`: hands each Record to a chunker chosen by MIME type |
| `Embedder` | `identity`, `embed_documents(texts)`, `embed_query(text)`. | `FakeEmbedder`: hashed bag-of-words, deterministic; the optional `SentenceTransformerEmbedder`: a local model (multilingual-e5-small by default) that adds E5's query/passage prefixes itself and embeds in batches of `batch_size`. It loads the model in `open()`, so its `identity` and `count_tokens` work only while it is open; the optional `OpenAIEmbedder` and `AzureOpenAIEmbedder`: the embeddings API over httpx, `batch_size` texts per request, retrying rate limits and 5xx with backoff (or the API's `Retry-After`); the API key is a `SecretStr`, redacted from errors and logs. Not `Tokenizer`s |
| `Tokenizer` | `count_tokens(text)`: an Embedder that can count its own tokens, so token chunkers size Chunks to fit its model. Synchronous, unlike the stage methods: it is CPU-bound and called many times per Record (ADR 0008). | `FakeEmbedder` (one token per word); `SentenceTransformerEmbedder` (the model's own tokens, prefix and special tokens included) |
| `Sink` | `replace(key, chunks)`: idempotent "replace everything for this Record". | `MemorySink`; the optional `PgVectorSink`: one Postgres row per Chunk, its filter fields in columns beside a pgvector `vector`; the optional `Neo4jSink`: a graph of Records and their Chunks (no vectors) |
| `RecordAware` | `replace_record(record, chunks)`: a Sink that wants the whole Record, not only its Chunks, because it keeps what the Record's metadata links it to (ADR 0011). The Pipeline writes a Record to it this way; removal is still `replace(key, [])`. | `Neo4jSink`: `(:Chunk)-[:PART_OF]->(:Record)`, and from the Record `ABOUT` each `:Country`, `FROM_PROJECT` each `:Project`, `ON_TOPIC` each `:Topic` and `VOLUME_OF` its `:Report`, read from `Record.metadata` (`countries`, `project_ids`, `topics`, `report_number`). Those nodes are shared, so the Documents of one Report meet at it; one no Record links to any more is deleted. An Indicator's Record (`metadata["indicator"]`) `DESCRIBES` its `:Indicator`, and, given a `MentionFinder`, any Record `MENTIONS` each `:Indicator` its Chunks name (ADR 0012) |
| `Inspectable` | `chunks(key)`: a Sink that can list the Chunks it holds for one Record, in ordinal order, for the Record inspector (ADR 0013). | `MemorySink`; `PgVectorSink`; `Neo4jSink` (filter fields read from the Record node) |
| `Searchable` | `search(vector, k, filters, embedder=…)`: a Sink that can answer vector queries, filtered, from the embedder it is bound to. | `MemorySink`; `PgVectorSink` (filters and ranks in one SQL query, HNSW index with iterative scans) |
| `KeywordSearchable` | `search_text(query, k, filters)`: a Sink that can answer text queries by exact words, filtered, ranked best first; no embedder involved. A query no Chunk matches returns no hits. | `MemorySink`: Okapi BM25 (k1=1.2, b=0.75) over the Chunks it holds, its statistics worked out over the filter-kept candidates; words are `\w+` lowercased, with no stemming, so codes and rare names match as written; `PgVectorSink`: the same BM25 formula in SQL, with Postgres' own word splitting, over a generated `tsvector` column (Postgres' `simple` configuration) with a GIN index |
| `Explorable` | `neighbourhood(key)`: a Sink that can show what one Record links to, for the graph view. | `Neo4jSink` |
| `MentionFinder` | `find(text)` → the codes of the Indicators the text mentions. A graph Sink asks it about each Chunk (ADR 0012). | `IndicatorNameMatcher`: reads the Indicators' names from a Connector (the WDI one) when it opens, then matches each full name or code, ignoring case and line breaks, the longest name winning |
| `Observer` | `notify(event)`: hears every event of a run, in order. | `RunReport`; the CLI's progress display |
| `StateStore` | `get(key)` / `put(state)`, the state carrying the Record as last fetched (ADR 0013); `keys(source)` lists a Source's Records; `delete(key)` forgets one; `add_event(event)`, `runs()` and `events(run_id)` keep each run's events. | `MemoryStateStore`; `SqliteStateStore` keeps state in a file between runs; the optional `PostgresStateStore` keeps the same tables in Postgres, named from a `prefix` |

### BaseComponent (`core/base.py`)

Optional. It stores a typed config (`self.config`) and turns `open()` / `close()` hooks into
an async context manager.

### Resource lifecycle

Components that hold resources (files, connections, clients) are async context managers.
`Pipeline.__aenter__` enters every component that is one, with `open_components()` (an
`AsyncExitStack`; `ExtractorRouter` and `FallbackExtractor` open their extractors the same way), and
`__aexit__` closes them in reverse order, even if the run failed. Every public method (`run()`,
`retry()`, `search()`, `inspect()` and the rest) opens the Pipeline itself when the caller has not. `MemorySink` uses this to load its JSON
snapshot on open and write it on close, `SqliteStateStore` to open its database, and
`PgVectorSink`, `PostgresStateStore` and `Neo4jSink` to connect. The SQLite and Postgres components use a blocking driver from worker threads,
one call at a time: psycopg's async mode cannot run on Windows' default event loop. The Neo4j driver is async on
any event loop, so `Neo4jSink` calls it directly, one session per write.

### Configuration: the composition root (`config.py`)

A YAML file has one section per stage, and each section's `type:` names a registered
component:

```yaml
sources: [{type: files, name: local-docs, path: ./docs}]
extractor: {type: router, routes: {text/plain: {type: text}, application/pdf: {type: pdf}}}
chunker: {type: router, routes: {text/csv: {type: whole}}, default: {type: recursive, max_tokens: 200}}
embedder: {type: fake}
sinks: [{type: memory, path: .libai/index.json}]
state: {type: sqlite, path: .libai/state.db}   # or {type: postgres, dsn: "${PG_DSN}"}
# retrieval: {semantic_candidates: 20, keyword_candidates: 20, rrf_k: 60}   # optional: hybrid search
#   (add rerank_candidates: 20, reranker: {type: cross_encoder} to rerank)
```

The StateStore and the Sinks must persist together. If the state survives a run but a Sink
does not (a `memory` Sink with no `path`, say), the next run skips Records that Sink no
longer holds.

`build_pipeline()` looks up each `type` in that stage's `Registry`, validates the rest of the
section against the component's typed config model (unknown keys are errors), and passes the
config object to the component's constructor (for chunkers, to a factory that also takes the
Embedder; see below). This is the only place that names concrete
classes, so adding a component means writing the class and registering it here once.

The `router` extractor's `routes` map a MIME type, or `type/*` for any subtype, to an
extractor section of its own. A Record whose MIME type no route takes raises
`ExtractionError`, so it becomes a Failed Record and the run goes on. The Pipeline opens only
the router, so the router opens and closes the extractors it routes to.

Chunk sizes are in characters for `fixed` and in tokens for `recursive`, `whole` and `page_aware`. A token
chunker counts with the configured Embedder's tokenizer, so Chunks always fit the model that
embeds them. `build_pipeline()` builds the Embedder first and hands it to the chunker; an
Embedder that is not a `Tokenizer` is a `ConfigError` for a token chunker. The `router`
chunker takes `routes` like the `router` extractor, plus an optional `default` for any other
MIME type; without one, an unrouted Record raises `ChunkingError` and becomes a Failed Record.
Both routers share `MimeRoutes` and `Composite` (`core/routing.py`), and implement the same
Protocol as what they route to (the Composite pattern).

The `fallback` extractor takes a `primary` and a `secondary` extractor section. It is a
Composite too: a fallback is composed in config, never an `if` in the Pipeline. For World
Bank Documents, `{type: fallback, primary: {type: pdf}, secondary: {type: txturl}}` reads
the catalog's text file when a PDF is damaged or scanned. That Content has no page
Positions. When both fail, the `ExtractionError` gives both reasons.

The `neo4j` Sink takes an optional `mentions` section, built from its own `Registry` of
`MentionFinder`s: `{type: indicator_names, indicators: {type: wdi}}` gives the Sink an
`IndicatorNameMatcher` that reads the Indicators' names from a WDI Connector of its own.

An optional `retrieval:` section configures the Retriever. `build_pipeline()` validates it
against `RetrievalConfig` — `semantic_candidates` and `keyword_candidates` (positive, default
20: how many Chunks hybrid search asks each mode for, at least `k`) and `rrf_k` (non-negative,
default 60: the fusion constant) — and builds the Retriever from the same Embedder and Sinks
the Pipeline gets; leaving the section out keeps the defaults. It may also hold a `reranker`
section, built from its own `Registry` of Rerankers (`fake`, `cross_encoder`) like the `neo4j`
Sink's `mentions`, and `rerank_candidates` (positive, default 20: how many Chunks the Reranker
re-scores, at least `k`); without a `reranker`, search does not rerank. The mode is chosen
per search (`search(..., mode=SearchMode.HYBRID)`, `libai search --mode hybrid`), not in the
file. An unknown key is a `ConfigError`, so a typo is caught rather than ignored.

An `answerer:` section configures the server's Answerer. `PipelineConfig` keeps it so that one
file configures both, but the library never reads it: `libai_server/config.py` builds it (ADR 0005).

**Secrets** are never written in YAML. A value such as `${API_KEY}` is replaced from the
environment, or else from `.env` (read with pydantic-settings). A missing variable is a
`ConfigError` that names it.

## Adding a component

1. Write a typed config model (subclass `ComponentConfig`) and a class with the methods of
   the stage's Protocol whose constructor takes that config. Optionally inherit
   `BaseComponent[YourConfig]`.
   A component that needs an optional extra (`PyMuPdfExtractor`, say) imports it in its
   constructor, so a missing extra is a `ConfigError` when the Pipeline is built. An extra
   that ships type hints may instead be imported at the top of the module inside
   `try`/`except ImportError`, keeping its types for mypy, as long as the constructor raises
   the ImportError (`PgVectorSink`).
2. Register both in `config.py`, for example `SINKS.register("pgvector", PgVectorSinkConfig, PgVectorSink)`.
   Chunkers are the exception: they are built in two steps, so a token chunker can count with
   the Embedder's tokenizer. A chunker registers a function from its config to a
   `ChunkerFactory` (a function from the Embedder to the chunker):
   `CHUNKERS.register("mine", MyConfig, lambda config: lambda embedder: MyChunker(config))`,
   or, for one whose constructor takes `(config, tokenizer)`,
   `CHUNKERS.register("mine", MyConfig, _token_chunker("mine", MyChunker))`.
3. Use it in YAML by its `type:` name.
4. Prove it with the stage's **contract suite** (below).

### Contract suites (`libai.testing`)

Every Protocol has a contract: a pytest class of checks that any implementation must pass,
so a consistent interface is enforced rather than hoped for. To run one, subclass it in your
tests and override the fixture that builds the component under test:

```python
import pytest
from libai.core import Sink
from libai.testing import SinkContract


class TestPgVectorSink(SinkContract):
    @pytest.fixture
    def sink(self, dimensions: int) -> Sink:
        return PgVectorSink(PgVectorSinkConfig(dsn=..., table=f"chunks_{uuid4().hex[:12]}"))
```

`pytest tests/test_my_sink.py` then runs every check against it. The contract classes do not
start with `Test`, so pytest collects them only through a subclass. Fixtures return the
component **unopened**; each check opens it with `async with` if it is an async context
manager (as the Pipeline does) and closes it afterwards. Checks run their async body with
`asyncio.run`, so the suites need pytest (`pip install libai[testing]`) and no async plugin.

| Contract | Override | What it checks |
|---|---|---|
| `ConnectorContract` | `connector` (a Source with at least one Record) | Records have non-empty, unique keys and carry the Connector's `source`; Fingerprints are stable across two fetches; every Record loads as bytes; it closes after a partial fetch and opens again cleanly |
| `ExtractorContract` | `extractor`, `payload` (sample bytes); optionally `record` | the payload gives non-blank Content; the same payload gives the same Content Hash; section offsets span exactly their text; sections are in order without overlap |
| `ChunkerContract` | `chunker`, `max_chunk_size`; optionally `record`, `content` | every Chunk carries its Record's key and ordinals 0..n-1; each Chunk's Position lies in one section whose text at those offsets is the Chunk's text, or spans several sections and is their parts joined by `\n`, from `page` to `page_end` (ADR 0009); no empty Chunks; no Chunk over `max_chunk_size`, as `chunk_size(text)` measures it (characters by default; a token chunker's test overrides it to count tokens, and `size_unit` to say so); blank Content gives none |
| `EmbedderContract` | `embedder`; optionally `tolerance` | vectors have `identity.dimensions`; a batch gives one vector per text, in order; an empty batch gives none |
| `SinkContract` | `sink`; optionally `dimensions`, `holds_vectors` | replacing a Record twice leaves one copy of its Chunks; replacing with fewer (or no) Chunks removes the rest; other Records are untouched; a write from another embedder is refused (unless `holds_vectors = False`: a Sink with no vectors is bound to no embedder); if `RecordAware`, `replace_record` replaces the same way; if `Inspectable`, `chunks(key)` gives back exactly what was written, filter fields included, and nothing once removed; if `Explorable`, a Record's neighbourhood holds it as a node once written and is None before and once removed; if `Searchable`, search returns at most `k` hits, best first, keeps only what the filters allow (before taking `k`), and refuses a query from another embedder |
| `KeywordSearchableContract` | `sink` (a Sink that is also KeywordSearchable); optionally `dimensions` | an exact term ranks its Chunk first, case-insensitively, hits best first; at most `k` hits; only what the filters allow, before taking `k`; a query no Chunk matches (or a blank one) returns no hits; a rare word outweighs a common one (IDF); a short Chunk beats a long one holding the word once (length normalisation) |
| `RerankerContract` | `reranker` | every hit returned holds a Chunk it was given, unchanged, none twice; `min(k, len(hits))` hits; the Chunk that answers the query comes first, whatever its retrieval rank, and hits are best first; no hits give none |
| `StateStoreContract` | `state_store` | put then get round-trips, with the Record and its metadata; an unknown Record has no state; a later put wins; the same source id in two Sources stays apart; `keys` lists one Source's Records only; a deleted Record is gone and deleting an unknown one is no error; events come back per run in the order added, with every field and any character; runs are listed oldest first |

A few rules the checks assume:

- **Fingerprints.** A Connector whose Records carry no Fingerprint (`None`) passes the
  stability check trivially; it opts out of skipping unchanged Records.
- **Closing.** The Connector check can only see what the Protocol exposes: that a component
  stops mid-fetch, closes and opens again. Leaked handles need an implementation's own tests.
- **Offsets** are character offsets into the whole Record, not into a page, so sections and
  Chunks from different pages never overlap.
- **Isolation.** Every check writes the same keys, so a fixture for a persistent component
  (a database Sink or StateStore) must hand each check an empty one.

`SinkContract` reads back what a Sink holds through `Searchable.search`. A Sink that cannot
search (a graph Sink, say) overrides `stored_chunks()` instead, and the search checks are
skipped for it.

The built-in implementations run their suites in `tests/test_component_contracts.py`.
`tests/test_contracts_catch_violations.py` shows each check can fail: it calls the check
directly with a small implementation that breaks exactly that rule.
