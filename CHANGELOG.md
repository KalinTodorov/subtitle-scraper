# Changelog

All notable changes to LibAI are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0.0, a minor version
may break the public API; a patch version never does.

To release: move the Unreleased entries under a new `## [X.Y.Z] - YYYY-MM-DD` heading, set
the same version with `uv version X.Y.Z`, commit, then tag `vX.Y.Z` and push the tag.
`.github/workflows/release.yml` checks that the three agree, then publishes to TestPyPI.

## [Unreleased]

### Added

- A `StageStarted` event: a Record entering each stage, before its outcome. It is kept in
  the StateStore like every other event.
- The pipeline events, `RecordKey`, `Stage`, `SkipReason` and `Observer` are exported
  from `libai` itself.
- `libai_server` (the `server` extra, `libai-server -c libai.yaml`): run history with each
  run's Failed Records, and a Run view that follows a run started from it live over SSE.
- The StateStore keeps each Record (`RecordState.record`), metadata and all. The SQLite and
  Postgres stores add the column to an existing table when they open (ADR 0013).
- `Pipeline.record_keys()` and `Pipeline.inspect(key)`: a Record's state, its Content and
  Chunks worked out again from its Source, whether that Content changed since it was
  ingested, and what each Sink holds for it.
- An optional `Inspectable` Sink Protocol (`chunks(key)`), implemented by the memory,
  pgvector and Neo4j Sinks and checked by `SinkContract`.
- The Record inspector in `libai_server`: `/records` and one page per Record.
- The search playground in `libai_server` (`/search`): ranked Chunks with their score,
  Position and filter fields, narrowed by country, language and document type, each linked
  to its Record in the inspector.
- `SearchFilters`, `SearchHit` and `EmbedderMismatchError` are exported from `libai`.
- The answer view in `libai_server` (`/answer`): an LLM answer from the Chunks a search
  finds, with numbered citations that link to each Chunk, its Position and its Record. An
  `Answerer` asks a `Provider`; OpenRouter is the default, with a free model, and its key
  comes only from `OPENROUTER_API_KEY`. A rate-limited or failed request says so on the page.
- The answer page picks its model from those `models:` lists under `answerer:`; by default
  `openrouter/free` (OpenRouter's router to a free model with room, replacing a `:free`
  model that stopped being free) and `deepseek/deepseek-v4-flash`. `Provider.complete`
  takes an optional `model`, and `Answerer` the models it offers.
- An optional `answerer:` section in the config, which the library keeps for the server
  and never reads.
- `Pipeline.neighbourhood(key)`: what the graph links a Record to, as a `Neighbourhood` of
  `GraphNode`s and `GraphLink`s (exported from `libai`), from an optional `Explorable` Sink
  Protocol that the Neo4j Sink implements and `SinkContract` checks. A Pipeline with no
  graph raises `GraphUnavailableError`.
- The graph view in `libai_server` (`/graph/...`, linked from each Record's page): a
  Document's Countries, Projects and Report, the Indicators it mentions and the other
  Documents of its Report, drawn with cytoscape.js; each Record in it opens in the inspector.
- `Pipeline.run(connectors=[...])`: a run of only some Sources. A Connector other than the
  Pipeline's own stands in, narrowed, for its Source's, and the run removes none of that
  Source's Records. `RunStarted` and `RunReport` say which Sources a run fetched
  (`sources`) and which it narrowed (`narrowed`). `build_connector(section)`, `Connector`
  and `PipelineConfig` are exported from `libai`.
- In `libai_server`, starting a run chooses its Sources and narrows any of them with
  settings written as YAML, and a run's Failed Records can be retried from its row in the
  run history or from its Run view.
- A `Retriever` (`libai.retrieval`, exported from `libai`): turns a query into ranked
  `SearchHit`s with the configured Embedder and the first Searchable Sink, separate from the
  ingestion Pipeline. `build_pipeline()` builds one from an optional `retrieval:` config
  section, empty today; leaving the section out keeps semantic search.
- Keyword search: an optional `KeywordSearchable` Sink Protocol (`search_text(query, k,
  filters)`), implemented by the memory Sink with BM25 over the Chunks it holds and checked
  by `KeywordSearchableContract`. `SearchMode` (`semantic`, `keyword`) is exported from
  `libai`; `search(..., mode=...)` and `libai search --mode keyword` choose it. Keyword search
  reads only the Chunks' text, needs no embedder, and returns no hits for a query no Chunk
  matches; the default mode stays semantic.
- Hybrid retrieval: `SearchMode.HYBRID` (`libai search --mode hybrid`) runs semantic and
  keyword search and fuses their candidate lists by rank with Reciprocal Rank Fusion
  (`reciprocal_rank_fusion` in `libai.retrieval`), so one query finds both the Chunk that uses
  the exact term and the Chunk that paraphrases it. Raw scores are never compared; a Chunk
  found by both modes appears once, scored by its fused RRF score. The `retrieval:` section
  sets `semantic_candidates`, `keyword_candidates` (each at least `k`) and `rrf_k` (default
  60); `Retriever` takes them as `config=RetrievalConfig(...)` (exported from `libai`).
- The pgvector Sink is KeywordSearchable: Postgres full-text search over a generated
  `tsvector` column (configuration `simple`: lowercased, no stemming, no stop words, for
  Documents in any language) with a GIN index, ranked by BM25 in SQL over the Chunks the
  filters keep. Hybrid search, filters included, runs against one database. A table made
  before this change gains the columns and index when the Sink opens; that first open
  rewrites the table under an exclusive lock.
- Reranking: a `Reranker` Protocol (`rerank(query, hits, k)`, exported from `libai`),
  checked by `RerankerContract`: it returns only hits it was given, at most `k`, best first.
  A deterministic `fake` Reranker (query-word overlap) for tests, and a `cross_encoder`
  Reranker (the `sentence-transformers` extra; default
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, small and multilingual) that reads the query
  and each Chunk together. `retrieval: {reranker: {type: cross_encoder}}` makes every search,
  in every mode, gather `rerank_candidates` Chunks (default 20, at least `k`) and return the
  Reranker's top `k`, scored by it; leaving `reranker` out skips reranking. `Retriever` takes
  one as `reranker=`. The model loads on the first rerank, so ingestion never loads it.

- `libai.evaluation` times each search: `QuestionResult.seconds`, and
  `Evaluation.median_seconds` and `mean_seconds`; `evaluate(..., clock=)` takes the clock.
  `LabelledQuestion.kind` (optional) and `Evaluation.of_kind(kind)` score one kind of
  question apart. `benchmarks/retrieval.py` compares retrieval modes as well as chunkers.
- Each `SearchHit` says which searches found it (`found_by`: semantic, keyword or both),
  through fusion and reranking. A Sink leaves it empty and the Retriever fills it in.
  `search(..., rerank=False)` skips the configured Reranker for one search, and
  `rerank=True` raises `SearchUnavailableError` without one. `Pipeline.active_retriever` is
  the Retriever its search answers through, to ask what a search does by default.
- The search playground's mode switch (semantic, keyword or hybrid) and, apart from it, a
  rerank checkbox: reranking is a step after any mode, not a mode of its own. Each hit
  shows its score, what that score means in the chosen search, and which searches found it.
  The filters apply in every mode, reranked or not.
- Graph expansion (ADR 0014): `search(..., expand=True)` follows a graph Sink from the
  Records of the top hits to Records that share a Report, Project, Topic or Indicator with
  them, and adds the best Chunk of each, by the same mode and filters, before any
  reranking. Each such `SearchHit` says how it is related (`related`: a `RelatedRecord`).
  `libai search --expand`, an "Expand through the graph" checkbox in the search
  playground, and `related_records` (default 5) under `retrieval`.
- An optional `Expandable` Sink Protocol (`related(keys, limit)`), implemented by the
  Neo4j Sink: a shared node weighs 1 / its number of Records; Countries are not followed.
  `Retriever.can_expand` says whether a Sink can.
- `SearchFilters.records`: only the Chunks of these Records. The memory and pgvector Sinks
  honour it, and `SinkContract` checks it.
- A `web` connector (the `web` extra): the pages of any website, crawled breadth first
  from `urls` up to `max_depth` links away, within the start page's site unless
  `same_site: false`, narrowed by `include` and `exclude` patterns and capped at
  `max_records` (default 100). It keeps to robots.txt, paces its requests like the World
  Bank connectors, and takes HTML pages, PDFs and text files (`mime_types`).
- An `html` extractor: a page's text, a paragraph per block, without scripts, styles,
  navigation or footers (`skip`), decoded by the charset the page came with.
- `Pipeline.replace_connectors()`: Sources added, changed or removed while the Pipeline is
  open; refused while an Ingestion Run is going on. `connector_types()` and `resolve_env()`
  are exported from `libai`.
- A Sources page in `libai_server` (`/sources`, ADR 0015): add a Source of any type, change
  its settings or remove it, in a form with one input per setting. Each change goes to the
  running Pipeline and is written back to `libai.yaml`, comments and `${VAR}`s kept. The
  Runs page links each Source card to its form and has an "Add a Source" card.

### Changed

- The `server` extra also installs ruamel.yaml, to write `libai.yaml` with its comments.
- A search without a mode (`search(query)`, `libai search QUERY`, the server's search and
  answer pages) is hybrid when a Sink searches by keyword (the memory and pgvector Sinks
  do), and semantic otherwise (`Retriever.default_mode`). Hybrid hits carry RRF scores
  (around 0.03 at the top with the default constant), not cosine similarities. Pass
  `mode=SearchMode.SEMANTIC` or `--mode semantic` for the old ranking.
- `Pipeline.search()` and `search_sync()` delegate to a Retriever instead of searching
  themselves, so the Pipeline no longer contains search logic and later retrieval features
  plug into the Retriever. `SearchUnavailableError` now lives in `libai.retrieval` (still
  exported from `libai`).
- `Pipeline.search()` on a Pipeline with no Searchable Sink raises `SearchUnavailableError`
  (exported from `libai`) instead of `TypeError`.

## [0.1.0] - 2026-12-15

The first release.

### Added

- The Pipeline: Connector → Extractor → Chunker → Embedder → Sinks, with a StateStore,
  configured from YAML (`build_pipeline`) and run from the `libai` CLI (`ingest`, `retry`,
  `runs`, `search`).
- Contract test suites for every Protocol, in `libai.testing` (the `testing` extra).
- StateStores: SQLite and Postgres. Unchanged Records are skipped by Fingerprint, and by
  Content Hash after extraction. Records gone from a source are removed.
- Pipeline events, observers, a RunReport, and Failed Records that `libai retry` runs again.
- Concurrency per Record, with embedding batched across Records.
- Connectors: files, World Bank Documents & Reports, and World Development Indicators
  (the `worldbank` extra).
- Extractors: text, PDF with page Positions (pypdfium2, or PyMuPDF via the `pymupdf` extra),
  the catalog's text file (`txturl`), a `fallback` between two of them, and a router by
  media type.
- Chunkers: fixed, recursive by tokens, page-aware, whole-Record, and a router.
- Embedders: sentence-transformers (the `sentence-transformers` extra), and OpenAI or
  Azure OpenAI (the `openai` extra).
- Sinks: memory, pgvector with filtered search (the `pgvector` extra), and a Neo4j graph of
  Records, Countries, Projects, Topics, Reports and the Indicators a Record Mentions (the
  `neo4j` extra).
- Retrieval evaluation: recall@k and MRR over a labelled question set (`libai.evaluation`).
