# LibAI

A reusable ingestion library that turns development-data sources (World Bank
reports, indicators, files, databases) into traceable, retrievable Chunks for RAG.

## Quick start

```sh
uv run scripts/start.py   # everything: deps, libai.yaml, Docker if the config needs it, web UI
```

`scripts/start.py` installs the dependencies, creates `libai.yaml` from the example if
there is none, runs `docker compose up -d --wait` when the config uses a pgvector,
postgres or neo4j component, then starts `libai-server` and opens http://127.0.0.1:8000.
`--port`, `--host` and `-c` go on to the server; `--no-browser` keeps the browser closed.

Or step by step:

```sh
uv sync
cp libai.example.yaml libai.yaml
uv run libai ingest     # exits 1 if any Record failed; --fail-fast stops at the first
uv run libai retry RUN_ID  # only that run's Failed Records again; safe to repeat
uv run libai runs       # past Ingestion Runs, oldest first
uv run libai search "travel time to the health post"
uv run libai search --mode keyword "boro harvest"   # exact words (BM25), no embedder
uv run libai search --mode semantic "boro harvest"  # by meaning only
```

## World Bank Documents & Reports

`pip install libai[worldbank]`, then a source such as

```yaml
sources:
  - type: documents_reports
    country: Kenya              # count_exact, as the catalog spells it
    language: English           # lang_exact
    document_type: Policy Research Working Paper   # docty_exact
    start_date: 2020-01-01      # strdate
    max_records: 50             # the newest 50; leave out for all
```

ingests from the [v3 search API](https://search.worldbank.org/api/v3/wds), newest first.
Each Document (one volume in one language) is one Record, keyed by its catalog id, with
its `lupdate` (last update) as the Fingerprint: an unchanged Document is skipped without
downloading its PDF. Its metadata holds the filter fields, the `report_number` shared by
every volume and translation of its Report, and a typed `DocumentSchema` from
[metadataschemas](https://github.com/worldbank/metadata-schemas) as `schema_metadata`
(ADR 0002). Requests are at least `min_interval:` seconds apart (default 1): the catalog
blocks clients that ask too fast. Rate limits and server errors are retried with backoff
(`max_retries:`, `backoff:`), honouring `Retry-After`. Route `application/pdf` to a PDF
extractor. `ids: ["33065804", "33065806"]` takes only the Documents with those catalog ids, a
set that does not move as the catalog grows.

Some PDFs cannot be read: a damaged file, or a scan with no text layer. The catalog
keeps its own text of each Document (`txturl`, in the Record's metadata as `txt_url`),
and a `fallback` extractor turns to it when the PDF extractor raises or finds no text:

```yaml
extractor:
  type: fallback
  primary: {type: pdf}
  secondary: {type: txturl}     # paced and retried like the connector: min_interval, ...
```

The text file has no page breaks, so Content taken from it has no page Positions: its
Chunks say where they are in the text, not on which page.

## World Development Indicators

The same extra brings in the indicators of the
[Indicators API](https://api.worldbank.org/v2/source/2/indicator?format=json):

```yaml
sources:
  - type: wdi
    database: 2                 # the API's source id: 2 is the World Development Indicators
    max_records: 100            # leave out for all (about 1,500)
extractor:
  type: router
  routes:
    text/x-wdi-indicator: {type: text}
chunker:
  type: router
  routes:
    text/x-wdi-indicator: {type: whole, max_tokens: 512}   # one Chunk per indicator
  default: {type: recursive, max_tokens: 200, overlap: 30}
```

Each indicator is one Record keyed by its code (`SP.POP.TOTL`): its metadata, not its data
points. The list the API pages through already holds everything about an indicator, so
`load()` downloads nothing: it writes the name, code, topics, definition and source as
text. The API dates no indicator, so the Fingerprint is a hash of its entry, and an
indicator that a new release leaves alone is skipped. The metadata holds `name`, `unit`, `topics`,
`definition`, `source_organization`, `database`, `url` (its page on data.worldbank.org) and
a typed `TimeseriesSchema` as `schema_metadata`.
Its MIME type, `text/x-wdi-indicator`, lets the routers keep indicators whole while other
text is cut. A few definitions run past 400 words (about 1% of WDI's, on the live API in December 2026); with a model that counts more tokens than
words, those exceed `max_tokens` and become Failed Records rather than being cut short.

## PDF extraction and licensing

PDFs are read with [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (PDFium,
Apache-2.0/BSD), a core dependency: `extractor: {type: pdf}`. An alternative extractor
using [PyMuPDF](https://pymupdf.readthedocs.io/) is an optional extra,
`pip install libai[pymupdf]`, then `{type: pymupdf}`. PyMuPDF is licensed under the
**AGPL-3.0** (or a commercial licence from Artifex): software that ships with it, or offers
it over a network, must be released under the AGPL too. That is why it is never required.

## Local embeddings

`pip install libai[sentence-transformers]`, then `embedder: {type: sentence_transformers}`
embeds on this machine with
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (384
dimensions; a French query finds an English Chunk). The model downloads from the Hugging
Face Hub on first use. `model:` names another one; `batch_size:` sets how many texts go to
it at once. E5's `query: `/`passage: ` prefixes are added for you; other models get none.

## OpenAI or Azure OpenAI embeddings

`pip install libai[openai]`, then
`embedder: {type: openai, api_key: "${OPENAI_API_KEY}"}` with the key in the environment
or `.env` (never in the YAML). The model defaults to `text-embedding-3-small` (1536
dimensions); `dimensions:` asks a text-embedding-3 model for fewer. For an Azure OpenAI
deployment, `type: azure_openai` with `endpoint:`, `deployment:` and `model:` (the model the
deployment serves). Rate-limited requests are retried with backoff (`max_retries:`,
`backoff:`), honouring the API's `Retry-After` (up to a minute). The texts leave this machine. These
embedders cannot count tokens, so they need the character chunker (`type: fixed`).

## Postgres with pgvector

`pip install libai[pgvector]`, `docker compose up -d`, then
`sinks: [{type: pgvector, dsn: "${PG_DSN}"}]` with
`PG_DSN=postgresql://libai:libai@localhost:5432/libai` in `.env`. Chunks are rows of the
`table:` (default `libai_chunks`), with their Record's country, language, document type and
date beside the vector, so `search(query, k, filters=SearchFilters(countries=["Kenya"]))`
filters and ranks in one query. A table holds vectors from one embedder only: writing or
searching with another raises `EmbedderMismatchError` (ADR 0003), so a new model needs a new
`table:`. Needs pgvector 0.8 or later.

The same database can hold the state too (`libai[postgres]` alone is enough for it): `state: {type: postgres, dsn: "${PG_DSN}"}`
keeps what was ingested, and every run's events, in `libai_record_state` and
`libai_run_event` (`prefix:` changes the `libai`). It behaves exactly like `type: sqlite`,
but several machines can share it.

## A Neo4j graph beside the vector index

`pip install libai[neo4j]`, `docker compose up -d`, then add a second Sink:
`sinks: [{type: pgvector, dsn: "${PG_DSN}"}, {type: neo4j, uri: "bolt://localhost:7687", password: "${NEO4J_PASSWORD}"}]`
with `NEO4J_PASSWORD=libai-graph` in `.env`. The graph links each Record to its Chunks, and,
for World Bank Documents, to their Countries, Projects, Topics (the catalog's major themes)
and the Report they are a volume of, so the Documents of one Report meet at its node. Browse
it at http://localhost:7474. A Record is done only once every Sink holds it: if Neo4j is
down, its Records become Failed Records, and `libai retry RUN_ID` writes them to both
(ADR 0004, ADR 0011).

To link Documents to the WDI indicators they mention, give the `neo4j` Sink a `mentions`
section: `mentions: {type: indicator_names, indicators: {type: wdi}}`. When the Sink opens,
it reads every indicator's name from the WDI API; a Record whose text names one (in full,
or by its code) then `MENTIONS` that `:Indicator`, and the indicator's own Record, if the
`wdi` Source is ingested too, `DESCRIBES` the same node, so a Report meets its data
(ADR 0012).

## Concurrency

`concurrency: 4` at the top of the config processes up to four Records at once, and the
embedder then gets the texts of concurrent Records in one call. The results are the same as
with the default, `concurrency: 1`. It pays off when Records wait on the network: 40 Kenya
Documents took 189 s one at a time and 115 s four at a time. It does not when the embedder
runs on this machine's CPU, which is already busy. `benchmarks/concurrency.py` times a config
at several levels (see `docs/learning-log.md`).

## Keyword search

`libai search --mode keyword "P174921"` ranks Chunks by the query's exact words (BM25), so a
project code or a rare name finds its Chunk even when semantic search ranks it badly. The
memory and pgvector Sinks answer both modes from what they hold; keyword search reads only the
Chunks' text and needs no embedder. The pgvector Sink uses Postgres full-text search (a
generated `tsvector` column with a GIN index, configuration `simple`) and ranks by BM25 in SQL,
so hybrid search runs against one database. Words match case-insensitively as written (no
stemming), a Chunk holding none of the query's words is not a hit, and the same
`SearchFilters` narrow both modes. The library call is `search(query, k, filters, mode=SearchMode.KEYWORD)`
(`SearchMode` and the optional `KeywordSearchable` Sink Protocol are exported from `libai`).

## Hybrid search

`libai search --mode hybrid "rural electrification P166238"` runs both searches and fuses
their candidates by rank (Reciprocal Rank Fusion): a Chunk at rank `r` in a list earns
`1 / (rrf_k + r)`, summed over the lists that hold it. So one query finds the Chunk with the
exact project code (which keyword search ranks well) and the Chunk that says "villages were
connected to the power grid" (which only semantic search finds), and a Chunk both find
appears once. Only ranks count, so cosine and BM25 scores need no normalising. Hybrid is the
default whenever a Sink searches by keyword; otherwise the default is semantic. The
`retrieval:` section tunes it:

```yaml
retrieval: {semantic_candidates: 20, keyword_candidates: 20, rrf_k: 60}
```

## Reranking

Retrieval ranks every Chunk cheaply, by vectors or words worked out apart from the query. A
cross-encoder reads the query and one Chunk together, so it can tell the Chunk that answers
the question from one that only repeats its words, but it runs once per pair at search time.
So it re-scores only the candidates retrieval found: with a `reranker` in the `retrieval:`
section, every search (in any mode) gathers `rerank_candidates` Chunks, at least `k`, and
returns the reranker's best `k`, scored by it. `search(..., rerank=False)` skips it for one
search.

```yaml
retrieval:
  rerank_candidates: 20
  reranker: {type: cross_encoder}   # needs libai[sentence-transformers]
```

The default model, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (about 470 MB, downloaded on
the first search), is small and multilingual: a French query reranks English Chunks. Its
scores are relevances from 0 to 1. `{type: fake}` scores by shared query words, for tests.
Leave `reranker` out to skip reranking. A Reranker of your own implements the `Reranker`
Protocol (`rerank(query, hits, k)`) and can be checked with `libai.testing.RerankerContract`.

## Retrieval evaluation

`libai.evaluation` scores a search against labelled questions. Each `LabelledQuestion`
names the Record that answers it and one or more evidence quotes from that Record's Content.
A hit counts when its Chunk comes from that Record and holds a quote, ignoring case and
line breaks. Labels never name Chunks, so one labelled set scores indexes built with any
chunker. `evaluate(search, questions, ks=(1, 5, 10))` returns recall@k (the share of
questions answered in the top k), MRR, Record-level recall (the right Record, by any
of its Chunks), and how long the searches took (`median_seconds`, `mean_seconds`). A
question may have a `kind` ("exact", "paraphrase"); `Evaluation.of_kind(kind)` scores one
kind apart.

`benchmarks/retrieval.py benchmarks/retrieval.yaml` indexes 11 Kenya Documents once per
chunker and asks the same 39 questions of each index in each retrieval mode (semantic,
keyword, hybrid, hybrid with reranking), reporting exact-term and paraphrased questions
apart and the time reranking adds. The findings are in `docs/learning-log.md`.

## Web UI

`pip install libai[server]`, then

```sh
uv run libai-server -c libai.yaml   # http://127.0.0.1:8000 (--host, --port)
```

lists every Ingestion Run the StateStore kept, newest first, with its counts and its
Failed Records. "Start an Ingestion Run" runs the Sources you tick in the server process
(one run at a time). Each Source can be narrowed for that run by writing settings to change,
as YAML (`country: Kenya`, `start_date: 2020-01-01`, `max_records: 50`); a narrowed Source
removes none of its Records, and those it leaves out wait for the next full run. A run with
Failed Records has a "Retry" button that runs only those again; retrying twice is safe. A
run's page follows each Record through the stages as it
happens, over server-sent events: skipped Records greyed out, Failed Records in red with
the stage and the reason. "Records" lists every Record the StateStore knows, and a
Record's page (linked from each row of a run) is the Record inspector: its metadata, its
Content with Positions and the places it is cut into Chunks, and which Sinks hold it. The
Content is loaded and extracted again from its Source, so a World Bank Document's page
downloads its PDF (ADR 0013). The Search page answers a query from the vector index: ranked
Chunks with their score, Position, filter fields and text, narrowed by country, language
and document type (comma-separated values allow several); each result links to its Record
in the inspector. Its mode switch runs the same query semantically, by keyword or hybrid, and
its rerank checkbox has the Reranker re-score any of them, so you can compare them; each
result says which searches found it. With a `neo4j` Sink, "Expand through the graph"
also brings in the best Chunk of each Record that shares a Report, Project, Topic or
Indicator with the ones found, and says which one and through what (`libai search
--expand` does the same). A
Pipeline that cannot search says so on the page. With a `neo4j` Sink, a Record's page
links to its neighbourhood in the graph: a Document's Countries, Projects and
Report, the Indicators it mentions and the other Documents of its Report, drawn with
cytoscape.js; click a Record there to inspect it. The Answer page asks
an LLM to answer a question from the Chunks such a search finds, and to cite them: each
numbered citation links to its Chunk, with its Position, and on to its Record. Answers come
from [OpenRouter](https://openrouter.ai): set `OPENROUTER_API_KEY` in the environment or in
`.env` (never in YAML; without it answering is off), and pick a model under `answerer:` in
libai.yaml. The default is a free model (`:free`), which allows a limited number of
requests a day: a rate-limited or failed request says so on the page. The question and the
Chunks leave this machine. The server is a
separate package that uses only what `libai` exports (ADR 0005); an import-linter contract
keeps it that way. The pages load HTMX and cytoscape.js from unpkg.com.

## Development

```sh
uv run pytest           # all tests: Postgres and Neo4j ones need Docker, `model` ones download an embedding model
uv run pytest -m "not postgres and not neo4j and not model"   # the unit tests only
uv run mypy             # strict type checking
uv run ruff check       # lint
uv run lint-imports     # architecture contracts: core imports nothing else from libai,
                        # and the server uses only the public API
uv run pre-commit install
```

CI (`.github/workflows/ci.yml`) runs the checks and the unit tests on Python 3.12 to 3.14
on every push, and the Docker and model tests in a separate job. Versions follow semver,
recorded in [CHANGELOG.md](CHANGELOG.md), which also says how to release. Pushing a tag
`vX.Y.Z` publishes to [TestPyPI](https://test.pypi.org/project/libai/) once
`.github/workflows/release.yml` finds that the tag, `pyproject.toml` and the changelog
agree.

- Vocabulary: [GLOSSARY.md](GLOSSARY.md)
- Architecture: [docs/architecture.md](docs/architecture.md)
- Decisions: [docs/adr/](docs/adr/)
