# LibAI

A library that collects documents from development-data sources (World Bank reports,
World Bank indicators, any website, local files), cuts them into small searchable pieces, and lets you
search them or ask questions about them. Every answer points back to the exact passage it
came from.

![Asking a question: the answer cites numbered passages from World Bank reports](docs/images/answer.png)

## Quick start

```sh
uv run scripts/start.py
```

This installs everything, creates `libai.yaml` from the example, starts Docker if the
config needs a database, and opens the web UI at http://127.0.0.1:8000.

To ask questions with an AI, put an [OpenRouter](https://openrouter.ai) key in `.env`:

```
OPENROUTER_API_KEY=sk-or-...
```

## What it does

- **Ingest**: fetch documents from the sources in `libai.yaml` and index them. Sources
  can be added, changed and removed on the web UI's Sources page too, which saves them
  back to `libai.yaml`. Documents that haven't changed are skipped on the next run, and failed ones can be
  retried on their own.
- **Search**: find passages by meaning (semantic), by exact words (keyword), or both
  (hybrid), and optionally re-rank the results with a more accurate model.
- **Ask**: an AI answers your question using only the passages it was given, and cites
  each one by number. You can pick a free model or DeepSeek.
- **Inspect**: in the web UI, see every ingestion run as it happens, open any document,
  see how it was cut up, and browse how documents connect in a graph.

![Ingestion runs: start a run per source and see the history of past runs](docs/images/runs.png)

## The pipeline

Each document goes through the same stages:

```
 Source  ──►  Extract  ──►  Chunk  ──►  Embed  ──►  Store
(fetch)      (get text)    (cut up)    (vectors)   (index + graph)
```

1. **Source**: fetches documents, e.g. World Bank reports for Kenya since 2020, or the
   pages of a website, following its links as far as you say.
2. **Extract**: turns a PDF, web page or text file into plain text and remembers which page each
   part came from.
3. **Chunk**: cuts the text into small overlapping pieces.
4. **Embed**: turns each piece into a vector (a list of numbers that captures its
   meaning), so similar meanings end up close together.
5. **Store**: saves the pieces in a vector index (in memory or Postgres) and, optionally,
   in a Neo4j graph that links documents to their countries, projects and topics.

Searching and answering run on what was stored:

```
question ──► search the index ──► best passages ──► AI writes the answer with [1] [2] citations
```

## Design

- **Every stage can be swapped.** Each stage is an interface with several
  implementations, and `libai.yaml` picks one for each: a different source, a local or
  OpenAI embedding model, memory or Postgres storage. Nothing else changes.
- **Everything is traceable.** Each piece remembers which document and which page it came
  from, so search results and AI citations always lead back to the source.
- **Runs are safe to repeat.** A small database remembers what was ingested, so
  unchanged documents are skipped and a failed document doesn't stop the others.
- **The library and the web UI are separate.** The web UI is its own package and only
  uses what the library makes public. The AI answering lives in the web UI, not in the
  library.

## Architecture

```
┌─────────────────────────── libai (the library) ───────────────────────────┐
│  core          the interfaces and data types every stage shares           │
│  connectors    sources: World Bank reports, indicators, websites, files   │
│  extractors    PDF, HTML and text → plain text                            │
│  chunkers      text → pieces                                              │
│  embedders     pieces → vectors (local model, OpenAI, or fake for tests)  │
│  sinks         storage: memory, Postgres + pgvector, Neo4j                │
│  state         what was ingested (SQLite or Postgres)                     │
│  retrieval     semantic / keyword / hybrid search                         │
│  rerankers     re-score the best results with a more accurate model       │
└───────────────────────────────────────────────────────────────────────────┘
                                     ▲
                                     │ uses only the public API
┌──────────────────────── libai_server (the web UI) ────────────────────────┐
│  sources · run history · live progress · inspector · search · graph · ask │
└───────────────────────────────────────────────────────────────────────────┘
```

## Command line

```sh
uv run libai ingest                        # run the pipeline
uv run libai search "travel time to the health post"
uv run libai runs                          # list past runs
uv run libai retry RUN_ID                  # retry only the failed documents
uv run libai-server -c libai.yaml          # the web UI
```

## Development

```sh
uv run pytest      # tests (some need Docker or download a model)
uv run mypy        # type checking
uv run ruff check  # lint
```

## Learn more

- Config options: [libai.example.yaml](libai.example.yaml) (every option is commented)
- How it is built: [docs/architecture.md](docs/architecture.md)
- Why it is built this way: [docs/adr/](docs/adr/)
- How to scale it: [docs/scaling.md](docs/scaling.md)
- How to deploy it on AWS (EKS, DynamoDB, Aurora pgvector): [docs/deploy-aws.md](docs/deploy-aws.md)
- Terms used in the code: [GLOSSARY.md](GLOSSARY.md)
