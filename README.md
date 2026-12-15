# LibAI

A reusable ingestion library that turns development-data sources (World Bank
reports, indicators, files, databases) into traceable, retrievable Chunks for RAG.

## Quick start

```sh
uv sync
cp libai.example.yaml libai.yaml
uv run libai ingest     # exits 1 if any Record failed; --fail-fast stops at the first
uv run libai runs       # past Ingestion Runs, oldest first
uv run libai search "travel time to the health post"
```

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

## Development

```sh
uv run pytest           # tests (the Postgres ones need Docker; skip them: -m "not postgres")
uv run mypy             # strict type checking
uv run ruff check       # lint
uv run lint-imports     # architecture contract: core imports nothing else from libai
uv run pre-commit install
```

- Vocabulary: [GLOSSARY.md](GLOSSARY.md)
- Architecture: [docs/architecture.md](docs/architecture.md)
- Decisions: [docs/adr/](docs/adr/)
