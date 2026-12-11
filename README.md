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

## Development

```sh
uv run pytest           # tests
uv run mypy             # strict type checking
uv run ruff check       # lint
uv run lint-imports     # architecture contract: core imports nothing else from libai
uv run pre-commit install
```

- Vocabulary: [GLOSSARY.md](GLOSSARY.md)
- Architecture: [docs/architecture.md](docs/architecture.md)
- Decisions: [docs/adr/](docs/adr/)
