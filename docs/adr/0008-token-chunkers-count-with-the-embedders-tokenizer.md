# Token chunkers count with the Embedder's tokenizer, synchronously

A Chunk is sized in tokens of the model that will embed it, so that no Chunk is silently truncated by the model. An Embedder that can count its own tokens also implements the `Tokenizer` Protocol (`count_tokens(text) -> int`), and `build_pipeline()` hands the configured Embedder to every token chunker. A token chunker paired with an Embedder that cannot count tokens is a `ConfigError` when the Pipeline is built.

`count_tokens` is synchronous. This is the one exception to ADR 0001. Counting tokens is CPU-bound and never waits on a network, and a recursive chunker calls it many times per Record, once for every candidate it measures. Awaiting each call would add overhead and nothing in exchange. An Embedder whose tokenizer lives behind a network call would have to count locally (with tiktoken, say) or not be a Tokenizer.

## Considered Options

- **An async `count_tokens`**: consistent with ADR 0001, but every measurement inside the chunker's splitting loop becomes an await, for work that never waits.
- **A tokenizer named in the chunker's own YAML** (`tokenizer: words`): simpler wiring, but the chunker's tokens and the Embedder's tokens can drift apart, and Chunks then overflow the model without any error.

## Consequences

- Chunkers are built in two steps: the `CHUNKERS` registry builds a `ChunkerFactory` from the config, and the factory takes the Embedder. Custom chunkers register that way too.
- `Tokenizer` is runtime-checkable, like `Searchable`, so the composition root can ask an Embedder whether it can count tokens.
- A token chunker's contract test measures Chunks with the same tokenizer, through the contract's `chunk_size` hook.
