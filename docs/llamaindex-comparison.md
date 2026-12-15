# LibAI and LlamaIndex

How this library's abstractions map onto LlamaIndex's (the `llama_index.core` ingestion and
retrieval API), where they match, where they differ and why. Terms in **bold** are defined in
[GLOSSARY.md](../GLOSSARY.md); the design is in [architecture.md](architecture.md).

LlamaIndex is a general framework: any reader, any order of transformations, any store, and an
LLM layer on top. LibAI does one job, keeping **Sinks** in line with changing **Sources**, and gives up
some of that flexibility to make the job checkable: typed stages, a fixed order, a contract per
stage. Most differences below come from that trade.

## The mapping

| LibAI | LlamaIndex | Match |
|---|---|---|
| **Connector** (`fetch()` + `load(record)`) | `BaseReader` (`load_data()`, `lazy_load_data()`) | Partly. A reader returns Documents with their text already read. |
| **Record** | `Document` | Partly. A Record has no payload until `load()`; a Document holds its text. |
| `RecordKey` (`source` + `source_id`) | `Document.id_` / `ref_doc_id` | Partly. LlamaIndex ids have no Source part. |
| `Extractor`, `ExtractorRouter` (by MIME type) | The reader itself; `SimpleDirectoryReader(file_extractor={".pdf": ...})` (by file extension) | Different split. |
| `Content` / `Section` / `Position` | The Document's `text` and `metadata` (`page_label`, say) | Partly. LlamaIndex has no structured, offset-checked Content. |
| `Chunker` | `NodeParser` / `TextSplitter` | Yes. |
| `RecursiveTokenChunker` | `SentenceSplitter` (tokens, cut at paragraphs, then sentences) | Yes. |
| `FixedSizeChunker` (characters) | `TokenTextSplitter` (tokens) | Roughly: both cut fixed windows with overlap, in different units. |
| `PageAwareChunker` | None built in; PDF readers emit one Document per page, so splitters never cross a page | No. |
| `ChunkerRouter`, `ExtractorRouter` | None built in; you write a routing transformation | No. |
| **Chunk** (key, ordinal, **Position**) | `TextNode` (`ref_doc_id`, `PREVIOUS`/`NEXT` relationships, `start_char_idx`/`end_char_idx`) | Yes. |
| `Embedder` (`embed_documents`, `embed_query`, `identity`) | `BaseEmbedding` (`get_text_embedding_batch`, `get_query_embedding`, `model_name`) | Yes, apart from `identity`. |
| `BatchingEmbedder` | `embed_batch_size` on the embedding | Partly. LlamaIndex batches one caller's texts; LibAI also batches across Records processed at once. |
| `Tokenizer` (the Embedder counts its own tokens) | `Settings.tokenizer` (tiktoken by default) handed to splitters | Different. |
| **Sink** (`replace(key, chunks)`) | `BasePydanticVectorStore` (`add(nodes)`, `delete(ref_doc_id)`) | Partly. |
| `Searchable` (`search(vector, k, filters, embedder=...)`) | `VectorStore.query(VectorStoreQuery)` | Yes, apart from the embedder check. |
| `SearchFilters` / `FilterFields` | `MetadataFilters` | Partly. LlamaIndex filters any metadata key; LibAI a fixed set. |
| `Neo4jSink` (`RecordAware`, `Explorable`) | `PropertyGraphIndex` over `Neo4jPropertyGraphStore` | Same store, different source of edges. |
| `MentionFinder` / `IndicatorNameMatcher` | KG extractors (`SimpleLLMPathExtractor`, `SchemaLLMPathExtractor`) | Same role. LlamaIndex's default uses an LLM. |
| `Pipeline` (an **Ingestion Run** is `run()`) | `IngestionPipeline` | Yes. |
| `StateStore` | The pipeline's `docstore` (document hashes) | Partly. |
| **Fingerprint** skip | None | No. |
| **Content Hash** skip | Docstore hash check (`DocstoreStrategy.UPSERTS`) | Partly. The hash covers text and metadata, and needs stable ids (`filename_as_id=True`). |
| Removal of Records gone from a Source | `DocstoreStrategy.UPSERTS_AND_DELETE` | Yes. |
| `concurrency: N` | `IngestionPipeline.run(num_workers=N)` | Partly. LlamaIndex uses processes per batch of nodes; LibAI tasks per Record. |
| Events + `Observer`, `RunReport` | Callback manager / the instrumentation module (events, span handlers) | Same idea, different purpose. |
| **Failed Record**, `Pipeline.retry(run_id)` | None; a reader skips a file it cannot read, a transformation error stops `run()` | No. |
| `config.py` (YAML, `Registry` per stage) | Python code and the global `Settings` | Different. |
| Contract suites (`libai.testing`) | Each integration's own tests | No shared suite. |
| `Pipeline.search` | `VectorIndexRetriever` | Yes. |
| `Answerer` + `Provider` (in `libai_server`) | `QueryEngine` / `CitationQueryEngine` + `LLM` | Yes, but outside the library. |
| `libai.evaluation` (recall@k, MRR) | `RetrieverEvaluator` (`hit_rate`, `mrr`) | Same metrics, different labels. |

## Where they differ, and why

**The payload is lazy.** A LlamaIndex reader hands over a Document with its text in it, so to
learn that nothing changed it has already downloaded and parsed it. A LibAI Record only points at
its payload, and the Pipeline asks the StateStore about its **Fingerprint** before calling
`load()`. With World Bank PDFs of tens of megabytes, a run over an unchanged catalog then
downloads nothing. LlamaIndex's docstore check is closest to LibAI's second check, the **Content
Hash**, which spares embedding but not downloading. It hashes the Document's metadata as well
as its text, and `SimpleDirectoryReader` puts the file's modification date and size in the
metadata, so a file touched but not edited is embedded again; LibAI hashes only the Content.

**Reading and extracting are separate stages.** In LlamaIndex the reader both fetches and
parses, and `file_extractor` picks a parser by file extension. LibAI keeps "where does it come
from" (Connector) apart from "how is it read" (Extractor), routed by MIME type, because a Source
such as Documents & Reports has no file extensions and the same PDF parser serves every Source.
It also makes the `FallbackExtractor` (PDF, else the catalog's text) a line of config.

**Typed stages in a fixed order, not a list of transformations.** An `IngestionPipeline` is a
list of `TransformComponent`s, each nodes in and nodes out: splitters, metadata extractors and
the embedding all have the same type, in any order. That is flexible: you can add an LLM
title-extractor anywhere. LibAI has one Protocol per stage and a fixed order, so the type checker
and the contract suites can say what each stage must do (a Chunker's Positions must point at its
text, say), and the Pipeline knows which stage failed. Something that fits no stage, like the
filter fields, is done by the Pipeline between stages (ADR 0010).

**Replace, not add and delete.** A LlamaIndex vector store has `add` and `delete(ref_doc_id)`,
and an upsert is the two in turn. A LibAI Sink has one idempotent `replace(key, chunks)`, so a
Sink decides how to swap a Record's Chunks (one transaction in pgvector) and a retried write can
never leave a Record held twice. The `SinkContract` checks exactly that.

**Keys carry their Source.** LlamaIndex ids are one string, so two readers can produce the same
id. A `RecordKey` is a Source and that Source's own id, which is what lets a run remove the
Records gone from one Source without touching another (ADR 0006).

**The index knows its embedder.** LlamaIndex trusts you to query with the model you indexed
with. A LibAI vector index binds itself to the `EmbedderIdentity` of its first write and refuses
any other, on writes and queries (ADR 0003), because vectors from two models are not comparable
and a mismatch otherwise fails silently, as bad results.

**Chunks are counted with the embedder's tokenizer.** LlamaIndex splitters count with a global
tokenizer (tiktoken by default), which is not the tokenizer of a local embedding model, so a
"512-token" chunk may not fit a 512-token model. LibAI's token chunkers count with the configured
Embedder (ADR 0008).

**A Chunk can cross a page.** LlamaIndex's PDF readers usually make one Document per page, so no
node crosses a page break. The `PageAwareChunker` cuts the pages as one stream and records
`page`–`page_end` (ADR 0009). The evaluation found this did not help on World Bank reports
(see the learning log, ticket 20), which is a point for LlamaIndex's simpler default.

**Failure is per Record, and kept.** `SimpleDirectoryReader` by default warns about a file it
cannot read and leaves it out; an error in a transformation or the embedding stops
`IngestionPipeline.run()`. Either way nothing remembers what failed. In LibAI a Record that fails
at any stage becomes a **Failed Record** with its stage and reason, the run goes on, the next run
retries it with no bookkeeping, and `retry(run_id)` retries only those Records. Over thousands of
catalog entries, some always fail.

**Events are kept, not only observed.** LlamaIndex's instrumentation is for tracing and
debugging, and what it emits is gone unless a handler keeps it. LibAI's events are part of the
result: the StateStore keeps every one, so a past run's **Run Report** is rebuilt from them and the
server's Run view replays or streams them (ADR 0007).

**The graph comes from metadata, not an LLM.** LlamaIndex's property graph extractors usually ask
an LLM for triples. LibAI's Neo4j Sink reads the links from each Record's metadata (Countries,
Projects, the Report) and finds Indicator **Mentions** by name matching (ADR 0011, 0012): cheap,
deterministic and exact, but only for what the Sources already know.

**Configuration is data.** LlamaIndex is configured in Python, with defaults in a global
`Settings`. LibAI builds a Pipeline from YAML through one registry per stage (`config.py`), the
only module that names concrete classes. A component is added by registering it, and a run's
setup can be read, diffed and started from the server without code.

**Answering is outside the library.** LlamaIndex puts retrieval, prompting and the LLM in one
package. LibAI stops at `search()`; the `Answerer` lives in `libai_server` and uses only the
public API (ADR 0005), so the library carries no LLM dependency and the server proves the API is
complete. The citation scheme is the same as `CitationQueryEngine`'s: number the sources, ask for
[1], [2].

**Evaluation labels by quote.** LlamaIndex's `generate_question_context_pairs` labels each question
with the id of the node that answers it, which ties the labels to one chunking. A LibAI label names
a Record and a quote from its Content, and a hit counts if its Chunk holds the quote, so one set of
labels scores every chunker, which is what ticket 20 needed.

## What LlamaIndex has that LibAI does not

Hybrid and keyword retrieval, rerankers (tickets 29 to 35 plan these), metadata extraction by an
LLM, hierarchical and semantic splitters, a cache of each transformation's output, chat and agent
layers, and hundreds of integrations. LibAI's narrower scope is deliberate: it is a study of
library architecture, and the parts it does have are the ones that study is about.
