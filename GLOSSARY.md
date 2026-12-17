# LibAI Ingestion

A reusable library that turns development-data sources (World Bank reports, indicators, microdata catalogs, databases, files) into traceable, retrievable units for RAG.

## Sources and records

**Source**:
A place information is fetched from, such as the Documents & Reports API, the WDI API, a website, a database or a folder of files. Each is one section of `sources:` in `libai.yaml`, which the web UI's Sources page can add, change and remove.
_Avoid_: Connector (that's the code that reads a Source), datasource, provider

**Record**:
One item fetched from a **Source**. It is identified by that Source's own identifier and keeps the Source's original metadata.
_Avoid_: Document (reserved, see below), item, entry

**Document**:
One entry in the World Bank Documents & Reports catalog: a single file covering one volume in one language. It is one kind of **Record**.
_Avoid_: using "document" for any Record that is not a catalog entry

**Indicator**:
One series in the World Bank's Indicators API, such as `SP.POP.TOTL` (population, total), identified by its code. As a **Record** it carries the series' description (its name, definition, topics and source), not its data points.
_Avoid_: series, timeseries (fine for the metadata schema's name, not for the Record), variable

**Mention**:
A place where a **Record**'s **Content** names an **Indicator**, by its name or its code. The graph links the Record to each Indicator it mentions, which ties a **Report** to the data it talks about.
_Avoid_: reference, citation (fine for an answer citing **Chunks**, not for this)

**Neighbourhood**:
What the graph links one **Record** to, and what else meets it there. For a **Document**: its Countries, Projects and **Report**, the **Indicators** it mentions, and the other Documents of its Report.
_Avoid_: subgraph, context (fine for the **Chunks** an answer is written from)

**Answerer**:
The server's part that answers a question from the **Chunks** a search returned, through a provider (an LLM behind an API, OpenRouter by default). It numbers the Chunks it sends, and the answer cites them as [1], [2]; a citation always names one of those Chunks.
_Avoid_: generator, chatbot

**Report**:
A publication that may be split across several **Documents**, one per volume and per translation, which all share a report number.
_Avoid_: publication, document (when the whole multi-volume work is meant), report (for a Run Report)

## Retrieval units

**Chunk**:
A piece of a **Record**'s content, sized for retrieval. It always traces back to its Record and to its **Position** inside that Record.
_Avoid_: passage, segment, split

**Position**:
Where a **Chunk** sits inside its **Record**: the page for a Document, the row for a table, the character offsets for text.
_Avoid_: location, offset (too narrow)

**Content**:
The readable form of a **Record**: an ordered set of sections, each with its **Position**. It is produced by extraction and is what **Chunks** are cut from.
_Avoid_: text, body, parsed document

## Operations

**Fingerprint**:
A cheap marker of a **Record**'s version, supplied by its **Source** (for example a last-modified date), or worked out from what its Source lists when it supplies none (a hash of an **Indicator**'s entry). If it hasn't changed, the Record is skipped before anything is downloaded.
_Avoid_: version, etag (specific mechanisms of a Fingerprint)

**Content Hash**:
A hash of a **Record**'s **Content**. If it hasn't changed, chunking and embedding are skipped even when the **Fingerprint** has changed.
_Avoid_: checksum

**Sink**:
A destination that holds indexed **Chunks** or the relationships between Records, such as a vector index or a knowledge graph. A Record is done only when every Sink holds it.
_Avoid_: index (one kind of Sink), store, target

**Retriever**:
The part that turns a query into ranked **Chunks**: in semantic mode with the configured Embedder and the first Searchable **Sink**, in keyword mode with the first KeywordSearchable Sink (exact words, BM25, no Embedder); in hybrid mode with both, their candidate lists fused by rank (Reciprocal Rank Fusion). Hybrid is its default mode when a Sink searches by keyword. Asked to, it widens the candidates by **Graph Expansion** first. Given a **Reranker**, it re-scores the top candidates of whichever mode ran (unless a search asks it not to). Each hit it returns says which searches found its Chunk: semantic, keyword or both. It is separate from the Pipeline, which ingests; the Pipeline's search helpers delegate to it.
_Avoid_: search engine, query engine

**Graph Expansion**:
A step of a search, after any mode and before the **Reranker**: from the **Records** of the top hits, follow the graph to Records that share a **Report**, Project, Topic or **Indicator** with them, and add the best **Chunk** of each for the query. Each added hit says which found Record it is related to and through which node. A narrow shared node (a Report of two volumes) counts more than a wide one (a Topic of forty Documents); Countries are not followed.
_Avoid_: graph search, GraphRAG (the wider family of techniques), graph mode (it is not a mode)

**Reranker**:
What re-scores the few candidate **Chunks** a **Retriever** found, reading the query and each Chunk together (a cross-encoder), and returns the best of them. It only reorders and cuts: it never adds a Chunk retrieval did not find.
_Avoid_: re-ranker, second-stage retriever

**Labelled Question**:
A question used to evaluate retrieval, with where its answer is: the **Record** that answers it and evidence quotes from that Record's **Content**. A hit is relevant when its **Chunk** comes from that Record and holds a quote, so one labelled set scores any chunker and any search mode. Its kind is **exact** when it names a code or a proper name that few Records use and the answer's passage uses too (keyword search can find it by that term alone), and **paraphrase** otherwise.
_Avoid_: test query, gold question, ground truth (for the question itself)

**Ingestion Run**:
One execution that reads **Records** from one or more **Sources** and brings the indexes in line with them. Unchanged Records are skipped, changed Records are replaced whole, and Records gone from their Source are removed, unless the run fetched that Source **Narrowed**.
_Avoid_: job, sync, import

**Narrowed**:
Said of a **Source** that one **Ingestion Run** fetches with some of its configured settings changed, such as a country, a start date or a cap on how many. The run cannot tell a Record that is gone from one it was told to leave out, so it removes none of that Source's Records.
_Avoid_: filtered (used for search filters), partial

**Failed Record**:
A **Record** that an **Ingestion Run** could not process. It is kept with the stage that failed and the reason, and does not stop the run.
_Avoid_: dead letter (fine for the storage mechanism, not the concept), error

**Run Report**:
What one **Ingestion Run** did: how many **Records** it skipped, ingested and removed, and its **Failed Records**. It is built from the run's events, so a past run's Run Report can be rebuilt later. It is not a **Report**.
_Avoid_: summary, log
