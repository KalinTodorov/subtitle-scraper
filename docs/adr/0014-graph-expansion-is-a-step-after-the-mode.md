# Graph expansion is a step after the mode, weighted by how narrow a shared node is

Until now the knowledge graph was only drawn, one Record's Neighbourhood at a time, and search never touched it. Graph expansion (ticket 36) lets a search use it: from the Records a search found, follow the graph to Records that share a Report, Project, Topic or Indicator with them, and bring in the best Chunk of each. Three things had to be decided: where expansion sits in a search, how the graph ranks related Records, and how a related Record's Chunk is chosen.

- **A step after the mode, before the Reranker, chosen per search.** `Retriever.search(..., expand=True)` runs the mode (semantic, keyword or hybrid), then expands from the Records of the top `k` hits, then reranks. Like reranking it is not a mode: it works with all three, and the modes know nothing about it. It is asked for, never the default, because it changes what a search returns: not reranked, the expanded hits follow the `k`, strongest link first; reranked, they compete with the found Chunks for the `k`, which is where expansion is fairest, since the Reranker scores every candidate the same way.
- **The graph says which Records are related, through an optional `Expandable` Sink Protocol.** `related(keys, limit)` returns `RelatedRecord`s: the Record, the seed it is most strongly linked to, the node that links them (`via`) and a weight. The Neo4j Sink weighs each shared node as 1 / the number of Records linked to it, summed over the nodes and seeds a Record shares, so the two volumes of one Report are closer than two Documents on the Transport Topic. Countries are not followed: in a corpus fetched for one Country every Document shares it.
- **A related Record's Chunk is chosen by the same mode, filters and query.** `SearchFilters.records` keeps only the Chunks of given Records, and the Retriever searches each related Record for its one best Chunk. So an expanded hit is relevant to the query, not just to its seed, and the user's filters still hold.

## Considered Options

- **Expansion as a fourth `SearchMode`**: one more switch position, but it would need its own scoring, could not combine with semantic or keyword, and a graph is not a way of matching a query, it is a way of widening what was matched.
- **Vectors in the graph** (a Neo4j vector index on the Chunk nodes), searching it directly: one query for both, but it reverses ADR 0011's "no vectors in the graph", binds the graph to an embedder (ADR 0003), and duplicates every vector.
- **Bring in all of a related Record's Chunks, or its first one**: no extra search, but a 300-page Report would flood the results, and its first Chunk is usually a cover page.
- **Count shared nodes without weighting**: simpler, but a broad Topic shared by forty Documents would count as much as the Report two volumes belong to.
- **Follow two hops** (a seed's Report's other Projects, say): reaches further, but the links get weaker with each hop and the results harder to explain on the page.

## Consequences

- Each related Record costs one search of the mode, run concurrently: with `related_records: 5`, a semantic search embeds the query six times. The query is short, so this is cheap next to reranking, but it is not free.
- A related Record with no Chunk the mode can find adds nothing: in keyword mode, one that does not contain the query's words.
- Not reranked, an expanded hit's score is its mode's score within its own Record. For semantic and keyword search that compares with the found hits; a hybrid score fused over one Record's Chunks does not.
- The Retriever asks the graph for more than `related_records`, because the graph knows only the seeds and may name Records the search had already found past the top `k`. Those are left out, so each Chunk appears once.
- Records written to the graph through plain `replace` have no links (ADR 0011), so nothing is related to them.
- `SearchFilters.records` is part of the core filter now, so every Searchable and KeywordSearchable Sink must honour it; `SinkContract` checks that it does.
