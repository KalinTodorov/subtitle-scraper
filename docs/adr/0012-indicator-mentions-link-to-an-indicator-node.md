# Indicator mentions link to an Indicator node, found behind a MentionFinder

A Document that names a WDI indicator should be linked to it in the graph, so a Report leads to the data it talks about. Two things had to be decided: where the links point, and what finds them.

The links point at a shared `(:Indicator {code})` node, like a Country or a Report: `(:Record)-[:MENTIONS]->(:Indicator)`. The Indicator's own Record, written by the `wdi` Source, links to the same node with `DESCRIBES`; the WdiIndicatorConnector marks it by putting the code in `metadata["indicator"]`. So the order the Sources are ingested in does not matter, and a Document can mention an Indicator that is not ingested at all.

Finding mentions is behind its own Protocol, `MentionFinder` (`find(text)` → codes), handed to the `Neo4jSink`, which asks it about each Chunk's text. The first one, `IndicatorNameMatcher`, matches full names and codes. It reads them from a Connector when it opens (in config, a `wdi` connector section), so it needs no list of its own and no Indicators in the graph first.

## Considered Options

- **MENTIONS straight to the Indicator's Record node**: no extra node, but a Document written before the `wdi` Source has nothing to link to, and the link would have to wait or be made up later.
- **Finding mentions in the Pipeline**, as a stage of its own that adds them to the Record: every Sink would see them, but only the graph uses them, and the Pipeline and the Record model would both have to carry Indicator codes. As it is, the core only declares the `MentionFinder` Protocol; nothing in the core calls it.
- **Matching against the Indicators already in the graph**: no second read of the WDI API, but the result would depend on what had been ingested before.
- **A loose matcher first** (embeddings, or a model reading each Chunk): finds paraphrases such as "GDP growth", but it costs a call per Chunk and its links are harder to check. Exact names give few links that are right; the interface lets a looser finder replace it.

## Consequences

- Prose rarely uses a full WDI name ("Agricultural land (sq. km)"), so the name matcher finds few mentions: what it finds is right, and what it misses is the case for a better `MentionFinder`.
- All names and codes are one regular expression (about 3,000 alternatives), tried at each place in each Chunk: about 15 ms for a Chunk of 2,000 characters, run in a worker thread so the event loop goes on. A finder that looks names up by their first word would scale further.
- Opening a `neo4j` Sink with `mentions` reads the whole indicator list (about 1,500 entries, two requests at the default page size), on every run, and if the WDI API is down the Sink does not open, so the run fails.
- A Record does not mention the Indicator it describes, though its text names it.
- Mentions are found only by `replace_record`. A Record written through plain `replace` gets no links of any kind (ADR 0011).
- An `:Indicator` that no Record mentions or describes any more is deleted, as every shared node is.
