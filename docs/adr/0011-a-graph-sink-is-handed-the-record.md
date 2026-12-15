# A graph Sink is handed the Record, through an optional RecordAware Protocol

The knowledge graph links each Record to what its metadata names: its Countries, Projects, Topics and the Report it is a volume of. No Chunk carries those, and `Sink.replace(key, chunks)` gives a Sink nothing else. So a Sink that wants the Record implements a second, optional Protocol, `RecordAware`, with `replace_record(record, chunks)`. The Pipeline writes a Record to such a Sink with `replace_record`, and to every other Sink with `replace` as before. Removal stays `replace(key, [])` for every Sink, since a Record gone from its Source is no longer there to hand over (ADR 0006). This is the same pattern as `Searchable`: a capability that some Sinks have, checked with `isinstance`.

The graph keeps no vectors. It is bound to no embedder (ADR 0003 is about comparing vectors), and `SinkContract` skips its embedder-binding checks for a Sink that sets `holds_vectors = False`.

## Considered Options

- **Typed graph fields copied onto every Chunk**, as ADR 0010 did for filter fields: Chunks stay the only thing a Sink sees, but the core would name more World Bank fields (projects, topics, report numbers), every Chunk would carry a copy of what is one Record's, and an old `MemorySink` snapshot would no longer load.
- **The Record as an argument of `Sink.replace` for every Sink**: the simplest flow, but every Sink changes for the benefit of one, and ADR 0010 already turned this down.
- **Vectors in the graph too** (a Neo4j vector index on Chunk nodes): would pass the embedder-binding checks unchanged and allow graph-plus-vector retrieval later, but nothing searches the graph by similarity yet.

## Consequences

- `replace_record(record, [])` keeps the Record and its links: the Record is still in its Source, only with no text to index. `replace(key, [])` removes it. A vector Sink removes a Record with no Chunks either way, so for a Record whose Content is blank, the graph holds it and the vector index does not.
- The Neo4j Sink reads the links from `Record.metadata` under the keys the World Bank connectors write (`countries` or `country`, `project_ids`, `topics`, `report_number`). These keys are a convention between the connectors and that Sink, not a core type: a Source with other names for them would need the Sink taught them. A Record without them is a Record node with its Chunks and no links.
- Every Record is a `:Record` node, whatever its Source: a World Bank Document is one kind of Record (GLOSSARY), not a label of its own. The Documents of one Report are linked through their shared `:Report` node (`VOLUME_OF`), not by edges between each pair, so a Report of n volumes costs n edges rather than n².
- A graph Sink written through plain `replace` (by a caller other than the Pipeline) gets no links: `replace` drops them, since "replace everything for this Record" has nothing to put back.
- Both Sinks are written for each Record, and the Record is done only after both (ADR 0004), so a graph that is down makes Failed Records, and a retry writes them to both.
