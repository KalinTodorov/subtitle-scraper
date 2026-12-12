# Chunks may span pages, and record the page range

A PDF is extracted as one section per page, and the token chunkers never cross a section, so a sentence broken by a page break is cut in two and a page holding only a heading becomes a Chunk on its own. The `PageAwareChunker` cuts a Record's sections as one stream instead, so its Chunks may run across a page break.

Such a Chunk keeps its first page in `Position.page` and its last in a new `Position.page_end`. On a single page, `page_end` stays None; `page_end` must come after `page`, so each page range is written one way only. Its `start` is in the first section it spans and its `end` in the last, both character offsets into the whole Record, as before.

Its text is the part of each section it spans, joined by `"\n"`: a page break reads as a line break. The `ChunkerContract` checks that rule. A Chunk inside one section is checked exactly as before, so every existing chunker still passes. The Chunker Protocol is unchanged.

## Considered Options

- **Replace `page` with a `pages` range**: one field instead of two, but every extractor, the contract suite and any Sink filtering by page would change at once, for a range that most Chunks never need.
- **Join sections with nothing**: a Chunk's text would be exactly the Record's text at its offsets when pages are laid end to end, as `content_from_pages` lays them. But a page whose text layer ends without whitespace would run into the next page's first word ("ended.The"), merging two words into one token. The joiner also gives the cutter a line boundary to cut at.
- **Never cross pages, only merge short pages**: simpler Positions, but still cuts every sentence broken by a page break.

## Consequences

- A Chunk's text may hold a `"\n"` that is in no section. Where Records are contiguous (the PDF extractors), its text is not `record_text[start:end]`; it is rebuilt from the sections, as the contract does.
- A Sink filtering "Chunks on page n" must match `page <= n <= page_end` (or `page == n` when `page_end` is None), not `page == n` alone (ticket 10).
- The joiner is one constant, `libai.core.SECTION_JOINER`, used by both the chunker and the contract, so the two cannot drift apart.
- A Chunk cannot span sections that have no offsets: the `PageAwareChunker` raises `ChunkingError` rather than make offsets up.
- The RecursiveTokenChunker's cutter is now the shared `TokenCutter`, which both chunkers use.
