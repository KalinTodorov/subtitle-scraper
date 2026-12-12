# Learning log

What each piece of work taught, in a few lines. Decisions themselves live in `docs/adr/`.

## 08: PageAwareChunker (drafted by Claude; rewrite it in your own words)

- **The Protocol did not change, but the contract did.** `Chunker.chunk(record, content)` stayed the same. What changed was the `ChunkerContract`'s idea of a correct Position: it used to demand that a Chunk lie in *one* section, which made a page-spanning Chunk impossible by definition. A contract suite encodes assumptions as well as rules, and a new implementation can expose one.
- **Extending a core model compatibly.** Adding `page_end: int | None = None` to `Position` left every existing caller working. Replacing `page` with a range would have been cleaner on paper and would have broken everything at once. The validator (`page_end > page`) keeps one way of writing each range.
- **Two jobs, kept apart.** The chunker (1) cuts a stream of text into windows and (2) maps stream offsets back to sections and pages. Job 1 already existed as the recursive chunker's private `_Cutter`; promoting it to `TokenCutter` let both chunkers share it, rather than importing a private name or copying the algorithm.
- **Non-contiguous offsets.** The contract's sample puts page 2 a thousand characters after page 1 ends. Mapping through the stream (a list of where each section starts, searched with `bisect`) never assumes Record offsets are contiguous.
- **Check that a test can actually fail.** The second contract class only proves the new rule if the sample really produces a page-spanning Chunk at that size, so that was checked by running it, not assumed.
