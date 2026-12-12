"""Chunker for paged Content (PDFs) whose Chunks may run across a page break."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence

from libai.chunkers.recursive import RecursiveTokenChunkerConfig, TokenCutter
from libai.core import (
    SECTION_JOINER,
    BaseComponent,
    Chunk,
    ChunkingError,
    Content,
    Position,
    Record,
)
from libai.core.protocols import Tokenizer


class PageAwareChunkerConfig(RecursiveTokenChunkerConfig):
    """The same knobs as the RecursiveTokenChunker: `max_tokens`, `overlap`, `separators`."""


class PageAwareChunker(BaseComponent[PageAwareChunkerConfig]):
    """Cuts a Record's sections as one stream, so a Chunk may cross a page break.

    The RecursiveTokenChunker cuts each page alone, so a sentence broken by a
    page break is split in two and a short page becomes a Chunk of its own.
    This chunker lays the sections end to end, joined by "\\n", and cuts that
    stream the same way, at the most natural boundary that fits `max_tokens`.

    A Chunk inside one page keeps that page's Position, narrowed to its text.
    A Chunk that runs across pages has the first page in `page`, the last in
    `page_end`, and offsets from its start in the first section to its end in
    the last. Its text is the part of each section it spans, joined by "\\n"
    (ADR 0009). Sections without offsets cannot be spanned: ChunkingError.
    """

    def __init__(self, config: PageAwareChunkerConfig, tokenizer: Tokenizer) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        stream = _Stream(content)
        cutter = TokenCutter(stream.text, self.config, self.tokenizer.count_tokens)
        chunks: list[Chunk] = []
        for start, end in cutter.windows():
            chunks.append(
                Chunk(
                    key=record.key,
                    ordinal=len(chunks),
                    text=stream.text[start:end],
                    position=stream.position(record, start, end),
                )
            )
        return chunks


class _Stream:
    """A Content's sections laid end to end, and the way back from stream offsets
    to the sections, Record offsets and pages they came from."""

    def __init__(self, content: Content) -> None:
        self.sections = content.sections
        self.text = SECTION_JOINER.join(section.text for section in self.sections)
        #: Where each section begins in the stream.
        self.starts: list[int] = []
        offset = 0
        for section in self.sections:
            self.starts.append(offset)
            offset += len(section.text) + len(SECTION_JOINER)

    def position(self, record: Record, start: int, end: int) -> Position:
        """The Position of the stream window `[start, end)`.

        The window is trimmed, so its first and last characters are text, never
        a joiner: each one falls inside a section.
        """
        first, last = self._section_at(start), self._section_at(end - 1)
        opening, closing = self.sections[first].position, self.sections[last].position
        if first != last and (opening.start is None or closing.start is None):
            raise ChunkingError(
                f"{record.key}: a Chunk spans sections {first}-{last},"
                " but they have no offsets to give its Position"
            )
        page_end = None
        if opening.page is not None and closing.page is not None and closing.page != opening.page:
            page_end = closing.page
        return opening.model_copy(
            update={
                "start": (opening.start or 0) + start - self.starts[first],
                "end": (closing.start or 0) + end - self.starts[last],
                "page_end": page_end,
            }
        )

    def _section_at(self, offset: int) -> int:
        """The index of the section holding the stream character at `offset`."""
        return bisect_right(self.starts, offset) - 1
