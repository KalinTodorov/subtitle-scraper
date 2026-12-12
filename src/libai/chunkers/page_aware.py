"""Chunker for paged Content (PDFs) whose Chunks may run across a page break."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence

from libai.chunkers.recursive import RecursiveTokenChunkerConfig, TokenCutter
from libai.core import BaseComponent, Chunk, Content, Position, Record
from libai.core.protocols import Tokenizer

#: What stands between two sections in the stream: a page break reads as a line break.
JOINER = "\n"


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
    the last. Its text is the part of each section it spans, joined by "\\n".
    """

    def __init__(self, config: PageAwareChunkerConfig, tokenizer: Tokenizer) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        sections = content.sections
        stream = JOINER.join(section.text for section in sections)
        #: Where each section begins in the stream.
        starts: list[int] = []
        offset = 0
        for section in sections:
            starts.append(offset)
            offset += len(section.text) + len(JOINER)

        chunks: list[Chunk] = []
        cutter = TokenCutter(stream, self.config, self.tokenizer.count_tokens)
        for start, end in cutter.windows():
            # Windows are trimmed, so their first and last characters are text,
            # never a joiner: each one falls inside a section.
            first = bisect_right(starts, start) - 1
            last = bisect_right(starts, end - 1) - 1
            chunks.append(
                Chunk(
                    key=record.key,
                    ordinal=len(chunks),
                    text=stream[start:end],
                    position=self._position(content, starts, first, start, last, end),
                )
            )
        return chunks

    @staticmethod
    def _position(
        content: Content, starts: list[int], first: int, start: int, last: int, end: int
    ) -> Position:
        """The Position of the stream window `[start, end)` that begins in section
        `first` and ends in section `last`."""
        opening, closing = content.sections[first].position, content.sections[last].position
        page_end = None
        if opening.page is not None and closing.page is not None and closing.page != opening.page:
            page_end = closing.page
        return opening.model_copy(
            update={
                "start": (opening.start or 0) + start - starts[first],
                "end": (closing.start or 0) + end - starts[last],
                "page_end": page_end,
            }
        )
