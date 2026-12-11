"""Chunker that sizes Chunks in tokens and cuts at the most natural boundary that fits."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from pydantic import Field, PositiveInt, model_validator

from libai.core import BaseComponent, Chunk, ChunkingError, ComponentConfig, Content, Record
from libai.core.protocols import Tokenizer

type Span = tuple[int, int]  # [start, end) offsets into one section's text


class RecursiveTokenChunkerConfig(ComponentConfig):
    max_tokens: PositiveInt = 256  # tokens of the Embedder's tokenizer per Chunk, at most
    overlap: int = 0  # tokens consecutive Chunks may share, at most
    #: Boundaries to cut at, most natural first. Text with none of them is cut anywhere.
    separators: tuple[str, ...] = Field(default=("\n\n", "\n", ". ", " "))

    @model_validator(mode="after")
    def _check(self) -> RecursiveTokenChunkerConfig:
        if not 0 <= self.overlap < self.max_tokens:
            raise ValueError(f"overlap must be in [0, max_tokens); got {self.overlap}")
        if not all(self.separators):
            raise ValueError("separators must not be empty strings")
        return self


class RecursiveTokenChunker(BaseComponent[RecursiveTokenChunkerConfig]):
    """Cuts each section into Chunks of at most `max_tokens` tokens.

    A section that is too long is split at its first separator (paragraphs, by
    default), and any piece still too long at the next one (lines, sentences,
    words). Text with no separator left is cut at the longest prefix that fits.
    The pieces are then merged back, in order, into the largest Chunks that fit.
    With `overlap`, a Chunk starts with the last pieces of the one before, as
    long as they hold no more than `overlap` tokens.

    Chunks never cross a section boundary. Each Chunk's text is exactly the
    section text at its Position, without surrounding whitespace, and it is that
    exact text whose tokens are counted, so no Chunk is ever over the limit.
    """

    def __init__(self, config: RecursiveTokenChunkerConfig, tokenizer: Tokenizer) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        chunks: list[Chunk] = []
        for section in content.sections:
            base = section.position.start or 0
            for start, end in _Cutter(self, section.text).windows():
                chunks.append(
                    Chunk(
                        key=record.key,
                        ordinal=len(chunks),
                        text=section.text[start:end],
                        position=section.position.model_copy(
                            update={"start": base + start, "end": base + end}
                        ),
                    )
                )
        return chunks


class _Cutter:
    """Cuts one section's text into windows: the split and merge steps share its state."""

    def __init__(self, chunker: RecursiveTokenChunker, text: str) -> None:
        self.text = text
        self.count = chunker.tokenizer.count_tokens
        self.max_tokens = chunker.config.max_tokens
        self.overlap = chunker.config.overlap
        self.separators = chunker.config.separators

    def windows(self) -> list[Span]:
        return self._merge(self._split((0, len(self.text)), level=0))

    def _trim(self, span: Span) -> Span:
        start, end = span
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        return start, end

    def _tokens(self, span: Span) -> int:
        start, end = self._trim(span)
        return self.count(self.text[start:end])

    def _fits(self, span: Span) -> bool:
        return self._tokens(span) <= self.max_tokens

    def _split(self, span: Span, level: int) -> list[Span]:
        """Contiguous pieces covering `span`, each of which fits."""
        if self._fits(span):
            return [span]
        if level == len(self.separators):
            return self._cut(span)
        pieces: list[Span] = []
        for piece in self._split_on(span, self.separators[level]):
            pieces.extend(self._split(piece, level + 1))
        return pieces

    def _split_on(self, span: Span, separator: str) -> Iterator[Span]:
        """Pieces ending just after each separator, so together they cover `span`."""
        position, end = span
        while (found := self.text.find(separator, position, end)) != -1:
            yield position, found + len(separator)
            position = found + len(separator)
        if position < end:
            yield position, end

    def _cut(self, span: Span) -> list[Span]:
        """The last resort: the longest prefix that fits, again and again."""
        start, end = span
        pieces: list[Span] = []
        while start < end:
            if not self._fits((start, start + 1)):
                raise ChunkingError(
                    f"{self.text[start]!r} alone is over max_tokens={self.max_tokens}"
                )
            low, high = start + 1, end  # the prefix ending at `low` fits
            while low < high:
                middle = (low + high + 1) // 2
                if self._fits((start, middle)):
                    low = middle
                else:
                    high = middle - 1
            pieces.append((start, low))
            start = low
        return pieces

    def _merge(self, pieces: list[Span]) -> list[Span]:
        """Join consecutive pieces into the largest windows that fit, with overlap."""
        windows: list[Span] = []
        first = 0
        while first < len(pieces):
            after = first + 1  # the window is pieces[first:after]
            while after < len(pieces) and self._fits((pieces[first][0], pieces[after][1])):
                after += 1
            start, end = self._trim((pieces[first][0], pieces[after - 1][1]))
            if start < end:
                windows.append((start, end))
            if after == len(pieces):
                break
            # Start the next window with this one's last pieces, while they hold no more
            # than `overlap` tokens and still leave room for the next new piece.
            next_first = after
            while (
                next_first - 1 > first
                and self._tokens((pieces[next_first - 1][0], pieces[after - 1][1])) <= self.overlap
                and self._fits((pieces[next_first - 1][0], pieces[after][1]))
            ):
                next_first -= 1
            first = next_first
        return windows
