"""Chunker that sizes Chunks in tokens and cuts at the most natural boundary that fits."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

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

    With `overlap`, each Chunk after the first starts with the tail of the one
    before: the longest tail, beginning just after a separator, that holds no
    more than `overlap` tokens. Pieces are split to fit `max_tokens - overlap`,
    so that the overlap and the next piece always fit together. Text with no
    separator in the tail gets no overlap.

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
            cutter = TokenCutter(section.text, self.config, self.tokenizer.count_tokens)
            for start, end in cutter.windows():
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


class TokenCutter:
    """Cuts one text into trimmed windows of at most `max_tokens`, with overlap.

    Shared by the token chunkers. The split and merge steps share its state.
    """

    def __init__(
        self, text: str, config: RecursiveTokenChunkerConfig, count: Callable[[str], int]
    ) -> None:
        self.text = text
        self.count = count
        self.max_tokens = config.max_tokens
        self.overlap = config.overlap
        self.separators = config.separators
        #: How large a piece may be, leaving room for an overlap in front of it.
        self.piece_tokens = config.max_tokens - config.overlap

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

    def _piece_fits(self, span: Span) -> bool:
        return self._tokens(span) <= self.piece_tokens

    def _split(self, span: Span, level: int) -> list[Span]:
        """Contiguous pieces covering `span`, each of at most `piece_tokens` tokens."""
        if self._piece_fits(span):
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
        for found in _occurrences(self.text, separator, position, end):
            if found >= position:  # skip occurrences overlapping the one just cut at
                yield position, found + len(separator)
                position = found + len(separator)
        if position < end:
            yield position, end

    def _cut(self, span: Span) -> list[Span]:
        """The last resort: the longest prefix that fits, again and again."""
        start, end = span
        pieces: list[Span] = []
        while start < end:
            if not self._piece_fits((start, start + 1)):
                raise ChunkingError(
                    f"{self.text[start]!r} alone is over {self.piece_tokens} tokens"
                    f" (max_tokens - overlap)"
                )
            low, high = start + 1, end  # the prefix ending at `low` fits
            while low < high:
                middle = (low + high + 1) // 2
                if self._piece_fits((start, middle)):
                    low = middle
                else:
                    high = middle - 1
            pieces.append((start, low))
            start = low
        return pieces

    def _merge(self, pieces: list[Span]) -> list[Span]:
        """Join consecutive pieces into the largest windows that fit, with overlap."""
        windows: list[Span] = []
        start, first = pieces[0][0], 0  # the window runs from `start` to the end of a piece
        while first < len(pieces):
            after = first + 1  # the window ends where pieces[after - 1] ends
            while after < len(pieces) and self._fits((start, pieces[after][1])):
                after += 1
            end = pieces[after - 1][1]
            trimmed = self._trim((start, end))
            if trimmed[0] < trimmed[1]:
                windows.append(trimmed)
            if after == len(pieces):
                break
            start, first = self._overlap_start(start, end, pieces[after][1]), after
        return windows

    def _overlap_start(self, start: int, end: int, next_end: int) -> int:
        """Where the next window starts: the earliest separator boundary in this window
        whose tail holds at most `overlap` tokens and fits with the next piece, or `end`."""
        if not self.overlap:
            return end
        boundaries = sorted(
            {
                found + len(separator)
                for separator in self.separators
                for found in _occurrences(self.text, separator, start, end)
                if start < found + len(separator) < end
            },
            reverse=True,
        )
        best = end
        for boundary in boundaries:
            if self._tokens((boundary, end)) > self.overlap:
                break
            if self._fits((boundary, next_end)):
                best = boundary
        return best


def _occurrences(text: str, separator: str, start: int, end: int) -> Iterator[int]:
    found = text.find(separator, start, end)
    while found != -1:
        yield found
        found = text.find(separator, found + 1, end)
