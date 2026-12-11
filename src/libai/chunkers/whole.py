"""Chunker that keeps short Records whole: one Chunk per section."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import PositiveInt

from libai.core import (
    BaseComponent,
    Chunk,
    ChunkingError,
    ComponentConfig,
    Content,
    Position,
    Record,
    Section,
)
from libai.core.protocols import Tokenizer


class WholeRecordChunkerConfig(ComponentConfig):
    max_tokens: PositiveInt = 512  # a longer section is an error, not a silent truncation


class WholeRecordChunker(BaseComponent[WholeRecordChunkerConfig]):
    """Makes each non-blank section one Chunk, so a single-section Record is one Chunk.

    Meant for short Records (an indicator's description, a catalog entry) that
    lose meaning when split. A Chunk never crosses a section, so a Record with
    several sections (a PDF's pages) gives one Chunk per section. A section
    over `max_tokens` raises ChunkingError: route long Records to a chunker that
    splits them. Each Chunk is its section's text without surrounding whitespace.
    """

    def __init__(self, config: WholeRecordChunkerConfig, tokenizer: Tokenizer) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        chunks: list[Chunk] = []
        for index, section in enumerate(content.sections):
            text = section.text.strip()
            if not text:
                continue
            tokens = self.tokenizer.count_tokens(text)
            if tokens > self.config.max_tokens:
                raise ChunkingError(
                    f"{record.key} section {index} has {tokens} tokens,"
                    f" over max_tokens={self.config.max_tokens}"
                )
            chunks.append(
                Chunk(
                    key=record.key,
                    ordinal=len(chunks),
                    text=text,
                    position=_trimmed_position(section),
                )
            )
        return chunks


def _trimmed_position(section: Section) -> Position:
    """The section's Position, narrowed to its text without surrounding whitespace."""
    position = section.position
    if position.start is None:
        return position  # no offsets to narrow
    lead = len(section.text) - len(section.text.lstrip())
    start = position.start + lead
    return position.model_copy(update={"start": start, "end": start + len(section.text.strip())})
