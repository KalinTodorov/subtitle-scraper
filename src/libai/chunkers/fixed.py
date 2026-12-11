"""Chunker that cuts text into fixed-size character windows."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import PositiveInt, model_validator

from libai.core import BaseComponent, Chunk, ComponentConfig, Content, Record


class FixedSizeChunkerConfig(ComponentConfig):
    size: PositiveInt = 1000  # characters per Chunk
    overlap: int = 0  # characters shared by consecutive Chunks

    @model_validator(mode="after")
    def _overlap_fits(self) -> FixedSizeChunkerConfig:
        if not 0 <= self.overlap < self.size:
            raise ValueError(f"overlap must be in [0, size); got {self.overlap}")
        return self


class FixedSizeChunker(BaseComponent[FixedSizeChunkerConfig]):
    """Slides a window of `size` characters over each section, `size - overlap` at a time.

    Windows never cross a section boundary, and each Chunk's text is exactly
    `record_text[position.start:position.end]`. Whitespace-only windows are dropped.
    """

    config_model = FixedSizeChunkerConfig

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        size, step = self.config.size, self.config.size - self.config.overlap
        chunks: list[Chunk] = []
        for section in content.sections:
            text = section.text
            base = section.position.start or 0
            for offset in range(0, len(text), step):
                window = text[offset : offset + size]
                if window.strip():
                    chunks.append(
                        Chunk(
                            key=record.key,
                            ordinal=len(chunks),
                            text=window,
                            position=section.position.model_copy(
                                update={"start": base + offset, "end": base + offset + len(window)}
                            ),
                        )
                    )
                if offset + size >= len(text):
                    break  # this window reached the end; another would only repeat its tail
        return chunks
