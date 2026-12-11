"""Extractor for plain-text payloads."""

from __future__ import annotations

from libai.core import BaseComponent, ComponentConfig, Content, Position, Record, Section


class TextExtractorConfig(ComponentConfig):
    encoding: str = "utf-8"


class TextExtractor(BaseComponent[TextExtractorConfig]):
    """Decodes the payload into a single section spanning the whole text."""

    config_model = TextExtractorConfig

    async def extract(self, record: Record, payload: bytes) -> Content:
        text = payload.decode(self.config.encoding)
        return Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))
