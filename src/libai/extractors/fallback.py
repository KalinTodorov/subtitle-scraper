"""An Extractor that tries one extractor and, if that one fails, another."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from libai.core import Content, ExtractionError, Extractor, Record
from libai.core.routing import Composite

logger = logging.getLogger(__name__)


class FallbackExtractor(Composite):
    """Extracts with `primary`; falls back to `secondary` when the primary fails.

    An extractor fails when it raises, or when its Content has no text (a
    scanned PDF with no text layer, say): there would be nothing to chunk, and
    the Record's Chunks would be replaced with none. If the secondary fails
    too, ExtractionError gives both reasons.
    The Pipeline opens only this extractor, so it opens both of its own.
    """

    def __init__(self, primary: Extractor, secondary: Extractor) -> None:
        self.primary = primary
        self.secondary = secondary

    async def extract(self, record: Record, payload: bytes) -> Content:
        try:
            content = await self.primary.extract(record, payload)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if _has_text(content):
                return content
            reason = "it found no text"
        logger.warning("Record %s: primary extractor failed (%s); falling back", record.key, reason)
        try:
            content = await self.secondary.extract(record, payload)
        except Exception as exc:
            raise ExtractionError(
                f"Both extractors failed. Primary: {reason}. Secondary: {type(exc).__name__}: {exc}"
            ) from exc
        if not _has_text(content):
            raise ExtractionError(
                f"Both extractors failed. Primary: {reason}. Secondary: it found no text"
            )
        return content

    def children(self) -> Iterable[object]:
        return (self.primary, self.secondary)

    def __repr__(self) -> str:
        return f"FallbackExtractor({self.primary!r}, {self.secondary!r})"


def _has_text(content: Content) -> bool:
    return any(section.text.strip() for section in content.sections)
