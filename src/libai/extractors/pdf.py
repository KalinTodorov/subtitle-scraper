"""Extractor for PDF payloads, using pypdfium2 (PDFium, Apache-2.0/BSD)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterable

import pypdfium2

from libai.core import BaseComponent, ComponentConfig, Content, Position, Record, Section

# PDFium is not thread-safe, and asyncio.to_thread may use any worker thread.
_PDFIUM = threading.Lock()


def content_from_pages(pages: Iterable[str]) -> Content:
    """One section per page, in order, with its 1-based page in its Position.

    Offsets count characters into the whole Record, the pages laid end to end,
    so sections from different pages never overlap. Line endings become `\\n`.
    """
    sections: list[Section] = []
    start = 0
    for page, raw in enumerate(pages, start=1):
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        end = start + len(text)
        sections.append(Section(text=text, position=Position(start=start, end=end, page=page)))
        start = end
    return Content(sections=tuple(sections))


class PdfExtractorConfig(ComponentConfig):
    pass


class PdfExtractor(BaseComponent[PdfExtractorConfig]):
    """Reads each page's text layer. A scanned page with no text layer gives an empty section."""

    async def extract(self, record: Record, payload: bytes) -> Content:
        return content_from_pages(await asyncio.to_thread(_page_texts, payload))


def _page_texts(payload: bytes) -> list[str]:
    with _PDFIUM:
        document = pypdfium2.PdfDocument(payload)
        try:
            texts: list[str] = []
            for page in document:
                textpage = page.get_textpage()
                texts.append(textpage.get_text_bounded())
                textpage.close()
                page.close()
            return texts
        finally:
            document.close()
