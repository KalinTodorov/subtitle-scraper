"""Extractor for PDF payloads, using PyMuPDF: optional, `pip install libai[pymupdf]`.

PyMuPDF is AGPL-3.0 (or a commercial licence from Artifex), unlike the core's
pypdfium2, so it is never a required dependency. See the README.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
from typing import Any

from libai.core import BaseComponent, ComponentConfig, Content, Record
from libai.extractors.pdf import content_from_pages

# PyMuPDF is not thread-safe, and asyncio.to_thread may use any worker thread.
_MUPDF = threading.Lock()


class PyMuPdfExtractorConfig(ComponentConfig):
    pass


class PyMuPdfExtractor(BaseComponent[PyMuPdfExtractorConfig]):
    """Reads each page's text with PyMuPDF; same sections and Positions as PdfExtractor."""

    _pymupdf: Any = None

    async def open(self) -> None:
        self._load()

    async def extract(self, record: Record, payload: bytes) -> Content:
        pymupdf = self._load()
        return content_from_pages(await asyncio.to_thread(_page_texts, pymupdf, payload))

    def _load(self) -> Any:
        if self._pymupdf is None:
            try:
                self._pymupdf = importlib.import_module("pymupdf")
            except ImportError as exc:
                raise ImportError(
                    "The 'pymupdf' extractor needs PyMuPDF: pip install libai[pymupdf]"
                ) from exc
        return self._pymupdf


def _page_texts(pymupdf: Any, payload: bytes) -> list[str]:
    with _MUPDF, pymupdf.open(stream=payload, filetype="pdf") as document:
        return [str(page.get_text()) for page in document]
