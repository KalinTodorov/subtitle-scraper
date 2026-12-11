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
    """Reads each page's text with PyMuPDF; same sections and Positions as PdfExtractor.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: PyMuPdfExtractorConfig) -> None:
        super().__init__(config)
        try:
            self._pymupdf: Any = importlib.import_module("pymupdf")
        except ImportError as exc:
            raise ImportError(
                "the 'pymupdf' extractor needs PyMuPDF: pip install libai[pymupdf]"
            ) from exc

    async def extract(self, record: Record, payload: bytes) -> Content:
        return content_from_pages(await asyncio.to_thread(_page_texts, self._pymupdf, payload))


def _page_texts(pymupdf: Any, payload: bytes) -> list[str]:
    with _MUPDF, pymupdf.open(stream=payload, filetype="pdf") as pdf:
        return [str(page.get_text()) for page in pdf]
