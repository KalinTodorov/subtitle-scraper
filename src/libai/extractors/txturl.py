"""An Extractor that ignores the payload and reads the World Bank's own text of a Document.

Optional: `pip install libai[worldbank]` (httpx). Meant as the secondary of a
FallbackExtractor, behind the PDF extractor: the catalog keeps a text file
beside each PDF (`txturl`), which the connector puts in `metadata["txt_url"]`.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from libai.core import BaseComponent, Content, ExtractionError, Position, Record, Section
from libai.http import Clock, PacedHttpClient, PacedHttpConfig, Sleep

if TYPE_CHECKING:
    import httpx


class TxtUrlExtractorConfig(PacedHttpConfig):
    """Requests are paced and retried like the connector's (PacedHttpConfig)."""


class TxtUrlExtractor(BaseComponent[TxtUrlExtractorConfig]):
    """One section holding the whole text file, with offsets and no page.

    The text file has no page breaks, so its Content has no page Positions:
    a Chunk cut from it can say where it is in the text, not on which page.
    `transport`, `sleep` and `clock` are for tests, as for the connector.
    """

    def __init__(
        self,
        config: TxtUrlExtractorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
    ) -> None:
        try:
            self._http = PacedHttpClient(
                config, error=ExtractionError, transport=transport, sleep=sleep, clock=clock
            )
        except ImportError as exc:
            raise ImportError(
                f"{type(self).__name__} needs httpx: pip install libai[worldbank]"
            ) from exc
        super().__init__(config)

    async def open(self) -> None:
        await self._http.open()

    async def close(self) -> None:
        await self._http.close()

    async def extract(self, record: Record, payload: bytes) -> Content:
        url = record.metadata.get("txt_url")
        if not url:
            raise ExtractionError(f"Record {record.key} has no text file (no 'txt_url')")
        response = await self._http.get(str(url))
        if "html" in response.headers.get("content-type", ""):  # the firewall's block page
            start = response.text[:80].strip()
            raise ExtractionError(f"{url} is not a text file: {start!r}")
        text = response.text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        return Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))
