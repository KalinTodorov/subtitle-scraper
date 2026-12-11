"""An Extractor that hands each Record to another extractor, chosen by MIME type."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from libai.core import Content, ExtractionError, Extractor, Record
from libai.core.routing import Composite, MimeRoutes, bare_mime_type


class ExtractorRouter(Composite):
    """Routes on `record.mime_type`: an exact route first, then `type/*`.

    MIME parameters (`; charset=...`) and case are ignored. A Record no route
    takes raises ExtractionError, so the Pipeline records it as a Failed Record.
    The Pipeline opens only the router, so the router opens its extractors.
    """

    def __init__(self, routes: Mapping[str, Extractor]) -> None:
        self._routes = MimeRoutes(routes)

    async def extract(self, record: Record, payload: bytes) -> Content:
        extractor = self._routes.get(record.mime_type)
        if extractor is None:
            raise ExtractionError(
                f"No extractor for MIME type {bare_mime_type(record.mime_type)!r}"
                f" (routes: {self._routes})"
            )
        return await extractor.extract(record, payload)

    def children(self) -> Iterable[object]:
        return self._routes.targets()

    def __repr__(self) -> str:
        return f"ExtractorRouter({self._routes!r})"
