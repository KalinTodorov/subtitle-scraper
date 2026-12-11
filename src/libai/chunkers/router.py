"""A Chunker that hands each Record to another chunker, chosen by MIME type."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from libai.core import Chunk, Chunker, ChunkingError, Content, Record
from libai.core.routing import Composite, MimeRoutes, bare_mime_type


class ChunkerRouter(Composite):
    """Routes on `record.mime_type`: an exact route, then `type/*`, then `default`.

    MIME parameters (`; charset=...`) and case are ignored. With no `default`, a
    Record no route takes raises ChunkingError, so it becomes a Failed Record.
    The Pipeline opens only the router, so the router opens its chunkers.
    """

    def __init__(self, routes: Mapping[str, Chunker], default: Chunker | None = None) -> None:
        self._routes = MimeRoutes(routes)
        self._default = default

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        chunker = self._routes.get(record.mime_type)
        if chunker is None:
            chunker = self._default
        if chunker is None:
            raise ChunkingError(
                f"No chunker for MIME type {bare_mime_type(record.mime_type)!r}"
                f" (routes: {self._routes}; no default)"
            )
        return await chunker.chunk(record, content)

    def children(self) -> Iterable[object]:
        default = [] if self._default is None else [self._default]
        return [*self._routes.targets(), *default]

    def __repr__(self) -> str:
        return f"ChunkerRouter({self._routes!r}, default={self._default!r})"
