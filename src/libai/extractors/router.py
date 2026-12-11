"""An Extractor that hands each Record to another extractor, chosen by MIME type."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from types import TracebackType
from typing import Self

from libai.core import Content, ExtractionError, Extractor, Record


class ExtractorRouter:
    """Routes on `record.mime_type`: an exact route first, then `type/*`.

    MIME parameters (`; charset=...`) and case are ignored. A Record no route
    takes raises ExtractionError, so the Pipeline records it as a Failed Record.
    The Pipeline opens only the router, so the router opens its extractors.
    """

    def __init__(self, routes: Mapping[str, Extractor]) -> None:
        self.routes = {_bare(mime): extractor for mime, extractor in routes.items()}
        self._stack: AsyncExitStack | None = None

    async def extract(self, record: Record, payload: bytes) -> Content:
        mime = _bare(record.mime_type)
        extractor = self.routes.get(mime) or self.routes.get(mime.split("/")[0] + "/*")
        if extractor is None:
            known = ", ".join(sorted(self.routes)) or "none"
            raise ExtractionError(f"No extractor for MIME type {mime!r} (routes: {known})")
        return await extractor.extract(record, payload)

    async def __aenter__(self) -> Self:
        stack = AsyncExitStack()
        try:
            # One extractor may serve several routes; open it once.
            for extractor in {id(e): e for e in self.routes.values()}.values():
                if isinstance(extractor, AbstractAsyncContextManager):
                    await stack.enter_async_context(extractor)
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

    def __repr__(self) -> str:
        return f"ExtractorRouter({self.routes!r})"


def _bare(mime_type: str) -> str:
    return mime_type.split(";")[0].strip().lower()
