"""Building blocks for routers: components that hand each Record to another component.

A router implements the same Protocol as the components it routes to (the
Composite pattern), so the Pipeline cannot tell it from a single component.
The Pipeline opens only the router, so the router opens its children.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Self

from libai.core.base import open_components


class MimeRoutes[T]:
    """Maps MIME types to components: an exact route first, then `type/*`.

    MIME parameters (`; charset=...`) and case are ignored.
    """

    def __init__(self, routes: Mapping[str, T]) -> None:
        self._routes = {bare_mime_type(mime): target for mime, target in routes.items()}

    def get(self, mime_type: str) -> T | None:
        mime = bare_mime_type(mime_type)
        exact = self._routes.get(mime)
        return exact if exact is not None else self._routes.get(mime.split("/")[0] + "/*")

    def targets(self) -> list[T]:
        return list(self._routes.values())

    def __str__(self) -> str:
        return ", ".join(sorted(self._routes)) or "none"

    def __repr__(self) -> str:
        return repr(self._routes)


def bare_mime_type(mime_type: str) -> str:
    """`Text/Plain; charset=utf-8` → `text/plain`."""
    return mime_type.split(";")[0].strip().lower()


class Composite:
    """Opens its children when entered and closes them when exited.

    Subclasses say which children with `children()`. A child serving several
    routes is opened once.
    """

    _stack: AsyncExitStack | None = None

    def children(self) -> Iterable[object]:
        raise NotImplementedError

    async def __aenter__(self) -> Self:
        if self._stack is not None:
            raise RuntimeError(f"{type(self).__name__} is already open")
        unique = {id(child): child for child in self.children()}
        self._stack = await open_components(unique.values())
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
