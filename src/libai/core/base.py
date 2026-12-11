"""Optional base class for components: typed config plus open/close hooks.

Inheriting is optional; the Protocols are what the Pipeline relies on. The base
class only removes boilerplate that most implementations would repeat.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from types import TracebackType
from typing import Self

from pydantic import BaseModel, ConfigDict


class ComponentConfig(BaseModel):
    """Base for each component's typed config. Unknown keys are errors, not typos."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class BaseComponent[ConfigT: ComponentConfig]:
    """A component configured by one typed config object.

    Subclasses override `open`/`close` to acquire and release resources; the
    Pipeline drives them through `async with`.
    """

    def __init__(self, config: ConfigT) -> None:
        self.config = config

    async def open(self) -> None:
        """Acquire resources. Called once before the component is used."""

    async def close(self) -> None:
        """Release resources. Called once after use, even if the run failed."""

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"


async def open_components(components: Iterable[object]) -> AsyncExitStack:
    """Enter, in order, each component that is an async context manager.

    Closing the returned stack closes them in reverse order. If one fails to
    open, those already open are closed before the error propagates. Only
    resource-holding components are context managers; the rest are passed over.
    """
    stack = AsyncExitStack()
    try:
        for component in components:
            if isinstance(component, AbstractAsyncContextManager):
                await stack.enter_async_context(component)
    except BaseException:
        await stack.aclose()
        raise
    return stack
