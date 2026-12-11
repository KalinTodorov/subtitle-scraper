"""Optional base class for components: typed config plus open/close hooks.

Inheriting is optional; the Protocols are what the Pipeline relies on. The base
class only removes boilerplate that most implementations would repeat.
"""

from __future__ import annotations

from types import TracebackType
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict


class ComponentConfig(BaseModel):
    """Base for each component's typed config. Unknown keys are errors, not typos."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class BaseComponent[ConfigT: ComponentConfig]:
    """A component configured by one typed config object.

    `config_model` tells the factory which model to validate the YAML section
    against. Subclasses override `open`/`close` to acquire and release
    resources; the Pipeline drives them through `async with`.
    """

    config_model: ClassVar[type[ComponentConfig]]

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
