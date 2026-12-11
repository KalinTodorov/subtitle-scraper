"""A StateStore that forgets everything when the process ends."""

from __future__ import annotations

from collections.abc import Sequence

from libai.core import BaseComponent, ComponentConfig, RecordKey, RecordState


class MemoryStateStoreConfig(ComponentConfig):
    pass


class MemoryStateStore(BaseComponent[MemoryStateStoreConfig]):
    def __init__(self, config: MemoryStateStoreConfig) -> None:
        super().__init__(config)
        self._states: dict[RecordKey, RecordState] = {}

    async def get(self, key: RecordKey) -> RecordState | None:
        return self._states.get(key)

    async def put(self, state: RecordState) -> None:
        self._states[state.key] = state

    async def keys(self, source: str) -> Sequence[RecordKey]:
        return [key for key in self._states if key.source == source]

    async def delete(self, key: RecordKey) -> None:
        self._states.pop(key, None)
