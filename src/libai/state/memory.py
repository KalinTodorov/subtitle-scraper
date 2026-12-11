"""A StateStore that forgets everything when the process ends."""

from __future__ import annotations

from libai.core import BaseComponent, ComponentConfig, RecordKey, RecordState


class MemoryStateStoreConfig(ComponentConfig):
    pass


class MemoryStateStore(BaseComponent[MemoryStateStoreConfig]):
    config_model = MemoryStateStoreConfig

    def __init__(self, config: MemoryStateStoreConfig) -> None:
        super().__init__(config)
        self._states: dict[RecordKey, RecordState] = {}

    async def get(self, key: RecordKey) -> RecordState | None:
        return self._states.get(key)

    async def put(self, state: RecordState) -> None:
        self._states[state.key] = state
