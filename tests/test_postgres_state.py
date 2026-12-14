"""The Postgres StateStore, against a throwaway Postgres in Docker (testcontainers).

These tests need Docker running. Deselect them with `pytest -m "not postgres"`.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from libai.core import RecordKey, RecordState, RecordStatus, RunStarted, StateStore
from libai.state.postgres import PostgresStateStore, PostgresStateStoreConfig
from libai.testing import StateStoreContract

pytestmark = pytest.mark.postgres


def fresh_config(dsn: str) -> PostgresStateStoreConfig:
    """Tables no other test uses, so every test starts empty."""
    return PostgresStateStoreConfig(dsn=dsn, prefix=f"state_{uuid4().hex[:12]}")


class TestPostgresStateStore(StateStoreContract):
    @pytest.fixture
    def state_store(self, dsn: str) -> StateStore:
        return PostgresStateStore(fresh_config(dsn))


async def test_state_and_runs_survive_closing_and_reopening(dsn: str) -> None:
    config = fresh_config(dsn)
    state = RecordState(
        key=RecordKey(source="files", source_id="roads.txt"),
        fingerprint="mtime:1",
        content_hash="abc123",
        status=RecordStatus.DONE,
    )
    async with PostgresStateStore(config) as store:
        await store.put(state)
        await store.add_event(RunStarted(run_id="run-1"))

    async with PostgresStateStore(config) as store:
        assert await store.get(state.key) == state
        assert list(await store.runs()) == ["run-1"]
