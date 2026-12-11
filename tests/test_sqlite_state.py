"""The SQLite StateStore keeps state between processes, beyond what the contract checks."""

from pathlib import Path

from libai.core import RecordKey, RecordState, RecordStatus
from libai.state.sqlite import SqliteStateStore, SqliteStateStoreConfig


async def test_state_survives_closing_and_reopening(tmp_path: Path) -> None:
    config = SqliteStateStoreConfig(path=tmp_path / "nested" / "state.db")
    state = RecordState(
        key=RecordKey(source="files", source_id="roads.txt"),
        fingerprint=None,
        content_hash="abc123",
        status=RecordStatus.DONE,
    )
    async with SqliteStateStore(config) as store:
        await store.put(state)

    async with SqliteStateStore(config) as store:
        assert await store.get(state.key) == state
