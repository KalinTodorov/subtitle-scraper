"""The SQLite StateStore keeps state between processes, beyond what the contract checks."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from libai.core import Provenance, Record, RecordKey, RecordState, RecordStatus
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


async def test_a_database_from_before_records_were_kept_still_opens(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as old:
        old.execute(
            "CREATE TABLE record_state (source TEXT NOT NULL, source_id TEXT NOT NULL,"
            " fingerprint TEXT, content_hash TEXT NOT NULL, status TEXT NOT NULL,"
            " PRIMARY KEY (source, source_id))"
        )
        old.execute("INSERT INTO record_state VALUES ('files', 'roads.txt', NULL, 'abc', 'done')")
        old.commit()
    key = RecordKey(source="files", source_id="roads.txt")
    record = Record(
        key=key,
        content_ref="roads.txt",
        mime_type="text/plain",
        provenance=Provenance(fetched_at=datetime(2026, 1, 1, tzinfo=UTC), fetched_by="files"),
    )

    async with SqliteStateStore(SqliteStateStoreConfig(path=path)) as store:
        known = await store.get(key)
        assert known is not None and known.record is None, "kept state, with no Record yet"
        await store.put(known.model_copy(update={"record": record}))
        assert (await store.get(key)) == RecordState(
            key=key, fingerprint=None, content_hash="abc", status=RecordStatus.DONE, record=record
        )
