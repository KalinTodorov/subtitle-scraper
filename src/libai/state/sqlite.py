"""A StateStore kept in a local SQLite file, so state survives between runs (ADR 0004).

`sqlite3` is blocking, so every call runs in a worker thread. One connection is
shared by those threads; a lock makes sure only one of them uses it at a time.
Each `put` is committed at once: if a run stops halfway, the Records it
finished stay done.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from libai.core import (
    EVENT_ADAPTER,
    BaseComponent,
    ComponentConfig,
    PipelineEvent,
    Record,
    RecordKey,
    RecordState,
    RecordStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS record_state (
    source       TEXT NOT NULL,
    source_id    TEXT NOT NULL,
    fingerprint  TEXT,
    content_hash TEXT NOT NULL,
    status       TEXT NOT NULL,
    record       TEXT,  -- the Record as JSON (ADR 0013)
    PRIMARY KEY (source, source_id)
);
CREATE TABLE IF NOT EXISTS run_event (
    seq    INTEGER PRIMARY KEY AUTOINCREMENT,  -- the order events were added in
    run_id TEXT NOT NULL,
    event  TEXT NOT NULL  -- the event as JSON
);
CREATE INDEX IF NOT EXISTS run_event_by_run ON run_event (run_id, seq);
"""

_UPSERT = """
INSERT INTO record_state (source, source_id, fingerprint, content_hash, status, record)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (source, source_id) DO UPDATE SET
    fingerprint  = excluded.fingerprint,
    content_hash = excluded.content_hash,
    status       = excluded.status,
    record       = excluded.record
"""

#: A database made before the StateStore kept Records gets the column (ADR 0013).
_ADD_RECORD_COLUMN = "ALTER TABLE record_state ADD COLUMN record TEXT"

_KEYS = "SELECT source_id FROM record_state WHERE source = ?"

_DELETE = "DELETE FROM record_state WHERE source = ? AND source_id = ?"

_ADD_EVENT = "INSERT INTO run_event (run_id, event) VALUES (?, ?)"

_RUNS = "SELECT run_id FROM run_event GROUP BY run_id ORDER BY MIN(seq)"

_EVENTS = "SELECT event FROM run_event WHERE run_id = ? ORDER BY seq"

_SELECT = """
SELECT fingerprint, content_hash, status, record FROM record_state
WHERE source = ? AND source_id = ?
"""


class SqliteStateStoreConfig(ComponentConfig):
    path: Path  # the database file; created, with its folder, if missing


class SqliteStateStore(BaseComponent[SqliteStateStoreConfig]):
    def __init__(self, config: SqliteStateStoreConfig) -> None:
        super().__init__(config)
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        self._connection = await asyncio.to_thread(self._connect)

    def _connect(self) -> sqlite3.Connection:
        self.config.path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: autocommit, so each put is durable on its own.
        connection = sqlite3.connect(
            self.config.path, isolation_level=None, check_same_thread=False
        )
        try:
            connection.executescript(_SCHEMA)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(record_state)")}
            if "record" not in columns:
                connection.execute(_ADD_RECORD_COLUMN)
        except BaseException:
            connection.close()
            raise
        return connection

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            async with self._lock:
                await asyncio.to_thread(connection.close)

    async def get(self, key: RecordKey) -> RecordState | None:
        connection = self._require_connection()
        async with self._lock:
            row = await asyncio.to_thread(
                lambda: connection.execute(_SELECT, (key.source, key.source_id)).fetchone()
            )
        if row is None:
            return None
        fingerprint, content_hash, status, record = row
        return RecordState(
            key=key,
            fingerprint=fingerprint,
            content_hash=content_hash,
            status=RecordStatus(status),
            record=None if record is None else Record.model_validate_json(record),
        )

    async def put(self, state: RecordState) -> None:
        connection = self._require_connection()
        values = (
            state.key.source,
            state.key.source_id,
            state.fingerprint,
            state.content_hash,
            state.status.value,
            None if state.record is None else state.record.model_dump_json(),
        )
        async with self._lock:
            await asyncio.to_thread(connection.execute, _UPSERT, values)

    async def keys(self, source: str) -> Sequence[RecordKey]:
        connection = self._require_connection()
        async with self._lock:
            rows = await asyncio.to_thread(lambda: connection.execute(_KEYS, (source,)).fetchall())
        return [RecordKey(source=source, source_id=source_id) for (source_id,) in rows]

    async def delete(self, key: RecordKey) -> None:
        connection = self._require_connection()
        async with self._lock:
            await asyncio.to_thread(connection.execute, _DELETE, (key.source, key.source_id))

    async def add_event(self, event: PipelineEvent) -> None:
        connection = self._require_connection()
        values = (event.run_id, event.model_dump_json())
        async with self._lock:
            await asyncio.to_thread(connection.execute, _ADD_EVENT, values)

    async def runs(self) -> Sequence[str]:
        connection = self._require_connection()
        async with self._lock:
            rows = await asyncio.to_thread(lambda: connection.execute(_RUNS).fetchall())
        return [run_id for (run_id,) in rows]

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        connection = self._require_connection()
        async with self._lock:
            rows = await asyncio.to_thread(
                lambda: connection.execute(_EVENTS, (run_id,)).fetchall()
            )
        return [EVENT_ADAPTER.validate_json(event) for (event,) in rows]

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError(f"{type(self).__name__} is not open: use `async with` first")
        return self._connection
