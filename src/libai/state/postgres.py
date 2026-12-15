"""A StateStore on Postgres, with the same behaviour as the SQLite one (ADR 0004).

Optional: `pip install libai[postgres]`, and a Postgres
(`docker compose up -d` starts one). Several machines can then share one state,
and it can live in the same database as the pgvector Sink.

Two tables, named from `prefix`: `{prefix}_record_state`, one row per Record,
and `{prefix}_run_event`, every event of every run as JSON, in the order added.
Both are created on `open` if missing.

Like the pgvector Sink, it uses a blocking psycopg connection from worker
threads, one call at a time, because psycopg's async mode cannot run on
Windows' default event loop. Each call commits on its own (autocommit), so if
a run stops halfway, the Records it finished stay done.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import Field, SecretStr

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

try:
    from psycopg import Connection, sql

    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

# Two processes opening a new store at once would race to create the same tables;
# an advisory lock, held until the transaction ends, makes them take turns.
_SCHEMA = """
SELECT pg_advisory_xact_lock(hashtext({lock}));
CREATE TABLE IF NOT EXISTS {record_state} (
    source       text NOT NULL,
    source_id    text NOT NULL,
    fingerprint  text,
    content_hash text NOT NULL,
    status       text NOT NULL,
    PRIMARY KEY (source, source_id)
);
-- The Record as JSON (ADR 0013); json, not jsonb, for the same reason as events.
ALTER TABLE {record_state} ADD COLUMN IF NOT EXISTS record json;
CREATE TABLE IF NOT EXISTS {run_event} (
    seq    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- the order events were added in
    run_id text NOT NULL,
    -- json, not jsonb: kept as written, while jsonb refuses a NUL character in any string
    event  json NOT NULL
);
CREATE INDEX IF NOT EXISTS {run_event_by_run} ON {run_event} (run_id, seq);
"""

_UPSERT = """
INSERT INTO {record_state} (source, source_id, fingerprint, content_hash, status, record)
VALUES (%s, %s, %s, %s, %s, %s::json)
ON CONFLICT (source, source_id) DO UPDATE SET
    fingerprint  = excluded.fingerprint,
    content_hash = excluded.content_hash,
    status       = excluded.status,
    record       = excluded.record
"""

_SELECT = """
SELECT fingerprint, content_hash, status, record::text FROM {record_state}
WHERE source = %s AND source_id = %s
"""

_KEYS = "SELECT source_id FROM {record_state} WHERE source = %s"

_DELETE = "DELETE FROM {record_state} WHERE source = %s AND source_id = %s"

_ADD_EVENT = "INSERT INTO {run_event} (run_id, event) VALUES (%s, %s::json)"

_RUNS = "SELECT run_id FROM {run_event} GROUP BY run_id ORDER BY MIN(seq)"

# As text, so the event is parsed from the JSON exactly as it was written.
_EVENTS = "SELECT event::text FROM {run_event} WHERE run_id = %s ORDER BY seq"


class PostgresStateStoreConfig(ComponentConfig):
    #: A libpq connection string, e.g. `postgresql://user:password@localhost:5432/libai`.
    #: Write `${PG_DSN}` in YAML so the password stays out of the file.
    dsn: SecretStr
    #: The start of both table names. Short enough that every name stays within
    #: Postgres' 63 characters.
    prefix: str = Field(default="libai", pattern=r"^[a-z_][a-z0-9_]{0,45}$")


class PostgresStateStore(BaseComponent[PostgresStateStoreConfig]):
    """Record state and run events in two Postgres tables.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: PostgresStateStoreConfig) -> None:
        super().__init__(config)
        if _missing is not None:
            raise ImportError(
                "the 'postgres' state store needs psycopg: pip install libai[postgres]"
            ) from _missing
        self._connection: Connection[Any] | None = None
        self._lock = asyncio.Lock()
        prefix = config.prefix
        self._names = {
            "lock": sql.Literal(f"libai state {prefix}"),
            "record_state": sql.Identifier(f"{prefix}_record_state"),
            "run_event": sql.Identifier(f"{prefix}_run_event"),
            "run_event_by_run": sql.Identifier(f"{prefix}_run_event_by_run"),
        }

    async def open(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._open)

    def _open(self) -> None:
        connection = Connection.connect(self.config.dsn.get_secret_value(), autocommit=True)
        try:
            with connection.transaction():
                connection.execute(self._sql(_SCHEMA))
        except BaseException:
            connection.close()
            raise
        self._connection = connection

    async def close(self) -> None:
        async with self._lock:  # after any call already waiting, not under it
            connection, self._connection = self._connection, None
            if connection is not None:
                await asyncio.to_thread(connection.close)

    async def get(self, key: RecordKey) -> RecordState | None:
        row = await self._run(
            lambda db: db.execute(self._sql(_SELECT), (key.source, key.source_id)).fetchone()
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
        values = (
            state.key.source,
            state.key.source_id,
            state.fingerprint,
            state.content_hash,
            state.status.value,
            None if state.record is None else state.record.model_dump_json(),
        )
        await self._run(lambda db: db.execute(self._sql(_UPSERT), values))

    async def keys(self, source: str) -> Sequence[RecordKey]:
        rows = await self._run(lambda db: db.execute(self._sql(_KEYS), (source,)).fetchall())
        return [RecordKey(source=source, source_id=source_id) for (source_id,) in rows]

    async def delete(self, key: RecordKey) -> None:
        await self._run(lambda db: db.execute(self._sql(_DELETE), (key.source, key.source_id)))

    async def add_event(self, event: PipelineEvent) -> None:
        values = (event.run_id, event.model_dump_json())
        await self._run(lambda db: db.execute(self._sql(_ADD_EVENT), values))

    async def runs(self) -> Sequence[str]:
        rows = await self._run(lambda db: db.execute(self._sql(_RUNS)).fetchall())
        return [run_id for (run_id,) in rows]

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        rows = await self._run(lambda db: db.execute(self._sql(_EVENTS), (run_id,)).fetchall())
        return [EVENT_ADAPTER.validate_json(event) for (event,) in rows]

    async def _run[T](self, work: Callable[[Connection[Any]], T]) -> T:
        """Run `work` on the connection in a worker thread, one call at a time."""
        async with self._lock:
            if self._connection is None:
                raise RuntimeError(f"{type(self).__name__} is not open: use `async with` first")
            return await asyncio.to_thread(work, self._connection)

    def _sql(self, template: str) -> sql.Composed:
        return sql.SQL(template).format(**self._names)
