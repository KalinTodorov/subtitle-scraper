"""A vector Sink on Postgres with pgvector.

Optional: `pip install libai[pgvector]`, and a Postgres with the pgvector
extension, 0.8 or later (`docker compose up -d` starts one).

Each Chunk is one row: its RecordKey, ordinal, text and Position, the filter
fields copied from its Record, and its vector. Search filters on those columns
and ranks by cosine distance in one SQL query.

Keyword search (`search_text`) reads the same rows. Postgres keeps each
Chunk's words in a generated `tsvector` column, so `replace` can never leave
stale keyword matches behind, and a GIN index finds the Chunks holding a query
word. They are ranked by BM25 in SQL, with the in-memory Sink's formula and
its statistics worked out over the Chunks the filters keep, because Postgres'
own `ts_rank` knows nothing of how rare a word is. Postgres splits words its own
way, though: `covid-19` is three words (`covid-19`, `covid`, `19`) where the
in-memory Sink sees two, so scores differ on such text. The text search configuration is
`simple`: lowercased words, no stemming and no stop words, whatever the
Document's language (see the learning log, ticket 33).

The table is bound to one embedder identity (ADR 0003). The first write records
it in `libai_indexes`, one row per table, and creates the table with a vector
column of exactly that many dimensions. From then on, a write or a query from
any other embedder raises EmbedderMismatchError, in this process or any later
one, even after every Chunk has been removed.

Filters and the HNSW index: an approximate index finds near vectors first and
filters them after, so a narrow filter could leave fewer than k hits. pgvector's
iterative scan keeps walking the graph until k rows pass, up to
`hnsw.max_scan_tuples` (20 000 by default): past that, a very narrow filter on
a very large table can still return fewer than k. pgvector cannot build an HNSW
index over more than 2000 dimensions, so a wider embedder's table has none and
every search scans it exactly.

psycopg's async mode cannot run on Windows' default event loop, so, like the
SQLite StateStore, this Sink uses a blocking connection from worker threads,
one call at a time. The methods the Pipeline calls stay async.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from pydantic import Field, SecretStr

from libai.core import (
    BaseComponent,
    Chunk,
    ComponentConfig,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    FilterFields,
    Position,
    RecordKey,
    SearchFilters,
    SearchHit,
)

try:
    from psycopg import Connection, sql

    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

# Two processes opening at once would race to create the same objects; an
# advisory lock, held until the transaction ends, makes them take turns.
_SCHEMA = """
SELECT pg_advisory_xact_lock(hashtext('libai_pgvector_schema'));
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS libai_indexes (  -- which embedder each table is bound to
    name       text PRIMARY KEY,
    provider   text NOT NULL,
    model      text NOT NULL,
    dimensions integer NOT NULL
);
-- How many words a tsvector holds, repeats counted: BM25's Chunk length.
-- Created once and never replaced: generated columns that call it are not
-- worked out again, so a new body would need a new name.
DO $$ BEGIN
    IF to_regprocedure('libai_word_count(tsvector)') IS NULL THEN
        CREATE FUNCTION libai_word_count(tsvector) RETURNS integer
        LANGUAGE sql IMMUTABLE PARALLEL SAFE
        AS 'SELECT coalesce(sum(cardinality(positions)), 0)::integer FROM unnest($1)';
    END IF;
END $$;
"""

_BIND = """
INSERT INTO libai_indexes (name, provider, model, dimensions) VALUES (%s, %s, %s, %s)
ON CONFLICT (name) DO NOTHING
"""

_BOUND = "SELECT provider, model, dimensions FROM libai_indexes WHERE name = %s"

_CHUNKS = """
CREATE TABLE IF NOT EXISTS {table} (
    source        text NOT NULL,
    source_id     text NOT NULL,
    ordinal       integer NOT NULL,
    text          text NOT NULL,
    position      jsonb NOT NULL,
    country       text,
    language      text,
    document_type text,
    date          date,
    embedding     vector({dimensions}) NOT NULL,
    PRIMARY KEY (source, source_id, ordinal)
)
"""

#: The widest vectors pgvector can build an HNSW index over.
_HNSW_MAX_DIMENSIONS = 2000

_HNSW = "CREATE INDEX IF NOT EXISTS {hnsw} ON {table} USING hnsw (embedding vector_cosine_ops)"

#: Keyword search's columns, generated from `text` so they always agree with it.
#: Added this way, not in the CREATE TABLE, so that a table made before keyword
#: search existed gets them too. For such a table, adding them rewrites it under
#: an exclusive lock: the first open after upgrading waits for that.
_KEYWORD_COLUMNS = """
ALTER TABLE {table}
    ADD COLUMN IF NOT EXISTS terms tsvector
        GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
    ADD COLUMN IF NOT EXISTS words integer
        GENERATED ALWAYS AS (libai_word_count(to_tsvector('simple', text))) STORED
"""

_KEYWORD_INDEX = "CREATE INDEX IF NOT EXISTS {gin} ON {table} USING gin (terms)"

_HAS_TERMS = """
SELECT 1 FROM pg_attribute
WHERE attrelid = to_regclass(%s) AND attname = 'terms' AND NOT attisdropped
"""

_DELETE = "DELETE FROM {table} WHERE source = %s AND source_id = %s"

_INSERT = """
INSERT INTO {table} (source, source_id, ordinal, text, position,
                     country, language, document_type, date, embedding)
VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s::vector)
"""

_SEARCH = """
SELECT source, source_id, ordinal, text, position, country, language, document_type, date,
       1 - (embedding <=> %(query)s::vector) AS score
FROM {table}
WHERE {where}
ORDER BY embedding <=> %(query)s::vector
LIMIT %(k)s
"""

#: Okapi BM25's usual defaults, as in the in-memory Sink.
_BM25_K1 = 1.2
_BM25_B = 0.75

# BM25 in one query. `query_words` are the query's words, parsed as the Chunks' are.
# `matching` joins them into an OR query the GIN index can answer, each lexeme
# quoted for tsquery so that none is parsed again. `corpus` counts the Chunks
# the filters keep and their average length; `occurrences` is each query word
# in each matching Chunk, with how often it appears there.
_SEARCH_TEXT = r"""
WITH query_words AS (
    SELECT lexeme FROM unnest(to_tsvector('simple', %(text)s))
),
matching AS (
    SELECT string_agg(
        '''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''', ' | '
    )::tsquery AS query
    FROM query_words
),
corpus AS (
    SELECT count(*)::float8 AS size, avg(words)::float8 AS average_length
    FROM {table} WHERE {where}
),
occurrences AS (
    SELECT source, source_id, ordinal, words, o.lexeme,
           cardinality(o.positions)::float8 AS frequency
    FROM {table}, matching, LATERAL unnest(terms) AS o
    WHERE terms @@ matching.query AND {where} AND o.lexeme IN (SELECT lexeme FROM query_words)
),
document_frequency AS (
    SELECT lexeme, count(*)::float8 AS df FROM occurrences GROUP BY lexeme
),
scored AS (
    SELECT o.source, o.source_id, o.ordinal,
           sum(
               ln(1 + (corpus.size - d.df + 0.5) / (d.df + 0.5))
               * o.frequency * (%(k1)s + 1)
               / (o.frequency
                  + %(k1)s * (1 - %(b)s + %(b)s * o.words / corpus.average_length))
           ) AS score
    FROM occurrences AS o JOIN document_frequency AS d USING (lexeme) CROSS JOIN corpus
    GROUP BY o.source, o.source_id, o.ordinal
)
SELECT c.source, c.source_id, c.ordinal, c.text, c.position,
       c.country, c.language, c.document_type, c.date, s.score
FROM scored AS s JOIN {table} AS c USING (source, source_id, ordinal)
ORDER BY s.score DESC, c.source, c.source_id, c.ordinal
LIMIT %(k)s
"""

_CHUNKS_OF = """
SELECT source, source_id, ordinal, text, position, country, language, document_type, date
FROM {table}
WHERE source = %s AND source_id = %s
ORDER BY ordinal
"""


class PgVectorSinkConfig(ComponentConfig):
    #: A libpq connection string, e.g. `postgresql://user:password@localhost:5432/libai`.
    #: Write `${PG_DSN}` in YAML so the password stays out of the file.
    dsn: SecretStr
    #: The table of Chunks. One table holds vectors from one embedder.
    table: str = Field(default="libai_chunks", pattern=r"^[a-z_][a-z0-9_]{0,57}$")


class PgVectorSink(BaseComponent[PgVectorSinkConfig]):
    """Chunks in a Postgres table, searched by cosine distance with metadata filters.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: PgVectorSinkConfig) -> None:
        super().__init__(config)
        if _missing is not None:
            raise ImportError(
                "the 'pgvector' sink needs psycopg: pip install libai[pgvector]"
            ) from _missing
        self._connection: Connection[Any] | None = None
        self._embedder: EmbedderIdentity | None = None  # None until the first write
        self._lock = asyncio.Lock()

    # -- the async face the Pipeline sees ---------------------------------------

    async def open(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._open)

    async def close(self) -> None:
        async with self._lock:  # after any call already waiting, not under it
            connection, self._connection = self._connection, None
            if connection is not None:
                await asyncio.to_thread(connection.close)

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        async with self._lock:
            await asyncio.to_thread(self._replace, key, chunks)

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        async with self._lock:
            return await asyncio.to_thread(
                self._search, vector, k, filters or SearchFilters(), embedder
            )

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best match `query`'s words by BM25, best first.

        As in the in-memory Sink, the statistics describe the Chunks `filters`
        keeps, and a Chunk holding none of the query's words is not a hit.
        """
        async with self._lock:
            return await asyncio.to_thread(self._search_text, query, k, filters or SearchFilters())

    async def chunks(self, key: RecordKey) -> Sequence[Chunk]:
        """The Chunks held for `key`, in ordinal order (`Inspectable`)."""
        async with self._lock:
            return await asyncio.to_thread(self._chunks, key)

    # -- the work, in a worker thread -------------------------------------------

    def _open(self) -> None:
        connection = Connection.connect(self.config.dsn.get_secret_value(), autocommit=True)
        try:
            with connection.transaction():
                connection.execute(_SCHEMA)
            self._connection = connection
            self._embedder = self._bound()
            if self._embedder is not None:
                self._ensure_keyword_columns()  # a table from before keyword search
        except BaseException:
            self._connection = None
            connection.close()
            raise

    def _replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        if chunks:
            used = EmbedderMismatchError.check_write(self._current_binding(), chunks)
            # Another process may have bound the table since we asked.
            EmbedderMismatchError.check(self._bind(used), used, "write")
        elif self._current_binding() is None:
            return  # no table yet, so nothing to remove
        db = self._db
        with db.transaction():  # the Record's old Chunks go and its new ones arrive at once
            db.execute(sql.SQL(_DELETE).format(table=self._table), (key.source, key.source_id))
            if chunks:
                with db.cursor() as cursor:
                    cursor.executemany(
                        sql.SQL(_INSERT).format(table=self._table), [_row(c) for c in chunks]
                    )

    def _chunks(self, key: RecordKey) -> list[Chunk]:
        if self._current_binding() is None:
            return []  # no table yet, so nothing held
        query = sql.SQL(_CHUNKS_OF).format(table=self._table)
        rows = self._db.execute(query, (key.source, key.source_id)).fetchall()
        return [_chunk(row) for row in rows]

    def _search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters,
        embedder: EmbedderIdentity,
    ) -> list[SearchHit]:
        bound = self._current_binding()
        if bound is None:
            return []  # nothing written yet, so nothing to compare with
        EmbedderMismatchError.check(bound, embedder, "search")
        where, params = _where(filters)
        query = sql.SQL(_SEARCH).format(table=self._table, where=where)
        db = self._db
        with db.transaction():
            # Filter while walking the HNSW graph, not after: otherwise a filter could
            # leave fewer than k hits although more Chunks match (pgvector 0.8).
            db.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = db.execute(query, {**params, "query": _vector(vector), "k": k}).fetchall()
        return [_hit(row) for row in rows]

    def _search_text(self, query: str, k: int, filters: SearchFilters) -> list[SearchHit]:
        if not query.strip() or self._current_binding() is None:
            return []  # no words to look for, or no table yet
        where, params = _where(filters)
        statement = sql.SQL(_SEARCH_TEXT).format(table=self._table, where=where)
        rows = self._db.execute(
            statement, {**params, "text": query, "k": k, "k1": _BM25_K1, "b": _BM25_B}
        ).fetchall()
        return [_hit(row) for row in rows]

    def _ensure_keyword_columns(self) -> None:
        """Give the table keyword search's columns and index, if it lacks them."""
        db = self._db
        if db.execute(_HAS_TERMS, (self.config.table,)).fetchone() is not None:
            return  # asked first: ALTER TABLE locks the table even when it changes nothing
        with db.transaction():
            db.execute(sql.SQL(_KEYWORD_COLUMNS).format(table=self._table))
            self._create_keyword_index()

    def _create_keyword_index(self) -> None:
        gin = sql.Identifier(f"{self.config.table}_terms")
        self._db.execute(sql.SQL(_KEYWORD_INDEX).format(gin=gin, table=self._table))

    # -- the embedder binding (ADR 0003) -----------------------------------------

    def _current_binding(self) -> EmbedderIdentity | None:
        """The bound embedder; while there is none, asked again each time.

        Another process may bind the table after this one opened it. Once
        bound, a table never changes embedder, so then the answer is kept.
        """
        if self._embedder is None:
            self._embedder = self._bound()
        return self._embedder

    def _bound(self) -> EmbedderIdentity | None:
        row = self._db.execute(_BOUND, (self.config.table,)).fetchone()
        if row is None:
            return None
        provider, model, dimensions = row
        return EmbedderIdentity(provider=provider, model=model, dimensions=dimensions)

    def _bind(self, embedder: EmbedderIdentity) -> EmbedderIdentity:
        """The embedder the table is bound to, binding it to `embedder` if it has none.

        Another process may bind the same table at the same moment: whichever
        row lands first wins, so the binding is read back rather than assumed.
        """
        if self._embedder is not None:
            return self._embedder
        db = self._db
        with db.transaction():
            db.execute(
                _BIND,
                (self.config.table, embedder.provider, embedder.model, embedder.dimensions),
            )
            bound = self._bound()
            if bound is None:  # cannot happen: the row was just inserted or already there
                raise RuntimeError(f"No embedder bound to {self.config.table}")
            db.execute(
                sql.SQL(_CHUNKS).format(table=self._table, dimensions=sql.Literal(bound.dimensions))
            )
            db.execute(sql.SQL(_KEYWORD_COLUMNS).format(table=self._table))
            self._create_keyword_index()
            if bound.dimensions <= _HNSW_MAX_DIMENSIONS:
                hnsw = sql.Identifier(f"{self.config.table}_hnsw")
                db.execute(sql.SQL(_HNSW).format(hnsw=hnsw, table=self._table))
        self._embedder = bound
        return bound

    @property
    def _db(self) -> Connection[Any]:
        if self._connection is None:
            raise RuntimeError(f"{type(self).__name__} is not open: use `async with` first")
        return self._connection

    @property
    def _table(self) -> sql.Identifier:
        return sql.Identifier(self.config.table)


# -- rows ----------------------------------------------------------------------------


def _row(item: EmbeddedChunk) -> tuple[Any, ...]:
    chunk, fields = item.chunk, item.chunk.filters
    return (
        chunk.key.source,
        chunk.key.source_id,
        chunk.ordinal,
        chunk.text,
        chunk.position.model_dump_json(),
        fields.country,
        fields.language,
        fields.document_type,
        fields.date,
        _vector(item.vector),
    )


def _hit(row: tuple[Any, ...]) -> SearchHit:
    *columns, score = row
    return SearchHit(chunk=_chunk(tuple(columns)), score=float(score))


def _chunk(row: tuple[Any, ...]) -> Chunk:
    source, source_id, ordinal, text, position, country, language, document_type, day = row
    return Chunk(
        key=RecordKey(source=source, source_id=source_id),
        ordinal=ordinal,
        text=text,
        position=Position.model_validate(position),
        filters=FilterFields(
            country=country, language=language, document_type=document_type, date=day
        ),
    )


def _vector(vector: Sequence[float]) -> str:
    """pgvector's text form, `[1.0,2.0]`; the SQL casts it to `vector`."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def _where(filters: SearchFilters) -> tuple[sql.Composable, dict[str, Any]]:
    """The WHERE clause for `filters`, and its parameters: TRUE if none is set."""
    clauses: list[sql.Composable] = [sql.SQL("TRUE")]
    params: dict[str, Any] = {}
    for column, allowed in (
        ("source", filters.sources),
        ("country", filters.countries),
        ("language", filters.languages),
        ("document_type", filters.document_types),
    ):
        if allowed:
            clauses.append(
                sql.SQL("{} = ANY({})").format(sql.Identifier(column), sql.Placeholder(column))
            )
            params[column] = list(allowed)
    if filters.records:
        clauses.append(
            sql.SQL(
                "(source, source_id) IN"
                " (SELECT * FROM unnest(%(record_sources)s::text[], %(record_ids)s::text[]))"
            )
        )
        params["record_sources"] = [key.source for key in filters.records]
        params["record_ids"] = [key.source_id for key in filters.records]
    if filters.date_from is not None:
        clauses.append(sql.SQL("date >= %(date_from)s"))
        params["date_from"] = filters.date_from
    if filters.date_to is not None:
        clauses.append(sql.SQL("date <= %(date_to)s"))
        params["date_to"] = filters.date_to
    return sql.SQL(" AND ").join(clauses), params
