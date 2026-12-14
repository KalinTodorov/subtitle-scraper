"""Fixtures shared by the test files."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

#: Postgres with the pgvector extension, as docker-compose.yml runs it.
POSTGRES_IMAGE = "pgvector/pgvector:pg17"


@pytest.fixture(scope="session")
def dsn() -> Iterator[str]:
    """A throwaway Postgres in Docker, one for the whole session (needs Docker running)."""
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(POSTGRES_IMAGE, driver=None) as postgres:
        yield postgres.get_connection_url()
