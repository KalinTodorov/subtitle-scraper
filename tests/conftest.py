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


#: Neo4j Community, as docker-compose.yml runs it.
NEO4J_IMAGE = "neo4j:5-community"


@pytest.fixture(scope="session")
def neo4j_server() -> Iterator[tuple[str, str, str]]:
    """A throwaway Neo4j in Docker, one for the whole session: (uri, user, password)."""
    from testcontainers.community.neo4j import Neo4jContainer

    with Neo4jContainer(NEO4J_IMAGE) as neo4j:
        yield neo4j.get_connection_url(), neo4j.username, neo4j.password
