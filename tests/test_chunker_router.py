"""The ChunkerRouter hands each Record to the chunker for its MIME type."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from libai.chunkers.router import ChunkerRouter
from libai.core import Chunk, ChunkingError, Content, Position, Record, Section
from libai.testing.contracts import make_record

CONTENT = Content(sections=(Section(text="Some text.", position=Position(start=0, end=10)),))


class Named:
    """A chunker that makes one Chunk holding its own name, and notes open and close."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[str] = []

    async def __aenter__(self) -> Named:
        self.calls.append("open")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.calls.append("close")

    async def chunk(self, record: Record, content: Content) -> Sequence[Chunk]:
        return [Chunk(key=record.key, ordinal=0, text=self.name, position=Position())]


def record_of(mime_type: str) -> Record:
    return make_record("doc").model_copy(update={"mime_type": mime_type})


async def chosen(router: ChunkerRouter, mime_type: str) -> str:
    (chunk,) = await router.chunk(record_of(mime_type), CONTENT)
    return chunk.text


async def test_routes_each_record_by_its_mime_type() -> None:
    router = ChunkerRouter({"text/plain": Named("text"), "application/pdf": Named("pdf")})

    assert await chosen(router, "text/plain; charset=utf-8") == "text"
    assert await chosen(router, "Application/PDF") == "pdf"


async def test_an_exact_route_wins_over_a_wildcard_route() -> None:
    router = ChunkerRouter({"text/*": Named("any text"), "text/csv": Named("csv")})

    assert await chosen(router, "text/csv") == "csv"
    assert await chosen(router, "text/markdown") == "any text"


async def test_a_record_no_route_takes_goes_to_the_default() -> None:
    router = ChunkerRouter({"application/pdf": Named("pdf")}, default=Named("default"))

    assert await chosen(router, "text/plain") == "default"


async def test_with_no_default_an_unrouted_record_is_a_chunking_error() -> None:
    router = ChunkerRouter({"application/pdf": Named("pdf")})

    with pytest.raises(ChunkingError, match="image/png"):
        await router.chunk(record_of("image/png"), CONTENT)


async def test_opening_the_router_opens_and_closes_its_chunkers() -> None:
    routed, default = Named("pdf"), Named("default")

    async with ChunkerRouter({"application/pdf": routed}, default=default):
        assert (routed.calls, default.calls) == (["open"], ["open"])

    assert (routed.calls, default.calls) == (["open", "close"], ["open", "close"])
