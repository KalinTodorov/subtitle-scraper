"""The search playground: ranked Chunks with filters, through HTTP as a browser would use it."""

from __future__ import annotations

import re
from collections.abc import Sequence

from test_filtered_search import TEXT, make_pipeline
from test_server import browser

from libai.core import EmbeddedChunk, RecordKey
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig


def found(page: str) -> set[str]:
    """The source ids of the Records the results link to, in the inspector's URL shape."""
    return set(re.findall(r'href="/records/catalog/([^"]+)"', page))


async def test_search_ranks_chunks_with_source_position_and_score() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        page = (await client.get("/search", params={"q": "rural roads"})).text

    assert found(page) == {"kenya-en", "kenya-fr", "peru-en", "untagged"}
    assert f"chars 0-{len(TEXT)}" in page, "each result shows its Position"
    assert re.search(r"\d\.\d{3}", page), "and its score"
    assert "catalog:kenya-en" in page, "and its RecordKey"
    assert TEXT in page, "and the Chunk's text"


async def test_filters_narrow_the_results() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()

        async def search(**params: str) -> set[str]:
            response = await client.get("/search", params={"q": "rural roads", **params})
            return found(response.text)

        assert await search(country="Kenya") == {"kenya-en", "kenya-fr"}
        assert await search(language="French") == {"kenya-fr"}
        assert await search(document_type="Brief") == {"peru-en"}
        assert await search(country="Kenya, Peru", language="English") == {"kenya-en", "peru-en"}
        assert await search(country="Nowhere") == set()


async def test_k_limits_the_results() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        page = (await client.get("/search", params={"q": "rural roads", "k": 2})).text

    assert len(re.findall(r'<li class="hit">', page)) == 2


async def test_the_form_keeps_the_query_and_filters() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        page = (await client.get("/search", params={"q": "rural roads", "country": "Kenya"})).text

    assert 'value="rural roads"' in page and 'value="Kenya"' in page


async def test_an_empty_query_shows_the_form_without_searching() -> None:
    pipeline = make_pipeline()
    pipeline.sinks = (NotSearchable(),)  # searching would say so on the page
    async with browser(pipeline) as client:
        for query in ("", "   "):
            page = (await client.get("/search", params={"q": query})).text
            assert "<form" in page and "cannot search" not in page and not found(page)


class NotSearchable:
    """A Sink that only stores, as a graph does: the Pipeline cannot search it."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        pass


async def test_a_pipeline_that_cannot_search_says_so_on_the_page() -> None:
    pipeline = make_pipeline()
    pipeline.sinks = (NotSearchable(),)
    async with browser(pipeline) as client:
        response = await client.get("/search", params={"q": "rural roads"})

    assert response.status_code == 200
    assert "cannot search" in response.text and not found(response.text)


async def test_searching_with_another_embedder_says_so_on_the_page() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        pipeline.embedder = FakeEmbedder(FakeEmbedderConfig(dimensions=16))
        response = await client.get("/search", params={"q": "rural roads"})

    assert response.status_code == 200
    assert "Cannot search with embedder" in response.text and not found(response.text)


async def test_each_result_opens_its_record_in_the_inspector() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        page = (await client.get("/search", params={"q": "rural roads", "country": "Kenya"})).text
        links = re.findall(r'href="(/records/[^"]+)"', page)
        records = [await client.get(link) for link in links]

    assert len(links) == 2
    assert all(r.status_code == 200 for r in records)
    assert "Record <code>catalog:kenya-en</code>" in records[0].text + records[1].text
