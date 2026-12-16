"""The search playground: ranked Chunks with filters, through HTTP as a browser would use it."""

from __future__ import annotations

import re
from collections.abc import Sequence

import pytest
from test_filtered_search import TEXT, make_pipeline
from test_server import browser

from libai import Pipeline, Retriever
from libai.core import EmbeddedChunk, RecordKey
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.rerankers.fake import FakeReranker, FakeRerankerConfig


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


# -- choosing the retrieval mode ---------------------------------------------


def found_by(page: str) -> list[str]:
    """What each result says found it, in order."""
    return re.findall(r'<span class="found-by">([^<]*)</span>', page)


def chosen(page: str) -> list[str]:
    """The modes the form's switch has selected."""
    return re.findall(r'<option value="(\w+)" selected>', page)


def reranking(pipeline: Pipeline) -> Pipeline:
    """`pipeline`, searching through a Retriever with the fake Reranker."""
    pipeline.retriever = Retriever(
        embedder=pipeline.embedder,
        sinks=pipeline.sinks,
        reranker=FakeReranker(FakeRerankerConfig()),
    )
    return pipeline


async def test_the_mode_switch_offers_every_mode_and_keeps_the_choice() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        page = (await client.get("/search", params={"q": "rural roads", "mode": "keyword"})).text

    assert re.findall(r'<option value="(\w+)"', page) == ["semantic", "keyword", "hybrid", "rerank"]
    assert chosen(page) == ["keyword"]


@pytest.mark.parametrize(
    ("mode", "label"),
    [
        ("semantic", "semantic"),
        ("keyword", "keyword"),
        ("hybrid", "semantic + keyword"),
        ("rerank", "semantic + keyword, reranked"),
    ],
)
async def test_each_hit_shows_which_searches_found_it(mode: str, label: str) -> None:
    pipeline = reranking(make_pipeline())
    async with browser(pipeline) as client:
        await pipeline.run()
        page = (await client.get("/search", params={"q": "rural roads", "mode": mode})).text

    assert found_by(page) == [label] * 4
    assert len(re.findall(r'<span class="score">\d\.\d{3}</span>', page)) == 4


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid", "rerank"])
async def test_filters_apply_in_every_mode(mode: str) -> None:
    pipeline = reranking(make_pipeline())
    async with browser(pipeline) as client:
        await pipeline.run()

        async def search(**params: str) -> set[str]:
            response = await client.get(
                "/search", params={"q": "rural roads", "mode": mode, **params}
            )
            return found(response.text)

        assert await search(country="Kenya") == {"kenya-en", "kenya-fr"}
        assert await search(language="French") == {"kenya-fr"}
        assert await search(document_type="Brief") == {"peru-en"}


async def test_reranking_without_a_reranker_says_so_on_the_page() -> None:
    pipeline = make_pipeline()
    async with browser(pipeline) as client:
        await pipeline.run()
        response = await client.get("/search", params={"q": "rural roads", "mode": "rerank"})

    assert response.status_code == 200
    assert "cannot rerank" in response.text and not found(response.text)


async def test_without_a_choice_the_switch_shows_the_pipelines_default() -> None:
    async with browser(make_pipeline()) as client:
        plain = (await client.get("/search")).text
    async with browser(reranking(make_pipeline())) as client:
        reranked = (await client.get("/search")).text

    assert chosen(plain) == ["hybrid"], "the memory Sink searches by keyword"
    assert chosen(reranked) == ["rerank"]


async def test_an_unknown_mode_is_refused() -> None:
    async with browser(make_pipeline()) as client:
        response = await client.get("/search", params={"q": "rural roads", "mode": "fuzzy"})

    assert response.status_code == 422
