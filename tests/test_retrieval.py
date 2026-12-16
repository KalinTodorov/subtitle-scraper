"""The Retriever: a query becomes ranked SearchHits, apart from the Pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from test_filtered_search import Catalog

from libai import ConfigError, build_pipeline
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.config import RERANKERS
from libai.core import (
    Chunk,
    EmbeddedChunk,
    EmbedderIdentity,
    EmbedderMismatchError,
    FilterFields,
    GraphNode,
    Position,
    RecordKey,
    RelatedRecord,
    SearchFilters,
    SearchHit,
    SearchMode,
)
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.rerankers.fake import FakeReranker, FakeRerankerConfig
from libai.retrieval import RetrievalConfig, Retriever, SearchUnavailableError
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

TEXTS = {"roads": "Rural roads cut travel time.", "rice": "Boro rice harvest rose."}

FIXTURES = Path(__file__).parent / "fixtures" / "docs"


def search_config(index_path: Path) -> dict[str, object]:
    return {
        "sources": [{"type": "files", "name": "fixtures", "path": str(FIXTURES)}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 120, "overlap": 20},
        "embedder": {"type": "fake", "dimensions": 512},
        "sinks": [{"type": "memory", "path": str(index_path)}],
        "state": {"type": "memory"},
    }


async def fill(
    sink: MemorySink,
    embedder: FakeEmbedder,
    texts: dict[str, str],
    filters: dict[str, FilterFields] | None = None,
) -> None:
    """Write one Chunk per source id, embedded by `embedder`, into an open Sink."""
    for source_id, text in texts.items():
        [vector] = await embedder.embed_documents([text])
        chunk = Chunk(
            key=RecordKey(source="docs", source_id=source_id),
            ordinal=0,
            text=text,
            position=Position(start=0, end=len(text)),
            filters=(filters or {}).get(source_id, FilterFields()),
        )
        await sink.replace(
            chunk.key,
            [EmbeddedChunk(chunk=chunk, vector=tuple(vector), embedder=embedder.identity)],
        )


def write_snapshot(path: Path, texts: dict[str, str]) -> None:
    """Ingest `texts` into a path-backed Sink in its own loop, as a separate process would."""

    async def go() -> None:
        embedder = FakeEmbedder(FakeEmbedderConfig())
        sink = MemorySink(MemorySinkConfig(path=path))
        async with embedder, sink:
            await fill(sink, embedder, texts)

    asyncio.run(go())


class StoreOnly:
    """A Sink that only stores, as a graph does: the Retriever cannot search it."""

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        pass


class NoEmbedding:
    """An Embedder that fails if asked: keyword search must not need one."""

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(provider="none", model="none", dimensions=4)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        raise AssertionError("keyword search must not embed documents")

    async def embed_query(self, text: str) -> Sequence[float]:
        raise AssertionError("keyword search must not embed the query")


class Spy:
    """A Sink that searches by vector and by keyword over `inner`, noting what it was asked."""

    def __init__(self, inner: MemorySink) -> None:
        self.inner = inner
        self.asked: list[tuple[str, int, SearchFilters | None]] = []

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        await self.inner.replace(key, chunks)

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        self.asked.append(("semantic", k, filters))
        return await self.inner.search(vector, k, filters, embedder=embedder)

    async def search_text(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> Sequence[SearchHit]:
        self.asked.append(("keyword", k, filters))
        return await self.inner.search_text(query, k, filters)


class VectorOnly:
    """A Sink that searches by vector only, as a vector index without a keyword index."""

    def __init__(self, inner: MemorySink) -> None:
        self.inner = inner

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        await self.inner.replace(key, chunks)

    async def search(
        self,
        vector: Sequence[float],
        k: int,
        filters: SearchFilters | None = None,
        *,
        embedder: EmbedderIdentity,
    ) -> Sequence[SearchHit]:
        return await self.inner.search(vector, k, filters, embedder=embedder)


#: A project code in one Chunk; the query's other words are common to the rest.
GRANT_TEXTS = {
    "grant": "The committee approved P174921 yesterday.",
    "review-1": "The grant allocation review approved the budget.",
    "review-2": "A grant allocation review met on Tuesday.",
    "review-3": "The review of the grant allocation was brief.",
    "review-4": "Grant allocation review notes were filed.",
    "review-5": "The allocation review covered the grant.",
}
GRANT_QUERY = "grant allocation review P174921"


async def test_keyword_mode_answers_by_exact_words_without_embedding() -> None:
    sink = MemorySink(MemorySinkConfig())
    async with sink:
        await fill(sink, FakeEmbedder(FakeEmbedderConfig()), TEXTS)
        retriever = Retriever(embedder=NoEmbedding(), sinks=[sink])
        hits = await retriever.search("boro rice", k=5, mode=SearchMode.KEYWORD)

    assert [hit.chunk.key.source_id for hit in hits] == ["rice"]


async def test_keyword_mode_without_a_keyword_sink_says_it_cannot_search() -> None:
    retriever = Retriever(embedder=FakeEmbedder(FakeEmbedderConfig()), sinks=[StoreOnly()])

    with pytest.raises(SearchUnavailableError, match="keyword"):
        await retriever.search("rural roads", mode=SearchMode.KEYWORD)


async def test_an_exact_term_query_ranks_first_by_keyword_but_not_by_semantic() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        semantic = await retriever.search(GRANT_QUERY, k=6)
        keyword = await retriever.search(GRANT_QUERY, k=6, mode=SearchMode.KEYWORD)

    assert keyword[0].chunk.key.source_id == "grant", "the exact code wins by BM25"
    assert semantic[0].chunk.key.source_id != "grant", (
        "the bag-of-words embedder prefers the Chunks sharing the query's common words"
    )


async def test_pipeline_search_delegates_the_mode_to_its_retriever() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        pipeline = Pipeline(
            connectors=[Catalog()],
            extractor=TextExtractor(TextExtractorConfig()),
            chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
            embedder=embedder,
            sinks=[sink],
            state=MemoryStateStore(MemoryStateStoreConfig()),
        )
        async with pipeline:
            hits = await pipeline.search(GRANT_QUERY, k=6, mode=SearchMode.KEYWORD)

    assert hits[0].chunk.key.source_id == "grant"


async def test_a_query_ranks_the_chunk_that_shares_its_words_first() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        hits = await retriever.search("rural roads", k=5)

    assert [hit.chunk.key.source_id for hit in hits] == ["roads", "rice"]
    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert hits[0].score >= hits[1].score


def test_search_sync_opens_the_components_and_reads_a_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    write_snapshot(path, TEXTS)
    retriever = Retriever(
        embedder=FakeEmbedder(FakeEmbedderConfig()),
        sinks=[MemorySink(MemorySinkConfig(path=path))],
    )

    hits = retriever.search_sync("rural roads", k=5)

    assert hits[0].chunk.key.source_id == "roads", "the snapshot was loaded on open"


async def test_filters_narrow_the_hits_and_k_limits_them() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(
            sink,
            embedder,
            {"kenya": "Rural roads in Kenya.", "peru": "Rural roads in Peru."},
            filters={
                "kenya": FilterFields(country="Kenya"),
                "peru": FilterFields(country="Peru"),
            },
        )
        retriever = Retriever(embedder=embedder, sinks=[sink])

        both = await retriever.search("rural roads", k=5)
        kenya = await retriever.search(
            "rural roads", k=5, filters=SearchFilters(countries=["Kenya"])
        )
        top = await retriever.search("rural roads", k=1)

    assert {hit.chunk.key.source_id for hit in both} == {"kenya", "peru"}
    assert [hit.chunk.key.source_id for hit in kenya] == ["kenya"]
    assert len(top) == 1


async def test_no_searchable_sink_says_it_cannot_search() -> None:
    retriever = Retriever(embedder=FakeEmbedder(FakeEmbedderConfig()), sinks=[StoreOnly()])

    with pytest.raises(SearchUnavailableError, match="cannot search"):
        await retriever.search("rural roads")


async def test_an_index_bound_to_another_embedder_refuses_the_query() -> None:
    sink = MemorySink(MemorySinkConfig())
    writer = FakeEmbedder(FakeEmbedderConfig(dimensions=256))
    async with writer, sink:
        await fill(sink, writer, TEXTS)
        retriever = Retriever(
            embedder=FakeEmbedder(FakeEmbedderConfig(dimensions=16)), sinks=[sink]
        )

        with pytest.raises(EmbedderMismatchError, match="256 dimensions"):
            await retriever.search("rural roads")


async def test_pipeline_search_answers_through_its_injected_retriever() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    index = MemorySink(MemorySinkConfig())
    async with embedder, index:
        await fill(index, embedder, {"zebra": "A zebra crosses the plain."})
        pipeline = Pipeline(
            connectors=[Catalog()],
            extractor=TextExtractor(TextExtractorConfig()),
            chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
            embedder=FakeEmbedder(FakeEmbedderConfig()),
            sinks=[MemorySink(MemorySinkConfig())],  # empty: the Retriever's index has the zebra
            state=MemoryStateStore(MemoryStateStoreConfig()),
            retriever=Retriever(embedder=embedder, sinks=[index]),
        )
        async with pipeline:
            hits = await pipeline.search("zebra plain", k=5)

    assert [hit.chunk.key.source_id for hit in hits] == ["zebra"]


def test_the_factory_wires_a_retriever_from_the_retrieval_section(tmp_path: Path) -> None:
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": {}})

    assert isinstance(pipeline.retriever, Retriever)
    assert pipeline.retriever.embedder is pipeline.embedder
    assert pipeline.retriever.sinks == pipeline.sinks

    pipeline.run_sync()
    hits = pipeline.search_sync("boro rice harvest", k=1)
    assert hits[0].chunk.key.source_id == "rice.txt"


def test_leaving_out_the_retrieval_section_keeps_semantic_search(tmp_path: Path) -> None:
    pipeline = build_pipeline(search_config(tmp_path / "index.json"))

    assert isinstance(pipeline.retriever, Retriever)

    pipeline.run_sync()
    hits = pipeline.search_sync("boro rice harvest", k=1)
    assert hits[0].chunk.key.source_id == "rice.txt"


def test_an_unknown_retrieval_setting_is_rejected(tmp_path: Path) -> None:
    config = {**search_config(tmp_path / "index.json"), "retrieval": {"mod": "hybrid"}}

    with pytest.raises(ConfigError, match="retrieval"):
        build_pipeline(config)


# -- hybrid retrieval (Reciprocal Rank Fusion) -------------------------------


async def test_hybrid_mode_ranks_the_exact_term_and_the_shared_words_together() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        semantic = await retriever.search(GRANT_QUERY, k=2, mode=SearchMode.SEMANTIC)
        hybrid = await retriever.search(GRANT_QUERY, k=3, mode=SearchMode.HYBRID)

    found = [hit.chunk.key.source_id for hit in hybrid]
    assert "grant" in found, "keyword search brings in the exact code"
    assert semantic[0].chunk.key.source_id in found, "semantic search's best stays in"
    assert len(found) == len(set(found)) == 3


async def test_hybrid_is_the_default_when_a_sink_searches_by_keyword() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        default = await retriever.search(GRANT_QUERY, k=6)
        hybrid = await retriever.search(GRANT_QUERY, k=6, mode=SearchMode.HYBRID)

    assert retriever.default_mode is SearchMode.HYBRID
    assert default == hybrid


async def test_semantic_is_the_default_without_a_keyword_sink() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    inner = MemorySink(MemorySinkConfig())
    async with embedder, inner:
        await fill(inner, embedder, TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[VectorOnly(inner)])
        hits = await retriever.search("rural roads", k=5)

    assert retriever.default_mode is SearchMode.SEMANTIC
    assert [hit.chunk.key.source_id for hit in hits] == ["roads", "rice"]


async def test_hybrid_mode_without_a_keyword_sink_says_it_cannot_search() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    inner = MemorySink(MemorySinkConfig())
    async with embedder, inner:
        retriever = Retriever(embedder=embedder, sinks=[VectorOnly(inner)])

        with pytest.raises(SearchUnavailableError, match="keyword"):
            await retriever.search("rural roads", mode=SearchMode.HYBRID)


async def test_hybrid_asks_each_mode_for_its_configured_candidates_with_the_filters() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    spy = Spy(MemorySink(MemorySinkConfig()))
    filters = SearchFilters(sources=["docs"])
    async with embedder, spy.inner:
        await fill(spy.inner, embedder, GRANT_TEXTS)
        retriever = Retriever(
            embedder=embedder,
            sinks=[spy],
            config=RetrievalConfig(semantic_candidates=4, keyword_candidates=3),
        )
        hits = await retriever.search(GRANT_QUERY, k=2, filters=filters, mode=SearchMode.HYBRID)

    assert sorted(spy.asked) == [("keyword", 3, filters), ("semantic", 4, filters)]
    assert len(hits) == 2, "k limits the fused list"


async def test_hybrid_asks_for_at_least_k_candidates_from_each_mode() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    spy = Spy(MemorySink(MemorySinkConfig()))
    async with embedder, spy.inner:
        retriever = Retriever(
            embedder=embedder,
            sinks=[spy],
            config=RetrievalConfig(semantic_candidates=4, keyword_candidates=3),
        )
        await retriever.search(GRANT_QUERY, k=10, mode=SearchMode.HYBRID)

    assert sorted(spy.asked) == [("keyword", 10, None), ("semantic", 10, None)]


async def test_the_fusion_constant_comes_from_the_config() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, {"roads": "Rural roads cut travel time."})
        retriever = Retriever(embedder=embedder, sinks=[sink], config=RetrievalConfig(rrf_k=10))
        [hit] = await retriever.search("rural roads", k=5, mode=SearchMode.HYBRID)

    assert hit.score == pytest.approx(2 / 11), "first in both lists: 1/(10+1) twice"


def test_candidate_counts_and_the_fusion_constant_come_from_yaml(tmp_path: Path) -> None:
    retrieval = {"semantic_candidates": 30, "keyword_candidates": 15, "rrf_k": 40}
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": retrieval})

    assert isinstance(pipeline.retriever, Retriever)
    assert pipeline.retriever.config == RetrievalConfig(**retrieval)


@pytest.mark.parametrize(
    "retrieval",
    [{"semantic_candidates": 0}, {"keyword_candidates": -1}, {"rrf_k": -1}],
)
def test_impossible_retrieval_settings_are_rejected(
    tmp_path: Path, retrieval: dict[str, int]
) -> None:
    with pytest.raises(ConfigError, match="retrieval"):
        build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": retrieval})


def test_pipeline_search_defaults_to_hybrid_over_a_keyword_sink(tmp_path: Path) -> None:
    pipeline = build_pipeline(search_config(tmp_path / "index.json"))
    pipeline.run_sync()

    default = pipeline.search_sync("boro rice harvest", k=3)
    hybrid = pipeline.search_sync("boro rice harvest", k=3, mode=SearchMode.HYBRID)

    assert default == hybrid
    assert default[0].chunk.key.source_id == "rice.txt"


# -- reranking -----------------------------------------------------------------

#: Every Chunk holds "rice", so each mode finds all three; retrieval ranks "harvest" first,
#: since it says "rice" most often.
RICE_TEXTS = {
    "harvest": "Rice harvest: rice yields and rice prices.",
    "roads": "Rice reaches markets on rural roads.",
    "stocks": "Rice stocks were counted.",
}


class Favouring:
    """A Reranker that puts the Chunks holding `word` first, noting how many hits it got."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.given: list[int] = []

    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        self.given.append(len(hits))
        scored = [
            SearchHit(chunk=hit.chunk, score=float(self.word in hit.chunk.text.lower()))
            for hit in hits
        ]
        return sorted(scored, key=lambda hit: hit.score, reverse=True)[:k]


@pytest.mark.parametrize("mode", list(SearchMode))
async def test_a_reranker_puts_its_best_candidate_first_in_every_mode(mode: SearchMode) -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, RICE_TEXTS)
        plain = Retriever(embedder=embedder, sinks=[sink])
        reranked = Retriever(embedder=embedder, sinks=[sink], reranker=Favouring("roads"))
        before = await plain.search("rice", k=1, mode=mode)
        after = await reranked.search("rice", k=1, mode=mode)

    assert [hit.chunk.key.source_id for hit in before] == ["harvest"]
    assert [hit.chunk.key.source_id for hit in after] == ["roads"], (
        "the reranker reads past the k retrieval would have returned"
    )
    assert after[0].score == 1.0, "a reranked hit carries the reranker's score"


@pytest.mark.parametrize("mode", list(SearchMode))
async def test_the_reranker_gets_the_configured_number_of_candidates(mode: SearchMode) -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    reranker = Favouring("roads")
    async with embedder, sink:
        await fill(sink, embedder, RICE_TEXTS)
        retriever = Retriever(
            embedder=embedder,
            sinks=[sink],
            reranker=reranker,
            config=RetrievalConfig(rerank_candidates=2),
        )
        hits = await retriever.search("rice", k=1, mode=mode)
        await retriever.search("rice", k=3, mode=mode)

    assert reranker.given == [2, 3], "rerank_candidates of them, but never fewer than k"
    assert len(hits) == 1


def test_the_retrieval_section_can_name_a_reranker(tmp_path: Path) -> None:
    retrieval = {"rerank_candidates": 7, "reranker": {"type": "fake"}}
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": retrieval})

    assert isinstance(pipeline.retriever, Retriever)
    assert isinstance(pipeline.retriever.reranker, FakeReranker)
    assert pipeline.retriever.config.rerank_candidates == 7

    pipeline.run_sync()
    hits = pipeline.search_sync("rural roads markets", k=2)
    assert hits[0].chunk.key.source_id == "roads.txt"
    assert hits[0].score == 1.0, "the FakeReranker's score: every query word is in the Chunk"


def test_leaving_out_the_reranker_skips_reranking(tmp_path: Path) -> None:
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": {}})

    assert isinstance(pipeline.retriever, Retriever)
    assert pipeline.retriever.reranker is None


@pytest.mark.parametrize(
    "reranker",
    [{"type": "nonesuch"}, {"type": "fake", "modle": "x"}, {}],
    ids=["unknown type", "unknown key", "no type"],
)
def test_a_bad_reranker_section_is_rejected(tmp_path: Path, reranker: dict[str, str]) -> None:
    config = {**search_config(tmp_path / "index.json"), "retrieval": {"reranker": reranker}}

    with pytest.raises(ConfigError, match="reranker"):
        build_pipeline(config)


class MustBeOpen(FakeReranker):
    """A FakeReranker that refuses to rerank unless it has been opened."""

    opened = 0
    closed = 0

    async def open(self) -> None:
        MustBeOpen.opened += 1

    async def close(self) -> None:
        MustBeOpen.closed += 1

    async def rerank(self, query: str, hits: Sequence[SearchHit], k: int) -> Sequence[SearchHit]:
        assert MustBeOpen.opened > MustBeOpen.closed, "rerank before open"
        return await super().rerank(query, hits, k)


@pytest.fixture
def must_be_open() -> Iterator[str]:
    MustBeOpen.opened = MustBeOpen.closed = 0
    RERANKERS.register("must_be_open", FakeRerankerConfig, MustBeOpen)
    yield "must_be_open"
    RERANKERS.unregister("must_be_open")


def test_the_pipeline_opens_its_retrievers_reranker(tmp_path: Path, must_be_open: str) -> None:
    retrieval = {"reranker": {"type": must_be_open}}
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": retrieval})
    pipeline.run_sync()
    MustBeOpen.opened = MustBeOpen.closed = 0

    pipeline.search_sync("rural roads", k=1)

    assert (MustBeOpen.opened, MustBeOpen.closed) == (1, 1)


# -- which searches found each hit ---------------------------------------------


async def test_each_hit_says_which_searches_found_it() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink])
        semantic = await retriever.search(GRANT_QUERY, k=6, mode=SearchMode.SEMANTIC)
        keyword = await retriever.search("P174921", k=6, mode=SearchMode.KEYWORD)
        hybrid = await retriever.search("P174921 yesterday", k=6, mode=SearchMode.HYBRID)

    assert {hit.found_by for hit in semantic} == {frozenset({SearchMode.SEMANTIC})}
    assert {hit.found_by for hit in keyword} == {frozenset({SearchMode.KEYWORD})}
    found_by = {hit.chunk.key.source_id: hit.found_by for hit in hybrid}
    assert found_by["grant"] == {SearchMode.SEMANTIC, SearchMode.KEYWORD}, (
        "the only Chunk holding the code is found both ways"
    )
    assert found_by["review-1"] == {SearchMode.SEMANTIC}, (
        "a Chunk without the query's words is found by meaning alone"
    )


async def test_reranked_hits_still_say_which_searches_found_them() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        await fill(sink, embedder, GRANT_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink], reranker=Favouring("p174921"))
        hits = await retriever.search("P174921 yesterday", k=6, mode=SearchMode.HYBRID)

    assert hits[0].chunk.key.source_id == "grant" and hits[0].score == 1.0
    assert hits[0].found_by == {SearchMode.SEMANTIC, SearchMode.KEYWORD}
    assert {hit.found_by for hit in hits[1:]} == {frozenset({SearchMode.SEMANTIC})}


# -- choosing whether to rerank ----------------------------------------------


async def test_a_search_can_skip_the_configured_reranker() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    reranker = Favouring("roads")
    async with embedder, sink:
        await fill(sink, embedder, RICE_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink], reranker=reranker)
        plain = await retriever.search("rice", k=1, rerank=False)
        reranked = await retriever.search("rice", k=1, rerank=True)

    assert [hit.chunk.key.source_id for hit in plain] == ["harvest"]
    assert [hit.chunk.key.source_id for hit in reranked] == ["roads"]
    assert reranker.given == [len(RICE_TEXTS)], "only the search asking for it reranked"


async def test_asking_to_rerank_without_a_reranker_says_it_cannot() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        retriever = Retriever(embedder=embedder, sinks=[sink])
        with pytest.raises(SearchUnavailableError, match="no Reranker"):
            await retriever.search("rice", rerank=True)


async def test_pipeline_search_passes_the_rerank_choice_to_its_retriever() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    pipeline = Pipeline(
        connectors=[Catalog()],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=embedder,
        sinks=[sink],
        state=MemoryStateStore(MemoryStateStoreConfig()),
        retriever=Retriever(embedder=embedder, sinks=[sink], reranker=Favouring("roads")),
    )
    async with pipeline:
        await fill(sink, embedder, RICE_TEXTS)
        plain = await pipeline.search("rice", k=1, rerank=False)
        reranked = await pipeline.search("rice", k=1)

    assert [hit.chunk.key.source_id for hit in plain] == ["harvest"]
    assert [hit.chunk.key.source_id for hit in reranked] == ["roads"], "reranking by default"


# -- graph expansion -----------------------------------------------------------

#: Two Chunks hold the query's words; `port` is in the same Report as `roads`,
#: and `rice` is in none.
ROAD_TEXTS = {
    "roads": "Rural roads cut travel time to markets.",
    "port": "Port roads were paved.",
    "rice": "Boro rice harvest rose.",
}


def key(source_id: str) -> RecordKey:
    return RecordKey(source="docs", source_id=source_id)


class Graph:
    """An Expandable Sink: Records linked through shared nodes, noting what it was asked.

    `links` maps a pair of source ids to the node they share and its weight.
    """

    def __init__(self, links: dict[tuple[str, str], tuple[str, float]]) -> None:
        self.links = links
        self.asked: list[tuple[list[RecordKey], int]] = []

    async def replace(self, key: RecordKey, chunks: Sequence[EmbeddedChunk]) -> None:
        pass

    async def related(self, keys: Sequence[RecordKey], limit: int) -> Sequence[RelatedRecord]:
        self.asked.append((list(keys), limit))
        best: dict[RecordKey, RelatedRecord] = {}
        for (a, b), (report, weight) in self.links.items():
            for seed, other in ((key(a), key(b)), (key(b), key(a))):
                if seed in keys and other not in keys:
                    via = GraphNode(kind="Report", name=report)
                    found = RelatedRecord(key=other, seed=seed, via=via, weight=weight)
                    if other not in best or best[other].weight < weight:
                        best[other] = found
        return sorted(best.values(), key=lambda r: r.weight, reverse=True)[:limit]


def sources(hits: Sequence[SearchHit]) -> list[str]:
    return [hit.chunk.key.source_id for hit in hits]


@pytest.mark.parametrize("mode", list(SearchMode))
async def test_expansion_adds_the_related_records_after_the_hits(mode: SearchMode) -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    async with embedder, sink:
        await fill(sink, embedder, ROAD_TEXTS)
        retriever = Retriever(embedder=embedder, sinks=[sink, graph])
        plain = await retriever.search("rural roads markets", k=1, mode=mode)
        expanded = await retriever.search("rural roads markets", k=1, mode=mode, expand=True)

    assert sources(plain) == ["roads"]
    assert sources(expanded) == ["roads", "port"], "the k hits, then what the graph adds"
    assert expanded[0].related is None, "a hit the mode found"
    related = expanded[1].related
    assert related is not None and related.seed == key("roads")
    assert related.via == GraphNode(kind="Report", name="R1")
    assert expanded[1].found_by, "scored by the same mode, which says so"


async def test_expansion_starts_from_the_records_of_the_k_hits() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({})
    async with embedder, sink:
        await fill(sink, embedder, ROAD_TEXTS)
        retriever = Retriever(
            embedder=embedder, sinks=[sink, graph], config=RetrievalConfig(related_records=3)
        )
        await retriever.search("rural roads", k=2, mode=SearchMode.KEYWORD, expand=True)

    [(seeds, limit)] = graph.asked
    assert seeds == [key("roads"), key("port")]
    assert limit >= 3, "related_records of them, asked of the graph"


async def test_expansion_brings_at_most_related_records() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    texts = {"seed": "Rural roads.", **{f"r{i}": f"Roads number {i}." for i in range(4)}}
    graph = Graph({("seed", f"r{i}"): (f"R{i}", 1.0 / (i + 1)) for i in range(4)})
    async with embedder, sink:
        await fill(sink, embedder, texts)
        retriever = Retriever(
            embedder=embedder, sinks=[sink, graph], config=RetrievalConfig(related_records=2)
        )
        hits = await retriever.search("rural roads", k=1, mode=SearchMode.KEYWORD, expand=True)

    assert sources(hits) == ["seed", "r0", "r1"], "the strongest related Records, in order"


async def test_expansion_brings_one_chunk_per_related_record_its_best() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    async with embedder, sink:
        await fill(sink, embedder, {"roads": ROAD_TEXTS["roads"]})
        port = [
            Chunk(
                key=key("port"),
                ordinal=i,
                text=text,
                position=Position(start=0, end=len(text)),
            )
            for i, text in enumerate(["The port was dredged.", "Port roads were paved."])
        ]
        vectors = await embedder.embed_documents([chunk.text for chunk in port])
        await sink.replace(
            key("port"),
            [
                EmbeddedChunk(chunk=chunk, vector=tuple(vector), embedder=embedder.identity)
                for chunk, vector in zip(port, vectors, strict=True)
            ],
        )
        retriever = Retriever(embedder=embedder, sinks=[sink, graph])
        hits = await retriever.search("rural roads", k=1, mode=SearchMode.KEYWORD, expand=True)

    assert [(hit.chunk.key.source_id, hit.chunk.ordinal) for hit in hits] == [
        ("roads", 0),
        ("port", 1),
    ]


async def test_expansion_keeps_to_the_filters() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    kenya, peru = FilterFields(country="Kenya"), FilterFields(country="Peru")
    async with embedder, sink:
        await fill(sink, embedder, ROAD_TEXTS, {"roads": kenya, "port": peru})
        retriever = Retriever(embedder=embedder, sinks=[sink, graph])
        hits = await retriever.search(
            "rural roads", k=1, filters=SearchFilters(countries=["Kenya"]), expand=True
        )

    assert sources(hits) == ["roads"], "port is related, but in Peru"


async def test_expansion_skips_a_related_record_the_search_already_found() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    async with embedder, sink:
        await fill(sink, embedder, ROAD_TEXTS)
        reranker = Favouring("port")
        retriever = Retriever(embedder=embedder, sinks=[sink, graph], reranker=reranker)
        # The Reranker's candidates hold all three Records; only roads is a seed.
        hits = await retriever.search("rural roads", k=1, mode=SearchMode.SEMANTIC, expand=True)

    assert reranker.given == [3], "port among the candidates once, not again from the graph"
    assert sources(hits) == ["port"] and hits[0].related is None, "the mode found it"


async def test_reranking_ranks_the_expanded_hits_with_the_found_ones() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    texts = {"roads": ROAD_TEXTS["roads"], "port": "The port was dredged."}
    async with embedder, sink:
        await fill(sink, embedder, texts)
        retriever = Retriever(
            embedder=embedder,
            sinks=[sink, graph],
            reranker=Favouring("port"),
            config=RetrievalConfig(rerank_candidates=1),  # the mode alone finds only roads
        )
        hits = await retriever.search(
            "rural roads", k=1, mode=SearchMode.SEMANTIC, expand=True, rerank=True
        )

    assert sources(hits) == ["port"], "the Reranker's best of both, k of them"
    assert hits[0].related is not None, "and it still says what brought it in"
    assert hits[0].found_by == {SearchMode.SEMANTIC}


async def test_expanding_without_a_graph_says_it_cannot() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    async with embedder, sink:
        retriever = Retriever(embedder=embedder, sinks=[sink])
        with pytest.raises(SearchUnavailableError, match="cannot expand"):
            await retriever.search("rice", expand=True)


async def test_pipeline_search_passes_the_expand_choice_to_its_retriever() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    graph = Graph({("roads", "port"): ("R1", 0.5)})
    pipeline = Pipeline(
        connectors=[Catalog()],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=embedder,
        sinks=[sink, graph],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )
    async with pipeline:
        await fill(sink, embedder, ROAD_TEXTS)
        hits = await pipeline.search("rural roads markets", k=1, expand=True)

    assert sources(hits) == ["roads", "port"]


def test_related_records_comes_from_yaml(tmp_path: Path) -> None:
    retrieval = {"related_records": 8}
    pipeline = build_pipeline({**search_config(tmp_path / "index.json"), "retrieval": retrieval})

    assert isinstance(pipeline.retriever, Retriever)
    assert pipeline.retriever.config.related_records == 8


def test_no_related_records_is_rejected(tmp_path: Path) -> None:
    config = {**search_config(tmp_path / "index.json"), "retrieval": {"related_records": 0}}

    with pytest.raises(ConfigError, match="related_records"):
        build_pipeline(config)


def test_a_retriever_can_expand_only_with_a_graph() -> None:
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())

    assert not Retriever(embedder=embedder, sinks=[sink]).can_expand
    assert Retriever(embedder=embedder, sinks=[sink, Graph({})]).can_expand
