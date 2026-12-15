"""BatchingEmbedder: texts from concurrent callers go to the embedder in one call."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from libai.core import EmbedderIdentity, EmbeddingError
from libai.embedders.batching import BatchingEmbedder
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig


class CountingEmbedder:
    """The fake embedder, keeping every list of texts it was asked to embed.

    A text containing "poison" makes the whole call fail, as a provider refuses
    a request when one of its texts is too long.
    """

    def __init__(self) -> None:
        self.fake = FakeEmbedder(FakeEmbedderConfig(dimensions=16))
        self.calls: list[list[str]] = []

    @property
    def identity(self) -> EmbedderIdentity:
        return self.fake.identity

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls.append(list(texts))
        await asyncio.sleep(0.01)  # a model or an API takes a while
        if any("poison" in text for text in texts):
            raise ValueError("a text was refused")
        return await self.fake.embed_documents(texts)

    async def embed_query(self, text: str) -> Sequence[float]:
        return await self.fake.embed_query(text)


async def test_concurrent_callers_share_one_call_and_each_gets_its_own_vectors() -> None:
    inner = CountingEmbedder()
    requests = [["rice harvest", "boro season"], ["school stipend"], ["road", "health post", "x"]]

    async with BatchingEmbedder(inner) as embedder:
        results = await asyncio.gather(*(embedder.embed_documents(texts) for texts in requests))

    assert len(inner.calls) == 1
    for texts, vectors in zip(requests, results, strict=True):
        assert vectors == await inner.fake.embed_documents(texts)


async def test_a_refused_text_fails_only_the_caller_that_sent_it() -> None:
    inner = CountingEmbedder()

    async with BatchingEmbedder(inner) as embedder:
        good, bad = await asyncio.gather(
            embedder.embed_documents(["rice harvest"]),
            embedder.embed_documents(["poison pill"]),
            return_exceptions=True,
        )

    assert isinstance(bad, ValueError)
    assert not isinstance(good, BaseException)
    assert good == await inner.fake.embed_documents(["rice harvest"])


async def test_requests_arriving_during_a_call_go_together_in_the_next_one() -> None:
    inner = CountingEmbedder()

    async with BatchingEmbedder(inner) as embedder:
        first = asyncio.create_task(embedder.embed_documents(["rice harvest"]))
        await asyncio.sleep(0.005)  # the first call is under way
        later = [embedder.embed_documents([text]) for text in ("school", "road")]
        await asyncio.gather(first, *later)

    assert inner.calls == [["rice harvest"], ["school", "road"]]


async def test_closing_the_embedder_fails_the_requests_still_waiting() -> None:
    embedder = BatchingEmbedder(CountingEmbedder())
    async with embedder:
        waiting = asyncio.create_task(embedder.embed_documents(["rice harvest"]))
        await asyncio.sleep(0.005)  # its call is under way when the embedder closes

    with pytest.raises(EmbeddingError, match="closed"):
        await waiting
