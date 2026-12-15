"""BatchingEmbedder: one call to the embedder for the texts of many concurrent Records.

When the Pipeline processes several Records at once, each one asks for its
Chunks' vectors on its own. Wrapped in a BatchingEmbedder, the embedder gets
those requests together: whatever texts are waiting go in one
`embed_documents` call, and each caller gets back only its own vectors.

It is a decorator (the pattern): an Embedder that wraps another, so neither the
Pipeline nor the embedder it wraps knows it is there.

Calls to the wrapped embedder never overlap. While one batch is being embedded,
the next one fills up with the requests that arrive meanwhile, so a slow
embedder gets larger batches rather than more calls at once.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from libai.core import Embedder, EmbedderIdentity

type Vectors = Sequence[Sequence[float]]


@dataclass(frozen=True)
class _Request:
    texts: Sequence[str]
    vectors: asyncio.Future[Vectors]


class BatchingEmbedder:
    """Wraps `inner`, gathering the texts of concurrent `embed_documents` calls into one."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self._waiting: list[_Request] = []
        self._drainer: asyncio.Task[None] | None = None
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> Self:
        stack = AsyncExitStack()
        if isinstance(self.inner, AbstractAsyncContextManager):
            await stack.enter_async_context(self.inner)
        self._stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        drainer, self._drainer = self._drainer, None
        if drainer is not None:
            drainer.cancel()
            await asyncio.gather(drainer, return_exceptions=True)
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

    @property
    def identity(self) -> EmbedderIdentity:
        return self.inner.identity

    async def embed_query(self, text: str) -> Sequence[float]:
        return await self.inner.embed_query(text)

    async def embed_documents(self, texts: Sequence[str]) -> Vectors:
        request = _Request(list(texts), asyncio.get_running_loop().create_future())
        self._waiting.append(request)
        if self._drainer is None or self._drainer.done():
            self._drainer = asyncio.create_task(self._drain())
        return await request.vectors

    async def _drain(self) -> None:
        """Embed what is waiting, batch after batch, until nothing is."""
        batch: list[_Request] = []
        try:
            while self._waiting:
                await asyncio.sleep(0)  # callers ready in this same moment join the batch
                batch, self._waiting = self._waiting, []
                await self._embed([request for request in batch if not request.vectors.done()])
        finally:
            # Cancelled (the embedder is closing): nobody may wait for ever.
            for request in [*batch, *self._waiting]:
                request.vectors.cancel()
            self._waiting = []

    async def _embed(self, batch: list[_Request]) -> None:
        """Embed a batch in one call; if that call fails, each request on its own.

        A request alone gets exactly what the embedder returned or raised, as if
        it had called the embedder itself. So when one Record's text is refused,
        only that Record fails, with the error it would have had unbatched.
        """
        if len(batch) == 1:
            await self._embed_alone(batch[0])
            return
        texts = [text for request in batch for text in request.texts]
        try:
            vectors = await self.inner.embed_documents(texts)
        except Exception:
            vectors = None
        if vectors is None or len(vectors) != len(texts):
            for request in batch:
                await self._embed_alone(request)
            return
        start = 0
        for request in batch:
            end = start + len(request.texts)
            if not request.vectors.done():
                request.vectors.set_result(vectors[start:end])
            start = end

    async def _embed_alone(self, request: _Request) -> None:
        if request.vectors.done():  # its caller was cancelled meanwhile
            return
        try:
            vectors = await self.inner.embed_documents(request.texts)
        except Exception as exc:
            if not request.vectors.done():
                request.vectors.set_exception(exc)
            return
        if not request.vectors.done():
            request.vectors.set_result(vectors)
