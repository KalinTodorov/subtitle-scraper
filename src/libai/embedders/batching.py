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

If a combined call fails, each request in it is sent again on its own, so a
refused text fails only its own Record. That costs at most one call more than
not batching would have made: the failed one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from types import TracebackType

from libai.core import Embedder, EmbedderIdentity, EmbeddingError
from libai.core.routing import Composite

type Vectors = Sequence[Sequence[float]]


@dataclass(frozen=True)
class _Request:
    """One caller's texts, and the future its vectors (or its error) go into."""

    texts: Sequence[str]
    vectors: asyncio.Future[Vectors]

    @property
    def abandoned(self) -> bool:
        """Its caller was cancelled, so nobody waits for an answer."""
        return self.vectors.done()

    def resolve(self, vectors: Vectors) -> None:
        if not self.vectors.done():
            self.vectors.set_result(vectors)

    def reject(self, error: Exception) -> None:
        if not self.vectors.done():
            self.vectors.set_exception(error)


class BatchingEmbedder(Composite):
    """Wraps `inner`, gathering the texts of concurrent `embed_documents` calls into one.

    The Pipeline opens only this embedder, so it opens the one it wraps.
    """

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self._waiting: list[_Request] = []
        self._drainer: asyncio.Task[None] | None = None

    def children(self) -> Iterable[object]:
        return (self.inner,)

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
        await super().__aexit__(exc_type, exc, tb)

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
                await self._embed([request for request in batch if not request.abandoned])
        finally:
            # Cancelled because the embedder is closing: each caller gets an error,
            # so its Record becomes a Failed Record rather than vanishing.
            closed = EmbeddingError("the embedder closed before embedding these texts")
            for request in [*batch, *self._waiting]:
                request.reject(closed)
            self._waiting = []

    async def _embed(self, batch: list[_Request]) -> None:
        """Embed a batch in one call; if that call fails, each request on its own.

        A request alone gets exactly what the embedder returned or raised, as if
        it had called the embedder itself. So when one Record's text is refused,
        only that Record fails, with the error it would have had unbatched.
        """
        if len(batch) <= 1:
            for request in batch:
                await self._embed_alone(request)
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
            request.resolve(vectors[start:end])
            start = end

    async def _embed_alone(self, request: _Request) -> None:
        if request.abandoned:
            return
        try:
            vectors = await self.inner.embed_documents(request.texts)
        except Exception as exc:
            request.reject(exc)
            return
        request.resolve(vectors)
