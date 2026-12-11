"""A deterministic, dependency-free embedder for tests and local development.

It is a "hashing trick" bag-of-words: each word is hashed to one of
`dimensions` buckets with a +1/-1 sign, and the vector is L2-normalised. Texts
that share words get a positive cosine similarity, which is enough for search
to find a known sentence. It knows nothing about meaning.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from pydantic import PositiveInt

from libai.core import BaseComponent, ComponentConfig, EmbedderIdentity

_WORD = re.compile(r"\w+")


class FakeEmbedderConfig(ComponentConfig):
    dimensions: PositiveInt = 256


class FakeEmbedder(BaseComponent[FakeEmbedderConfig]):
    config_model = FakeEmbedderConfig

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(
            provider="fake", model="hashing-bow", dimensions=self.config.dimensions
        )

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> Sequence[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.config.dimensions
        for word in _WORD.findall(text.lower()):
            # A stable hash: Python's built-in hash() changes between processes.
            digest = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest())
            sign = 1.0 if digest & 1 else -1.0
            vector[(digest >> 1) % self.config.dimensions] += sign
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm else vector
