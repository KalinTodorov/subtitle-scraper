"""Local embeddings with sentence-transformers.

Optional: `pip install libai[sentence-transformers]`.

The model runs on this machine, so nothing leaves it. The default,
multilingual-e5-small, is small (384 dimensions) and multilingual: a French
query finds an English Chunk.

E5 models were trained with "query: " before queries and "passage: " before
documents, and embed worse without them. The embedder adds them itself, so
callers pass plain text.
"""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Sequence
from typing import Any

from pydantic import PositiveInt

from libai.core import BaseComponent, ComponentConfig, EmbedderIdentity


class SentenceTransformerEmbedderConfig(ComponentConfig):
    #: A sentence-transformers model name on the Hugging Face Hub, or a local path.
    model: str = "intfloat/multilingual-e5-small"
    #: Texts given to the model at once. Larger is faster, until memory runs out.
    batch_size: PositiveInt = 32
    #: Put before each query. None: the prefix the model expects ("query: " for E5).
    query_prefix: str | None = None
    #: Put before each document. None: the prefix the model expects ("passage: " for E5).
    document_prefix: str | None = None


def _expected_prefixes(model: str) -> tuple[str, str]:
    """The (query, document) prefixes a model was trained with, as far as we know."""
    name = model.replace("\\", "/").rsplit("/", 1)[-1].lower()
    # The instruct variant wants an instruction before queries instead: configure it.
    if (name.startswith(("e5-", "multilingual-e5-"))) and "instruct" not in name:
        return "query: ", "passage: "
    return "", ""


class SentenceTransformerEmbedder(BaseComponent[SentenceTransformerEmbedderConfig]):
    """Embeds with a sentence-transformers model, loaded when the embedder is opened.

    Without the extra installed, building one raises ImportError, so a config
    naming it fails when the Pipeline is built rather than mid-run.
    """

    def __init__(self, config: SentenceTransformerEmbedderConfig) -> None:
        super().__init__(config)
        try:
            self._library: Any = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise ImportError(
                "the 'sentence_transformers' embedder needs sentence-transformers:"
                " pip install libai[sentence-transformers]"
            ) from exc
        query, document = _expected_prefixes(config.model)
        self._query_prefix = query if config.query_prefix is None else config.query_prefix
        self._document_prefix = (
            document if config.document_prefix is None else config.document_prefix
        )
        self._loaded: Any = None

    async def open(self) -> None:
        # Loading reads hundreds of megabytes (downloading them the first time).
        self._loaded = await asyncio.to_thread(self._library.SentenceTransformer, self.config.model)

    async def close(self) -> None:
        self._loaded = None

    @property
    def identity(self) -> EmbedderIdentity:
        return EmbedderIdentity(
            provider="sentence-transformers",
            model=self.config.model,
            dimensions=int(self._model.get_embedding_dimension()),
        )

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        prefixed = [self._document_prefix + text for text in texts]
        size = self.config.batch_size
        vectors: list[list[float]] = []
        # One thread hop per batch, so the event loop runs between batches.
        for start in range(0, len(prefixed), size):
            vectors.extend(await asyncio.to_thread(self._encode, prefixed[start : start + size]))
        return vectors

    async def embed_query(self, text: str) -> Sequence[float]:
        (vector,) = await asyncio.to_thread(self._encode, [self._query_prefix + text])
        return vector

    def count_tokens(self, text: str) -> int:
        """The tokens the model sees when it embeds `text` as a document.

        That includes the document prefix and the special tokens, which take up
        the model's sequence too: a Chunk of `max_seq_length` tokens fits whole.
        """
        encoded = self._model.tokenizer(self._document_prefix + text, verbose=False)
        return len(encoded["input_ids"])

    @property
    def _model(self) -> Any:
        if self._loaded is None:
            raise RuntimeError(f"{self!r} is not open: use it inside `async with`")
        return self._loaded

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, batch_size=self.config.batch_size, normalize_embeddings=True
        )
        return [[float(x) for x in vector] for vector in vectors]
