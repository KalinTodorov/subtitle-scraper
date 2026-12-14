"""Typed errors that name the Pipeline stage which failed.

The Pipeline wraps whatever a component raises in the error for its stage, with
the original as `__cause__`. Components may also raise these themselves.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from libai.core.events import Stage
from libai.core.models import EmbeddedChunk, EmbedderIdentity


class StageError(Exception):
    """A Pipeline stage failed. `stage` says which one."""

    stage: ClassVar[Stage]


class ConnectorError(StageError):
    stage = Stage.CONNECTOR


class ExtractionError(StageError):
    stage = Stage.EXTRACTION


class ChunkingError(StageError):
    stage = Stage.CHUNKING


class EmbeddingError(StageError):
    stage = Stage.EMBEDDING


class SinkError(StageError):
    stage = Stage.SINK


class EmbedderMismatchError(SinkError):
    """A vector index was asked to store or compare vectors from another embedder (ADR 0003).

    Vectors from different models are not comparable. Switching models means a
    new index, or emptying this one and ingesting everything again.
    """

    @classmethod
    def check(cls, bound: EmbedderIdentity, used: EmbedderIdentity, action: str) -> None:
        """Raise unless `used`, the embedder doing `action`, is the one the index is `bound` to."""
        if used != bound:
            raise cls(
                f"Cannot {action} with embedder {_name(used)}: this index holds vectors from"
                f" {_name(bound)}. Use a new index for the new embedder, or empty this one"
                " and ingest again (ADR 0003)."
            )

    @classmethod
    def check_write(
        cls, bound: EmbedderIdentity | None, chunks: Sequence[EmbeddedChunk]
    ) -> EmbedderIdentity:
        """The embedder of `chunks`, which must all share it, and match `bound` if it is set.

        A vector index calls this before writing anything, so a refused write
        neither binds an unbound index nor leaves part of a Record behind.
        """
        used = chunks[0].embedder
        for item in chunks:
            cls.check(used, item.embedder, "write")  # one Record, one embedder
        if bound is not None:
            cls.check(bound, used, "write")
        return used


def _name(identity: EmbedderIdentity) -> str:
    return f"{identity.provider}/{identity.model} ({identity.dimensions} dimensions)"


STAGE_ERRORS: dict[Stage, type[StageError]] = {
    error.stage: error
    for error in (ConnectorError, ExtractionError, ChunkingError, EmbeddingError, SinkError)
}
