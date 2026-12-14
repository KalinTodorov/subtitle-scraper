"""Typed errors that name the Pipeline stage which failed.

The Pipeline wraps whatever a component raises in the error for its stage, with
the original as `__cause__`. Components may also raise these themselves.
"""

from __future__ import annotations

from typing import ClassVar

from libai.core.events import Stage
from libai.core.models import EmbedderIdentity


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
    def check(cls, index: EmbedderIdentity, used: EmbedderIdentity, action: str) -> None:
        """Raise unless `used`, the embedder doing `action`, is the one `index` is bound to."""
        if used != index:
            raise cls(
                f"Cannot {action} with embedder {_name(used)}: this index holds vectors from"
                f" {_name(index)}. Use a new index for the new embedder, or empty this one"
                " and ingest again (ADR 0003)."
            )


def _name(identity: EmbedderIdentity) -> str:
    return f"{identity.provider}/{identity.model} ({identity.dimensions} dimensions)"


STAGE_ERRORS: dict[Stage, type[StageError]] = {
    error.stage: error
    for error in (ConnectorError, ExtractionError, ChunkingError, EmbeddingError, SinkError)
}
