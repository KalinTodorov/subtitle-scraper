"""Typed errors that name the Pipeline stage which failed.

The Pipeline wraps whatever a component raises in the error for its stage, with
the original as `__cause__`. Components may also raise these themselves.
"""

from __future__ import annotations

from typing import ClassVar

from libai.core.events import Stage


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


STAGE_ERRORS: dict[Stage, type[StageError]] = {
    error.stage: error
    for error in (ConnectorError, ExtractionError, ChunkingError, EmbeddingError, SinkError)
}
