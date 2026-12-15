"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline from config, run it, search it, inspect
one Record, and the events a run sends its observers.
"""

from libai.config import ConfigError, build_pipeline, load_config
from libai.core import (
    Chunk,
    ChunksIndexed,
    Content,
    Observer,
    PipelineEvent,
    Position,
    Record,
    RecordFailed,
    RecordInspection,
    RecordKey,
    RecordRemoved,
    RecordSkipped,
    RecordState,
    RunFinished,
    RunStarted,
    Section,
    SinkHolding,
    SkipReason,
    Stage,
    StageStarted,
)
from libai.pipeline import Pipeline
from libai.report import RunReport

__all__ = [
    "Chunk",
    "ChunksIndexed",
    "ConfigError",
    "Content",
    "Observer",
    "Pipeline",
    "PipelineEvent",
    "Position",
    "Record",
    "RecordFailed",
    "RecordInspection",
    "RecordKey",
    "RecordRemoved",
    "RecordSkipped",
    "RecordState",
    "RunFinished",
    "RunReport",
    "RunStarted",
    "Section",
    "SinkHolding",
    "SkipReason",
    "Stage",
    "StageStarted",
    "build_pipeline",
    "load_config",
]
