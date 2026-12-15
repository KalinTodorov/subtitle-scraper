"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline from config, run it, search it, and the
events a run sends its observers.
"""

from libai.config import ConfigError, build_pipeline, load_config
from libai.core import (
    EVENT_ADAPTER,
    ChunksIndexed,
    Observer,
    PipelineEvent,
    RecordFailed,
    RecordKey,
    RecordRemoved,
    RecordSkipped,
    RunFinished,
    RunStarted,
    SkipReason,
    Stage,
    StageError,
    StageStarted,
)
from libai.pipeline import Pipeline
from libai.report import RunReport

__all__ = [
    "EVENT_ADAPTER",
    "ChunksIndexed",
    "ConfigError",
    "Observer",
    "Pipeline",
    "PipelineEvent",
    "RecordFailed",
    "RecordKey",
    "RecordRemoved",
    "RecordSkipped",
    "RunFinished",
    "RunReport",
    "RunStarted",
    "SkipReason",
    "Stage",
    "StageError",
    "StageStarted",
    "build_pipeline",
    "load_config",
]
