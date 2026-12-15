"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline from config, run it, search it, inspect
one Record and its neighbourhood in the graph, and the events a run sends its observers.
"""

from libai.config import ConfigError, build_pipeline, load_config
from libai.core import (
    Chunk,
    ChunksIndexed,
    Content,
    EmbedderMismatchError,
    GraphLink,
    GraphNode,
    Neighbourhood,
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
    SearchFilters,
    SearchHit,
    Section,
    SinkHolding,
    SkipReason,
    Stage,
    StageStarted,
)
from libai.pipeline import GraphUnavailableError, Pipeline, SearchUnavailableError
from libai.report import RunReport

__all__ = [
    "Chunk",
    "ChunksIndexed",
    "ConfigError",
    "Content",
    "EmbedderMismatchError",
    "GraphLink",
    "GraphNode",
    "GraphUnavailableError",
    "Neighbourhood",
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
    "SearchFilters",
    "SearchHit",
    "SearchUnavailableError",
    "Section",
    "SinkHolding",
    "SkipReason",
    "Stage",
    "StageStarted",
    "build_pipeline",
    "load_config",
]
