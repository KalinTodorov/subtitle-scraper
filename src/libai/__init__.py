"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline (or one Connector) from config, run it, search it, inspect
one Record and its neighbourhood in the graph, and the events a run sends its observers.
"""

from libai.config import ConfigError, PipelineConfig, build_connector, build_pipeline, load_config
from libai.core import (
    Chunk,
    ChunksIndexed,
    Connector,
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
from libai.pipeline import GraphUnavailableError, Pipeline
from libai.report import RunReport
from libai.retrieval import Retriever, SearchUnavailableError

__all__ = [
    "Chunk",
    "ChunksIndexed",
    "ConfigError",
    "Connector",
    "Content",
    "EmbedderMismatchError",
    "GraphLink",
    "GraphNode",
    "GraphUnavailableError",
    "Neighbourhood",
    "Observer",
    "Pipeline",
    "PipelineConfig",
    "PipelineEvent",
    "Position",
    "Record",
    "RecordFailed",
    "RecordInspection",
    "RecordKey",
    "RecordRemoved",
    "RecordSkipped",
    "RecordState",
    "Retriever",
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
    "build_connector",
    "build_pipeline",
    "load_config",
]
