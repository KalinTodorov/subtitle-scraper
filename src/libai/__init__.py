"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline from config, run it, search it.
"""

from libai.config import ConfigError, build_pipeline, load_config
from libai.pipeline import Pipeline, RunSummary

__all__ = ["ConfigError", "Pipeline", "RunSummary", "build_pipeline", "load_config"]
