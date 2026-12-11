"""LibAI: turn Sources into traceable, retrievable Chunks for RAG.

The public API: build a Pipeline from config, run it, search it.
"""

from libai.config import ConfigError, build_pipeline, load_config
from libai.pipeline import Pipeline
from libai.report import RunReport

__all__ = ["ConfigError", "Pipeline", "RunReport", "build_pipeline", "load_config"]
