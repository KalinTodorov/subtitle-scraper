"""End-to-end: a folder mixing text and PDF files, routed by MIME type from config."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from libai import build_pipeline
from libai.config import ConfigError
from libai.core import Stage

MIXED = Path(__file__).parent / "fixtures" / "mixed"  # rice.txt, report.pdf, chart.png


def make_config(index_path: Path) -> dict[str, object]:
    return {
        "sources": [{"type": "files", "name": "mixed", "path": str(MIXED), "pattern": "*"}],
        "extractor": {
            "type": "router",
            "routes": {"text/plain": {"type": "text"}, "application/pdf": {"type": "pdf"}},
        },
        "chunker": {"type": "fixed", "size": 120, "overlap": 20},
        "embedder": {"type": "fake", "dimensions": 512},
        "sinks": [{"type": "memory", "path": str(index_path)}],
        "state": {"type": "memory"},
    }


def test_pdf_chunks_are_found_with_the_page_they_came_from(tmp_path: Path) -> None:
    pipeline = build_pipeline(make_config(tmp_path / "index.json"))
    pipeline.run_sync()

    top = pipeline.search_sync("girls secondary school enrolment stipend", k=1)[0].chunk

    assert top.key.source_id == "report.pdf"
    assert top.position.page == 2
    assert "stipend" in top.text


def test_text_files_still_ingest_beside_pdfs(tmp_path: Path) -> None:
    pipeline = build_pipeline(make_config(tmp_path / "index.json"))
    pipeline.run_sync()

    top = pipeline.search_sync("boro rice harvest", k=1)[0].chunk

    assert top.key.source_id == "rice.txt"
    assert top.position.page is None


def test_an_unsupported_file_is_a_failed_record_and_the_rest_ingest(tmp_path: Path) -> None:
    report = build_pipeline(make_config(tmp_path / "index.json")).run_sync()

    assert report.ingested == 2
    [failure] = report.failed
    assert failure.key.source_id == "chart.png"
    assert failure.stage is Stage.EXTRACTION
    assert "image/png" in failure.reason


def test_a_missing_optional_extractor_fails_when_the_pipeline_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pymupdf", None)  # as if libai[pymupdf] were not installed
    config = make_config(tmp_path / "index.json")
    config["extractor"] = {"type": "router", "routes": {"application/pdf": {"type": "pymupdf"}}}

    with pytest.raises(ConfigError, match=r"libai\[pymupdf\]"):
        build_pipeline(config)
