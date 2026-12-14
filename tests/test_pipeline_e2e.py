"""End-to-end: a folder of text files goes in, ranked Chunks come out."""

from pathlib import Path

import pytest

from libai import build_pipeline
from libai.core import EmbedderMismatchError, Stage

FIXTURES = Path(__file__).parent / "fixtures" / "docs"


def make_config(index_path: Path) -> dict[str, object]:
    return {
        "sources": [{"type": "files", "name": "fixtures", "path": str(FIXTURES)}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 120, "overlap": 20},
        "embedder": {"type": "fake", "dimensions": 512},
        "sinks": [{"type": "memory", "path": str(index_path)}],
        "state": {"type": "memory"},
    }


def test_ingested_folder_is_searchable(tmp_path: Path) -> None:
    pipeline = build_pipeline(make_config(tmp_path / "index.json"))

    summary = pipeline.run_sync()
    hits = pipeline.search_sync("travel time to the health post", k=3)

    assert summary.records == 3
    assert summary.chunks > 3
    top = hits[0].chunk
    assert top.key.source == "fixtures"
    assert top.key.source_id == "roads.txt"
    assert "health post" in top.text


def test_found_chunk_traces_back_to_its_position_in_the_file(tmp_path: Path) -> None:
    pipeline = build_pipeline(make_config(tmp_path / "index.json"))
    pipeline.run_sync()

    top = pipeline.search_sync("girls secondary school enrolment stipend", k=1)[0].chunk

    assert top.key.source_id == "nested/schools.txt"
    original = (FIXTURES / "nested" / "schools.txt").read_bytes().decode("utf-8")
    assert top.position.start is not None and top.position.end is not None
    assert original[top.position.start : top.position.end] == top.text


def test_index_survives_into_a_fresh_pipeline(tmp_path: Path) -> None:
    index_path = tmp_path / "index.json"
    build_pipeline(make_config(index_path)).run_sync()

    hits = build_pipeline(make_config(index_path)).search_sync("boro rice harvest", k=1)

    assert hits[0].chunk.key.source_id == "rice.txt"


def test_an_index_refuses_a_different_embedder(tmp_path: Path) -> None:
    index_path = tmp_path / "index.json"
    build_pipeline(make_config(index_path)).run_sync()
    other = make_config(index_path)
    other["embedder"] = {"type": "fake", "dimensions": 256}
    other["state"] = {"type": "memory"}  # so every file is written again
    pipeline = build_pipeline(other)

    with pytest.raises(EmbedderMismatchError, match="512 dimensions"):
        pipeline.search_sync("boro rice harvest", k=1)
    summary = pipeline.run_sync()
    assert summary.ingested == 0
    assert {failure.stage for failure in summary.failed} == {Stage.SINK}
