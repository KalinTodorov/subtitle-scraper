"""The CLI: `libai ingest` then `libai search`, as two separate invocations."""

from pathlib import Path

import pytest

from libai.cli import main

FIXTURES = Path(__file__).parent / "fixtures" / "docs"


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "libai.yaml"
    path.write_text(
        f"""
sources:
  - type: files
    name: fixtures
    path: {FIXTURES.as_posix()}
extractor: {{type: text}}
chunker: {{type: fixed, size: 120, overlap: 20}}
embedder: {{type: fake, dimensions: 512}}
sinks:
  - type: memory
    path: {(tmp_path / "index.json").as_posix()}
""",
        encoding="utf-8",
    )
    return path


def test_ingest_then_search_shows_source_path_and_position(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(config_file)]) == 0
    assert "3 records" in capsys.readouterr().out

    assert main(["search", "--config", str(config_file), "-k", "2", "mountain villages"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("1.")
    assert "fixtures:roads.txt" in lines[0]
    assert "chars 0-120" in lines[0]
    assert "mountain villages" in lines[1]
    assert any(line.startswith("2.") for line in lines)


def test_bad_config_exits_with_an_error_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.yaml"

    assert main(["ingest", "--config", str(missing)]) == 2
    assert "nope.yaml" in capsys.readouterr().err


def test_second_ingest_reports_unchanged_records_as_skipped(
    config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = (tmp_path / "state" / "libai.db").as_posix()
    with config_file.open("a", encoding="utf-8") as config:
        config.write(f"state:\n  type: sqlite\n  path: {state}\n")

    assert main(["ingest", "--config", str(config_file)]) == 0
    assert "0 skipped" in capsys.readouterr().out

    assert main(["ingest", "--config", str(config_file)]) == 0
    out = capsys.readouterr().out
    assert "3 records: 0 ingested, 3 skipped (unchanged)" in out
    assert "0 removed" in out
