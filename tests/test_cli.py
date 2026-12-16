"""The CLI: `libai ingest` then `libai search`, as two separate invocations."""

import asyncio
from pathlib import Path

import pytest
from test_filtered_search import Catalog
from test_retrieval import GRANT_QUERY, GRANT_TEXTS, ROAD_TEXTS, Graph, fill

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.cli import main
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig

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


def test_search_works_with_a_retrieval_section(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with config_file.open("a", encoding="utf-8") as config:
        config.write("retrieval: {}\n")

    assert main(["ingest", "--config", str(config_file)]) == 0
    capsys.readouterr()

    assert main(["search", "--config", str(config_file), "-k", "2", "mountain villages"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("1.")
    assert "fixtures:roads.txt" in lines[0]


@pytest.fixture
def keyword_config(tmp_path: Path) -> Path:
    """A folder where one file holds a project code and the rest share the query's other words."""
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, text in GRANT_TEXTS.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    path = tmp_path / "libai.yaml"
    path.write_text(
        f"""
sources: [{{type: files, name: grants, path: {folder.as_posix()}}}]
extractor: {{type: text}}
chunker: {{type: fixed, size: 200, overlap: 0}}
embedder: {{type: fake, dimensions: 512}}
sinks: [{{type: memory, path: {(tmp_path / "index.json").as_posix()}}}]
""",
        encoding="utf-8",
    )
    return path


def test_search_mode_keyword_ranks_the_exact_term_first(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(keyword_config)]) == 0
    capsys.readouterr()

    assert main(["search", "--config", str(keyword_config), "--mode", "keyword", GRANT_QUERY]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("1.")
    assert "grants:grant.txt" in lines[0], "the Chunk with the exact code ranks first"
    assert "chars 0-" in lines[0], "its Position"
    assert "P174921" in lines[1]


def test_search_mode_semantic_prefers_the_shared_words(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(keyword_config)]) == 0
    capsys.readouterr()

    assert main(["search", "--config", str(keyword_config), "--mode", "semantic", GRANT_QUERY]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert "grants:grant.txt" not in lines[0], "semantic search prefers the shared words"


def test_search_mode_hybrid_finds_the_exact_term_among_the_shared_words(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(keyword_config)]) == 0
    capsys.readouterr()

    assert (
        main(
            ["search", "--config", str(keyword_config), "--mode", "hybrid", "-k", "3", GRANT_QUERY]
        )
        == 0
    )

    hits = [line for line in capsys.readouterr().out.splitlines() if line[:1].isdigit()]
    assert len(hits) == 3
    assert any("grants:grant.txt" in line for line in hits), "keyword search brought it in"
    assert all("chars " in line for line in hits), "every fused hit keeps its Position"


def test_search_without_a_mode_is_hybrid_when_keyword_search_is_configured(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(keyword_config)]) == 0
    capsys.readouterr()

    assert main(["search", "--config", str(keyword_config), "--mode", "hybrid", GRANT_QUERY]) == 0
    hybrid = capsys.readouterr().out
    assert main(["search", "--config", str(keyword_config), GRANT_QUERY]) == 0

    assert capsys.readouterr().out == hybrid


def test_keyword_search_with_no_matching_word_says_no_results(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(keyword_config)]) == 0
    capsys.readouterr()

    assert main(["search", "--config", str(keyword_config), "--mode", "keyword", "aardvark"]) == 0

    assert "No results" in capsys.readouterr().out


def test_search_rejects_an_unknown_mode(
    keyword_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["search", "--config", str(keyword_config), "--mode", "fuzzy", "roads"])

    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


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


@pytest.fixture
def corrupt_config(tmp_path: Path) -> Path:
    """A folder of two good files and one that is not valid UTF-8, with SQLite state."""
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "corrupt.txt").write_bytes(b"\xff\xfe\xfa not utf-8")
    (folder / "rice.txt").write_text("Boro rice harvest rose.", encoding="utf-8")
    (folder / "roads.txt").write_text("Rural roads cut travel time.", encoding="utf-8")
    path = tmp_path / "libai.yaml"
    path.write_text(
        f"""
sources: [{{type: files, name: local, path: {folder.as_posix()}}}]
extractor: {{type: text}}
chunker: {{type: fixed, size: 120, overlap: 20}}
embedder: {{type: fake}}
sinks: [{{type: memory, path: {(tmp_path / "index.json").as_posix()}}}]
state: {{type: sqlite, path: {(tmp_path / "state.db").as_posix()}}}
""",
        encoding="utf-8",
    )
    return path


def test_a_failed_record_is_shown_and_the_exit_code_is_non_zero(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(corrupt_config)]) == 1

    out, err = capsys.readouterr()
    assert "3 records: 2 ingested" in out
    assert "1 failed" in out
    assert "local:rice.txt" in err and "local:roads.txt" in err, "progress for each Record"
    [failure] = [line for line in err.splitlines() if "local:corrupt.txt" in line]
    assert "extraction" in failure and "utf-8" in failure


def test_fail_fast_stops_at_the_first_failed_record(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest", "--config", str(corrupt_config), "--fail-fast"]) == 1

    out, err = capsys.readouterr()
    assert "local:rice.txt" not in err, "nothing after the corrupt file is processed"
    assert "stopped" in err and "extraction" in err
    assert "records:" not in out


def test_runs_lists_every_ingestion_run_oldest_first(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["ingest", "--config", str(corrupt_config)])
    main(["ingest", "--config", str(corrupt_config), "--fail-fast"])
    capsys.readouterr()

    assert main(["runs", "--config", str(corrupt_config)]) == 0

    first, second = capsys.readouterr().out.splitlines()
    assert "finished" in first and "3 records" in first and "1 failed" in first
    assert "stopped" in second and "extraction" in second


def test_runs_with_a_run_id_lists_that_run_s_events(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["ingest", "--config", str(corrupt_config)])
    capsys.readouterr()
    main(["runs", "--config", str(corrupt_config)])
    run_id = capsys.readouterr().out.split()[0]

    assert main(["runs", "--config", str(corrupt_config), run_id]) == 0

    out = capsys.readouterr().out
    assert "indexed  local:rice.txt" in out
    assert "FAILED   local:corrupt.txt at extraction" in out


def test_retry_reprocesses_only_a_run_s_failed_records_and_can_be_repeated(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["ingest", "--config", str(corrupt_config)])
    capsys.readouterr()
    main(["runs", "--config", str(corrupt_config)])
    run_id = capsys.readouterr().out.split()[0]
    (corrupt_config.parent / "docs" / "corrupt.txt").write_text("Fixed.", encoding="utf-8")

    assert main(["retry", "--config", str(corrupt_config), run_id]) == 0

    out, err = capsys.readouterr()
    assert "1 records: 1 ingested" in out
    assert "indexed  local:corrupt.txt" in err
    assert "local:rice.txt" not in err, "only the Failed Record is retried"

    assert main(["retry", "--config", str(corrupt_config), run_id]) == 0
    assert "1 records: 0 ingested, 1 skipped (unchanged)" in capsys.readouterr().out


def test_runs_shows_which_run_a_retry_retried(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["ingest", "--config", str(corrupt_config)])
    capsys.readouterr()
    main(["runs", "--config", str(corrupt_config)])
    run_id = capsys.readouterr().out.split()[0]

    assert main(["retry", "--config", str(corrupt_config), run_id]) == 1, "still failing"
    capsys.readouterr()
    main(["runs", "--config", str(corrupt_config)])

    _, retry = capsys.readouterr().out.splitlines()
    assert f"retry of {run_id}" in retry and "1 failed" in retry


def test_retry_of_an_unknown_run_exits_with_an_error(
    corrupt_config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["retry", "--config", str(corrupt_config), "no-such-run"]) == 1
    assert "no-such-run" in capsys.readouterr().err


def test_search_expand_says_what_brought_each_related_hit_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pipeline = expanding_pipeline()
    monkeypatch.setattr("libai.cli.build_pipeline", lambda path: pipeline)

    assert main(["search", "--expand", "-k", "1", "rural roads markets"]) == 0

    out = capsys.readouterr().out
    assert "1. " in out and "docs:roads" in out
    assert "2. " in out and "docs:port" in out
    assert "related to docs:roads through Report R1" in out


def test_search_expand_without_a_graph_says_it_cannot(
    config_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["search", "--config", str(config_file), "--expand", "roads"]) == 1

    assert "cannot expand" in capsys.readouterr().err


def expanding_pipeline() -> Pipeline:
    """A Pipeline over ROAD_TEXTS whose graph relates `port` to `roads` through Report R1."""
    embedder = FakeEmbedder(FakeEmbedderConfig())
    sink = MemorySink(MemorySinkConfig())
    asyncio.run(_filled(sink, embedder))
    return Pipeline(
        connectors=[Catalog()],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200, overlap=0)),
        embedder=embedder,
        sinks=[sink, Graph({("roads", "port"): ("R1", 0.5)})],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )


async def _filled(sink: MemorySink, embedder: FakeEmbedder) -> None:
    async with embedder, sink:
        await fill(sink, embedder, ROAD_TEXTS)
