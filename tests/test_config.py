"""The YAML factory: config in, wired Pipeline out, with secrets from env/.env."""

from pathlib import Path

import pytest

from libai.config import ConfigError, build_connector, build_pipeline, load_config
from libai.connectors.files import FileConnector
from libai.sinks.neo4j import Neo4jSink
from libai.sinks.pgvector import PgVectorSink
from libai.state.postgres import PostgresStateStore
from libai.state.sqlite import SqliteStateStore

YAML = """
sources:
  - type: files
    name: ${SOURCE_NAME}
    path: ${DOCS_DIR}/reports
extractor: {type: text}
chunker: {type: fixed, size: 200}
embedder: {type: fake}
sinks: [{type: memory}]
"""


def write_config(tmp_path: Path, text: str = YAML) -> Path:
    path = tmp_path / "libai.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def only_connector(config_path: Path, env_file: Path | None = None) -> FileConnector:
    pipeline = build_pipeline(load_config(config_path, env_file=env_file))
    (connector,) = pipeline.connectors
    assert isinstance(connector, FileConnector)
    return connector


def test_variables_are_read_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_NAME", "wb-reports")
    monkeypatch.setenv("DOCS_DIR", "/data")

    connector = only_connector(write_config(tmp_path))

    assert connector.config.name == "wb-reports"
    assert connector.config.path == Path("/data/reports")


def test_variables_fall_back_to_the_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCS_DIR", "/from-env")
    monkeypatch.delenv("SOURCE_NAME", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("SOURCE_NAME=from-dotenv\nDOCS_DIR=/ignored\n", encoding="utf-8")

    connector = only_connector(write_config(tmp_path), env_file=env_file)

    assert connector.config.name == "from-dotenv"
    assert connector.config.path == Path("/from-env/reports")  # the real environment wins


def test_missing_variable_is_named_in_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_NAME", "x")
    monkeypatch.delenv("DOCS_DIR", raising=False)

    with pytest.raises(ConfigError, match=r"DOCS_DIR"):
        load_config(write_config(tmp_path), env_file=None)


def test_unknown_component_type_lists_the_known_ones(tmp_path: Path) -> None:
    config = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")
    config = config.replace("{type: fake}", "{type: telepathy}")

    with pytest.raises(
        ConfigError,
        match=r"embedder: unknown type 'telepathy'"
        r" \(known: azure_openai, fake, openai, sentence_transformers\)",
    ):
        build_pipeline(write_config(tmp_path, config))


def test_misspelt_component_setting_is_rejected(tmp_path: Path) -> None:
    config = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")
    config = config.replace("size: 200", "sise: 200")

    with pytest.raises(ConfigError, match=r"(?s)chunker 'fixed'.*sise"):
        build_pipeline(write_config(tmp_path, config))


def test_a_pgvector_sink_takes_its_connection_string_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PG_DSN", "postgresql://libai:s3cret@localhost:5432/libai")
    config = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")
    config = config.replace(
        "sinks: [{type: memory}]", "sinks: [{type: pgvector, dsn: '${PG_DSN}', table: reports}]"
    )

    (sink,) = build_pipeline(write_config(tmp_path, config)).sinks

    assert isinstance(sink, PgVectorSink)
    assert sink.config.table == "reports"
    assert sink.config.dsn.get_secret_value().endswith("@localhost:5432/libai")
    assert "s3cret" not in repr(sink.config), "the password must not show up in logs"


def test_a_neo4j_sink_beside_a_vector_sink_takes_its_password_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "s3cret-graph")
    config = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")
    config = config.replace(
        "sinks: [{type: memory}]",
        "sinks: [{type: memory}, {type: neo4j, uri: 'bolt://localhost:7687',"
        " password: '${NEO4J_PASSWORD}'}]",
    )

    _, graph = build_pipeline(write_config(tmp_path, config)).sinks

    assert isinstance(graph, Neo4jSink)
    assert graph.config.user == "neo4j"
    assert graph.config.password.get_secret_value() == "s3cret-graph"
    assert "s3cret" not in repr(graph.config), "the password must not show up in logs"


def test_a_pgvector_table_name_must_be_a_plain_identifier(tmp_path: Path) -> None:
    config = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")
    config = config.replace(
        "sinks: [{type: memory}]", "sinks: [{type: pgvector, dsn: x, table: 'a; DROP TABLE b'}]"
    )

    with pytest.raises(ConfigError, match=r"sink 'pgvector'"):
        build_pipeline(write_config(tmp_path, config))


def test_the_state_store_backend_is_chosen_in_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PG_DSN", "postgresql://libai:s3cret@localhost:5432/libai")
    base = YAML.replace("${SOURCE_NAME}", "x").replace("${DOCS_DIR}", ".")

    sqlite = build_pipeline(
        write_config(tmp_path, base + f"state: {{type: sqlite, path: '{tmp_path / 's.db'}'}}\n")
    ).state
    postgres = build_pipeline(
        write_config(tmp_path, base + "state: {type: postgres, dsn: '${PG_DSN}', prefix: ingest}\n")
    ).state

    assert isinstance(sqlite, SqliteStateStore)
    assert isinstance(postgres, PostgresStateStore)
    assert postgres.config.prefix == "ingest"
    assert "s3cret" not in repr(postgres.config), "the password must not show up in logs"


def test_build_connector_makes_one_source_from_its_section(tmp_path: Path) -> None:
    connector = build_connector({"type": "files", "name": "docs", "path": str(tmp_path)})

    assert isinstance(connector, FileConnector) and connector.source == "docs"
    with pytest.raises(ConfigError, match="country"):
        build_connector({"type": "files", "path": str(tmp_path), "country": "Kenya"})


def test_a_source_types_config_model_names_its_settings() -> None:
    from libai import connector_config_model

    model = connector_config_model("files")

    assert model is not None and {"path", "pattern"} <= set(model.model_fields)
    assert connector_config_model("no-such-type") is None
