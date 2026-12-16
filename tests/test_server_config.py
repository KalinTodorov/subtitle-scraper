"""The `answerer:` section of libai.yaml, and where the OpenRouter key comes from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from libai import ConfigError, build_pipeline, load_config
from libai_server.config import build_answerer
from libai_server.openrouter import DEFAULT_MODEL, OpenRouterProvider

KEY = "sk-or-v1-very-secret"

PIPELINE: dict[str, Any] = {
    "sources": [{"type": "files", "name": "docs", "path": "."}],
    "extractor": {"type": "text"},
    "chunker": {"type": "fixed", "size": 100},
    "embedder": {"type": "fake"},
    "sinks": [{"type": "memory"}],
}


@pytest.fixture(autouse=True)
def no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def model_of(spec: dict[str, Any] | None, env_file: Path | None = None) -> str:
    answerer = build_answerer(spec, env_file=env_file)
    assert answerer is not None
    assert isinstance(answerer.provider, OpenRouterProvider)
    return answerer.provider.config.model


def test_the_library_keeps_the_answerer_section_for_the_server(tmp_path: Path) -> None:
    file = tmp_path / "libai.yaml"
    file.write_text(
        "sources: [{type: files, name: docs, path: .}]\n"
        "extractor: {type: text}\nchunker: {type: fixed, size: 100}\n"
        "embedder: {type: fake}\nsinks: [{type: memory}]\n"
        "answerer: {type: openrouter, model: qwen/qwen3-8b:free}\n"
    )
    config = load_config(file, env_file=None)

    assert config.answerer == {"type": "openrouter", "model": "qwen/qwen3-8b:free"}
    build_pipeline(config)  # and `libai ingest` still builds a Pipeline from it


def test_the_model_comes_from_the_section(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    assert model_of({"type": "openrouter", "model": "qwen/qwen3-8b:free"}) == "qwen/qwen3-8b:free"


def test_without_a_section_openrouter_answers_with_a_free_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    assert model_of(None) == DEFAULT_MODEL
    assert model_of({"model": "qwen/qwen3-8b:free"}) == "qwen/qwen3-8b:free", "type defaults"


def test_the_answerer_offers_the_section_models_starting_with_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    answerer = build_answerer({"model": "b", "models": ["a", "b"]}, env_file=None)
    assert answerer is not None and answerer.models == ("b", "a")
    default = build_answerer(None, env_file=None)
    assert default is not None and default.models[0] == DEFAULT_MODEL
    assert any("deepseek" in model for model in default.models)


def test_the_key_may_come_from_a_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"OPENROUTER_API_KEY={KEY}\n")
    assert model_of(None, env_file=env_file) == DEFAULT_MODEL


def test_without_a_key_there_is_no_answerer(tmp_path: Path) -> None:
    assert build_answerer(None, env_file=tmp_path / "missing.env") is None
    assert build_answerer({"model": "x:free"}, env_file=None) is None


def test_a_key_in_yaml_is_refused_without_repeating_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY") as caught:
        build_answerer({"type": "openrouter", "api_key": KEY})
    assert KEY not in str(caught.value)


def test_a_key_that_cannot_be_sent_is_refused_without_repeating_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "“sk-or-v1-zq7”")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY") as caught:
        build_answerer(None)
    assert "zq7" not in str(caught.value)


def test_a_bad_section_is_a_config_error_without_its_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    with pytest.raises(ConfigError, match="unknown"):
        build_answerer({"type": "nowhere"})
    with pytest.raises(ConfigError, match="token") as caught:
        build_answerer({"model": "m:free", "token": "hush-hush"})
    assert "hush-hush" not in str(caught.value)
