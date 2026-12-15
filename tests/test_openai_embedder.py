"""The OpenAI and Azure OpenAI Embedders, against a fake embeddings API (no network).

The fake speaks the embeddings endpoint's JSON over `httpx.MockTransport`, so
every request the embedder makes passes through `FakeEmbeddingsApi.handle`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import ClassVar

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from libai import build_pipeline
from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.connectors.files import FileConnector, FileConnectorConfig
from libai.core import Embedder, EmbedderIdentity, EmbedderMismatchError, EmbeddingError
from libai.embedders.openai import (
    AzureOpenAIEmbedder,
    AzureOpenAIEmbedderConfig,
    OpenAIEmbedder,
    OpenAIEmbedderConfig,
)
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.pipeline import Pipeline
from libai.sinks.memory import MemorySink, MemorySinkConfig
from libai.state.memory import MemoryStateStore, MemoryStateStoreConfig
from libai.testing import EmbedderContract

KEY = "sk-test-0123456789abcdef"


def vector_for(text: str, dimensions: int) -> list[float]:
    """A deterministic stand-in for a model's vector: each text gets its own."""
    digest = hashlib.sha256(text.encode()).digest()
    return [digest[i % len(digest)] / 255 + i for i in range(dimensions)]


class FakeEmbeddingsApi:
    """Answers embeddings requests; `failures` are answered first, one per request."""

    #: Each model's full dimensions, as the real API returns them.
    MODELS: ClassVar[dict[str, int]] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.failures: list[httpx.Response] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def bodies(self) -> list[dict[str, object]]:
        return [json.loads(request.content) for request in self.requests]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.failures:
            return self.failures.pop(0)
        body = json.loads(request.content)
        dimensions = body.get("dimensions", self.MODELS[body["model"]])
        data = [
            {"object": "embedding", "index": i, "embedding": vector_for(text, dimensions)}
            for i, text in enumerate(body["input"])
        ]
        data.reverse()  # the API does not promise order: the embedder sorts by `index`
        return httpx.Response(200, json={"object": "list", "data": data, "model": body["model"]})


class Sleeps:
    """Stands in for asyncio.sleep: records each wait instead of waiting."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def openai(
    api: FakeEmbeddingsApi, sleeps: Sleeps | None = None, **settings: object
) -> OpenAIEmbedder:
    config = OpenAIEmbedderConfig.model_validate({"api_key": KEY, **settings})
    return OpenAIEmbedder(config, transport=api.transport, sleep=sleeps or Sleeps())


def error(status: int, message: str = "slow down", **headers: str) -> httpx.Response:
    body = {"error": {"message": message, "type": "error", "code": None}}
    return httpx.Response(status, json=body, headers=headers)


class TestOpenAIEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        return openai(FakeEmbeddingsApi(), batch_size=2)


async def test_documents_are_sent_in_batches_of_the_configured_size() -> None:
    api = FakeEmbeddingsApi()
    texts = [f"sentence number {n}" for n in range(5)]

    async with openai(api, batch_size=2) as embedder:
        vectors = await embedder.embed_documents(texts)

    assert [body["input"] for body in api.bodies()] == [texts[0:2], texts[2:4], texts[4:5]]
    assert [list(v) for v in vectors] == [vector_for(text, 1536) for text in texts]


async def test_asks_for_fewer_dimensions_when_configured() -> None:
    api = FakeEmbeddingsApi()

    async with openai(api, model="text-embedding-3-large", dimensions=256) as embedder:
        vector = await embedder.embed_query("rice harvest")

    (body,) = api.bodies()
    assert body == {"model": "text-embedding-3-large", "input": ["rice harvest"], "dimensions": 256}
    assert len(vector) == 256
    assert embedder.identity == EmbedderIdentity(
        provider="openai", model="text-embedding-3-large", dimensions=256
    )


async def test_sends_the_key_as_a_bearer_token_to_the_configured_base_url() -> None:
    api = FakeEmbeddingsApi()

    async with openai(api, base_url="https://proxy.example/v1/") as embedder:
        await embedder.embed_query("rice harvest")

    (request,) = api.requests
    assert str(request.url) == "https://proxy.example/v1/embeddings"
    assert request.headers["Authorization"] == f"Bearer {KEY}"


def test_a_model_of_unknown_dimensions_must_state_them() -> None:
    with pytest.raises(ValidationError, match="set `dimensions`"):
        OpenAIEmbedderConfig.model_validate({"api_key": KEY, "model": "my-finetune"})


async def test_a_rate_limited_request_is_retried_after_the_wait_the_api_asks_for() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    api.failures = [error(429, **{"retry-after": "2"}), error(429, **{"retry-after-ms": "250"})]

    async with openai(api, sleeps) as embedder:
        vector = await embedder.embed_query("rice harvest")

    assert list(vector) == vector_for("rice harvest", 1536)
    assert len(api.requests) == 3
    assert sleeps.seconds == [2.0, 0.25]


async def test_without_a_retry_after_the_wait_doubles_with_jitter() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    api.failures = [error(429), error(503), error(500)]

    async with openai(api, sleeps, backoff=1.0) as embedder:
        await embedder.embed_query("rice harvest")

    first, second, third = sleeps.seconds
    assert 0.5 <= first <= 1.0
    assert 1.0 <= second <= 2.0
    assert 2.0 <= third <= 4.0


async def test_a_dropped_connection_is_retried() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    handle = api.handle
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return handle(request)

    config = OpenAIEmbedderConfig(api_key=SecretStr(KEY))
    async with OpenAIEmbedder(
        config, transport=httpx.MockTransport(flaky), sleep=sleeps
    ) as embedder:
        await embedder.embed_query("rice harvest")

    assert calls == 2
    assert len(sleeps.seconds) == 1


async def test_gives_up_after_max_retries_with_an_embedding_error() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    api.failures = [error(429, "Rate limit reached for requests")] * 4

    async with openai(api, sleeps, max_retries=3) as embedder:
        with pytest.raises(EmbeddingError, match=r"HTTP 429.*Rate limit reached"):
            await embedder.embed_query("rice harvest")

    assert len(api.requests) == 4
    assert len(sleeps.seconds) == 3


async def test_a_request_the_api_refuses_is_not_retried() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    api.failures = [error(400, "This model's maximum context length is 8192 tokens")]

    async with openai(api, sleeps) as embedder:
        with pytest.raises(EmbeddingError, match=r"HTTP 400.*maximum context length"):
            await embedder.embed_query("rice harvest")

    assert len(api.requests) == 1
    assert sleeps.seconds == []


async def test_the_api_key_appears_in_no_repr_log_or_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    api = FakeEmbeddingsApi()
    api.failures = [
        error(429, f"Rate limited for key {KEY}"),
        error(401, f"Incorrect API key provided: {KEY}"),
    ]

    async with openai(api) as embedder:
        with pytest.raises(EmbeddingError) as raised:
            await embedder.embed_query("rice harvest")

    assert "HTTP 401" in str(raised.value)
    shown = [repr(embedder), repr(embedder.config), str(raised.value), caplog.text]
    assert caplog.records, "the retry was logged"
    for text in shown:
        assert KEY not in text


def azure(api: FakeEmbeddingsApi, **settings: object) -> AzureOpenAIEmbedder:
    config = AzureOpenAIEmbedderConfig.model_validate(
        {
            "api_key": KEY,
            "endpoint": "https://my-resource.openai.azure.com/",
            "deployment": "embeddings-prod",
            **settings,
        }
    )
    return AzureOpenAIEmbedder(config, transport=api.transport, sleep=Sleeps())


class TestAzureOpenAIEmbedder(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> Embedder:
        return azure(FakeEmbeddingsApi(), batch_size=2)


async def test_azure_posts_to_the_deployment_with_an_api_key_header() -> None:
    api = FakeEmbeddingsApi()

    async with azure(api, api_version="2024-10-21") as embedder:
        await embedder.embed_query("rice harvest")

    (request,) = api.requests
    assert str(request.url) == (
        "https://my-resource.openai.azure.com/openai/deployments/embeddings-prod/embeddings"
        "?api-version=2024-10-21"
    )
    assert request.headers["api-key"] == KEY
    assert "Authorization" not in request.headers


def test_azure_names_the_model_behind_the_deployment_in_its_identity() -> None:
    # A deployment's name is chosen freely; the vectors are the deployed model's.
    embedder = azure(FakeEmbeddingsApi(), model="text-embedding-3-large", dimensions=1024)

    assert embedder.identity == EmbedderIdentity(
        provider="openai", model="text-embedding-3-large", dimensions=1024
    )


def pipeline_over(folder: Path, index: Path, embedder: Embedder) -> Pipeline:
    return Pipeline(
        connectors=[FileConnector(FileConnectorConfig(name="docs", path=folder))],
        extractor=TextExtractor(TextExtractorConfig()),
        chunker=FixedSizeChunker(FixedSizeChunkerConfig(size=200)),
        embedder=embedder,
        sinks=[MemorySink(MemorySinkConfig(path=index))],
        state=MemoryStateStore(MemoryStateStoreConfig()),
    )


async def test_an_index_built_with_another_model_refuses_it_loudly(tmp_path: Path) -> None:
    (tmp_path / "rice.txt").write_text("The boro rice harvest rose.", encoding="utf-8")
    index, api = tmp_path / "index.json", FakeEmbeddingsApi()
    small = openai(api, model="text-embedding-3-small")
    large = openai(api, model="text-embedding-3-large")
    shortened = openai(api, model="text-embedding-3-small", dimensions=512)
    await pipeline_over(tmp_path, index, small).run()

    for other in (large, shortened):
        with pytest.raises(EmbedderMismatchError, match="openai/text-embedding-3-small"):
            await pipeline_over(tmp_path, index, other).search("rice harvest")
    assert len(await pipeline_over(tmp_path, index, small).search("rice harvest")) == 1


def test_the_config_names_openai_with_the_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    config = {
        "sources": [{"type": "files", "name": "docs", "path": "."}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 200},
        "embedder": {"type": "openai", "api_key": "${OPENAI_API_KEY}", "dimensions": 512},
        "sinks": [{"type": "memory"}],
    }

    embedder = build_pipeline(config).embedder

    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.config.api_key.get_secret_value() == KEY
    assert embedder.identity.dimensions == 512


def test_the_config_names_azure_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", KEY)
    config = {
        "sources": [{"type": "files", "name": "docs", "path": "."}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 200},
        "embedder": {
            "type": "azure_openai",
            "api_key": "${AZURE_OPENAI_API_KEY}",
            "endpoint": "https://my-resource.openai.azure.com",
            "deployment": "embeddings-prod",
        },
        "sinks": [{"type": "memory"}],
    }

    assert isinstance(build_pipeline(config).embedder, AzureOpenAIEmbedder)


def test_an_empty_api_key_is_refused() -> None:
    # An unset ${VAR} in .env can resolve to "": fail when the config is read.
    with pytest.raises(ValidationError, match="api_key"):
        OpenAIEmbedderConfig.model_validate({"api_key": ""})


async def test_a_long_retry_after_is_capped() -> None:
    api, sleeps = FakeEmbeddingsApi(), Sleeps()
    api.failures = [error(429, **{"retry-after": "3600"})]

    async with openai(api, sleeps) as embedder:
        await embedder.embed_query("rice harvest")

    assert sleeps.seconds == [60.0]


async def test_a_failure_that_waiting_cannot_fix_is_not_retried_and_keeps_no_request() -> None:
    sleeps = Sleeps()

    def misconfigured(request: httpx.Request) -> httpx.Response:
        raise httpx.UnsupportedProtocol("no such scheme", request=request)

    config = OpenAIEmbedderConfig(api_key=SecretStr(KEY))
    async with OpenAIEmbedder(
        config, transport=httpx.MockTransport(misconfigured), sleep=sleeps
    ) as embedder:
        with pytest.raises(EmbeddingError, match="UnsupportedProtocol") as raised:
            await embedder.embed_query("rice harvest")

    assert sleeps.seconds == []
    # httpx's exception holds the request, and the request holds the key in a header.
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__
