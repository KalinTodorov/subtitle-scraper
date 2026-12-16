"""The OpenRouter provider, against a fake OpenRouter API (httpx.MockTransport)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from libai_server.answering import AnswerError
from libai_server.openrouter import (
    DEFAULT_MODEL,
    OpenRouterConfig,
    OpenRouterProvider,
    is_free,
)

KEY = "sk-or-v1-very-secret"

type Handler = Callable[[httpx.Request], httpx.Response]


def provider(handler: Handler, **config: Any) -> OpenRouterProvider:
    return OpenRouterProvider(
        OpenRouterConfig(**config), SecretStr(KEY), transport=httpx.MockTransport(handler)
    )


def reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


async def test_the_default_model_is_a_free_one() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return reply("Roads help [1].")

    assert await provider(handler).complete("Be brief.", "Sources: ...") == "Roads help [1]."

    (request,) = sent
    body = json.loads(request.content)
    assert is_free(DEFAULT_MODEL)
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Sources: ..."},
    ]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"


async def test_the_model_is_configurable() -> None:
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(json.loads(request.content)["model"])
        return reply("ok")

    await provider(handler, model="qwen/qwen3-8b:free").complete("s", "p")
    assert models == ["qwen/qwen3-8b:free"]


async def test_a_request_may_name_its_own_model() -> None:
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(json.loads(request.content)["model"])
        return reply("ok")

    await provider(handler).complete("s", "p", "deepseek/deepseek-v4-flash")
    assert models == ["deepseek/deepseek-v4-flash"]


def test_the_configured_model_is_always_offered() -> None:
    assert DEFAULT_MODEL in OpenRouterConfig().models
    config = OpenRouterConfig(model="qwen/qwen3-8b:free", models=("deepseek/deepseek-v4-flash",))
    assert config.models == ("qwen/qwen3-8b:free", "deepseek/deepseek-v4-flash")


async def test_a_rate_limited_request_is_an_answer_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded", "code": 429}})

    with pytest.raises(AnswerError, match="rate-limit"):
        await provider(handler).complete("s", "p")


async def test_a_refused_request_says_why() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "not a valid model ID"}})

    with pytest.raises(AnswerError, match=r"400.*not a valid model ID"):
        await provider(handler).complete("s", "p")


async def test_an_unreachable_api_is_an_answer_error_without_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with caplog.at_level(logging.DEBUG), pytest.raises(AnswerError, match="reach") as caught:
        await provider(handler).complete("s", "p")

    # httpx's exception holds the request, and the request the key: it is not chained.
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert KEY not in str(caught.value) and KEY not in caplog.text


def test_a_base_url_that_is_not_a_url_is_refused() -> None:
    with pytest.raises(ValueError, match="base_url"):
        OpenRouterConfig(base_url="https://openrouter.ai:abc/api")


@pytest.mark.parametrize(
    "body",
    [{"choices": []}, {"error": {"message": "upstream error"}}, {"choices": [{"message": {}}]}],
)
async def test_a_reply_without_an_answer_is_an_answer_error(body: dict[str, Any]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    with pytest.raises(AnswerError):
        await provider(handler).complete("s", "p")


def test_the_key_stays_out_of_reprs() -> None:
    answerer = provider(lambda request: reply("ok"))
    assert KEY not in repr(answerer) and KEY not in repr(vars(answerer))
