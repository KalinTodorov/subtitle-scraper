"""Embeddings from the OpenAI API, or from an Azure OpenAI deployment.

Optional: `pip install libai[openai]` (it only needs httpx).

Texts leave this machine: they are sent to OpenAI, or to your Azure resource.

Rate limits are expected, not exceptional: a request answered 429, 408, 409 or
5xx, or one whose connection fails, is sent again up to `max_retries` times. The
embedder waits as long as the API's `retry-after-ms` or `Retry-After` header
asks (up to a minute), or else `backoff` seconds doubled on each retry, with jitter so that
concurrent clients do not retry in step. Any other refusal (a bad key, a text
too long) is not retried. Either way the caller gets an EmbeddingError.

The API key is a SecretStr: reprs and logs show it as `**********`, and it is
read only to build the request's auth header.
"""

from __future__ import annotations

import asyncio
import logging
import random
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Self

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)

from libai.core import BaseComponent, ComponentConfig, EmbedderIdentity, EmbeddingError

try:
    import httpx

    _TRANSIENT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

logger = logging.getLogger(__name__)

#: The models' full dimensions. text-embedding-3 models can return fewer (`dimensions:`).
KNOWN_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

_RETRYABLE = frozenset({408, 409, 429})  # and every 5xx
#: The longest wait between attempts, even when the API asks for longer.
_MAX_WAIT = 60.0
#: What a parse of the API's JSON raises when the body is not the shape expected.
_MALFORMED = (ValueError, KeyError, TypeError)

type Sleep = Callable[[float], Awaitable[None]]


class EmbeddingsApiConfig(ComponentConfig):
    """What the OpenAI and Azure OpenAI embedders share."""

    #: Write `${OPENAI_API_KEY}` in YAML: the key comes from the environment (or .env).
    api_key: SecretStr
    model: str = "text-embedding-3-small"
    #: Fewer dimensions than the model's own (text-embedding-3 only). Required for a
    #: model not in KNOWN_DIMENSIONS, so the identity is known before the first request.
    dimensions: PositiveInt | None = None
    #: Texts per request; the API takes at most 2048.
    batch_size: PositiveInt = Field(default=256, le=2048)
    #: How many times a rate-limited or failed request is sent again before giving up.
    max_retries: NonNegativeInt = 5
    #: Seconds before the first retry when the API does not say; doubled on each retry.
    backoff: PositiveFloat = 1.0
    #: Seconds one request may take.
    timeout: PositiveFloat = 60.0

    @field_validator("api_key")
    @classmethod
    def _key_is_not_empty(cls, key: SecretStr) -> SecretStr:
        if not key.get_secret_value():
            raise ValueError("is empty: is the variable it comes from set?")
        return key

    @model_validator(mode="after")
    def _dimensions_are_known(self) -> Self:
        if self.dimensions is None and self.model not in KNOWN_DIMENSIONS:
            raise ValueError(
                f"the dimensions of model {self.model!r} are unknown: set `dimensions`"
            )
        return self


class OpenAIEmbedderConfig(EmbeddingsApiConfig):
    base_url: str = "https://api.openai.com/v1"


class AzureOpenAIEmbedderConfig(EmbeddingsApiConfig):
    """`model` must name the model the deployment serves: the identity is that model's."""

    #: The resource's endpoint, e.g. `https://my-resource.openai.azure.com`.
    endpoint: str
    #: The deployment's name, chosen when it was created.
    deployment: str
    api_version: str = "2024-10-21"


class EmbeddingsApiEmbedder[C: EmbeddingsApiConfig](BaseComponent[C], ABC):
    """Embeds through an OpenAI-style embeddings endpoint, `batch_size` texts per request.

    Subclasses say where the endpoint is and how the key is sent. The identity's
    provider is "openai" for both: Azure serves the same models, with the same vectors.

    `transport` and `sleep` are for tests: a fake API, and a clock that does not wait.
    """

    def __init__(
        self,
        config: C,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if _missing is not None:
            raise ImportError(
                f"{type(self).__name__} needs httpx: pip install libai[openai]"
            ) from _missing
        super().__init__(config)
        self._transport = transport
        self._sleep = sleep
        self._client_or_none: httpx.AsyncClient | None = None

    async def open(self) -> None:
        self._client_or_none = httpx.AsyncClient(
            transport=self._transport, timeout=self.config.timeout
        )

    async def close(self) -> None:
        if self._client_or_none is not None:
            await self._client_or_none.aclose()
            self._client_or_none = None

    @property
    def identity(self) -> EmbedderIdentity:
        model = self.config.model
        dimensions = self.config.dimensions or KNOWN_DIMENSIONS[model]
        return EmbedderIdentity(provider="openai", model=model, dimensions=dimensions)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        size = self.config.batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            vectors.extend(await self._embed(list(texts[start : start + size])))
        return vectors

    async def embed_query(self, text: str) -> Sequence[float]:
        (vector,) = await self._embed([text])
        return vector

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        body: dict[str, Any] = {"model": self.config.model, "input": texts}
        if self.config.dimensions is not None:
            body["dimensions"] = self.config.dimensions
        response = await self._post(body)
        return self._vectors(response, len(texts))

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        """Send one request, retrying rate limits and transient failures.

        Errors are raised `from None`: httpx's exceptions hold the request, and
        the request holds the key in a header.
        """
        retries = self.config.max_retries
        for attempt in range(retries + 1):
            outcome = await self._attempt(body)
            if isinstance(outcome, httpx.Response):
                return outcome
            if not outcome.retryable:
                raise EmbeddingError(f"The embeddings request failed: {outcome.reason}") from None
            if attempt == retries:
                raise EmbeddingError(
                    f"The embeddings request failed after {attempt + 1} attempts: {outcome.reason}"
                ) from None
            delay = self._backoff(attempt) if outcome.wait is None else min(_MAX_WAIT, outcome.wait)
            logger.warning(
                "Embeddings request failed (%s); retry %d of %d in %.2fs",
                outcome.reason,
                attempt + 1,
                retries,
                delay,
            )
            await self._sleep(delay)
        raise AssertionError("unreachable: the last attempt returns or raises")

    async def _attempt(self, body: dict[str, Any]) -> httpx.Response | _Failure:
        """One request: the successful response, or why it failed and whether to retry."""
        try:
            response = await self._client.post(self._url(), json=body, headers=self._auth_headers())
        except _TRANSIENT as exc:  # a timeout or a dropped connection may not happen again
            return _Failure(self._redact(f"{type(exc).__name__}: {exc}"), retryable=True)
        except httpx.HTTPError as exc:  # a bad URL or proxy: waiting will not fix it
            return _Failure(self._redact(f"{type(exc).__name__}: {exc}"), retryable=False)
        if response.is_success:
            return response
        reason = self._redact(f"HTTP {response.status_code}: {_api_message(response)}")
        status = response.status_code
        return _Failure(reason, retryable=_retryable(status), wait=_retry_after(response))

    @abstractmethod
    def _url(self) -> str:
        """Where embeddings requests are posted."""

    @abstractmethod
    def _auth_headers(self) -> dict[str, str]:
        """The headers that carry the API key."""

    def _backoff(self, attempt: int) -> float:
        """`backoff` doubled per retry, capped, times a random factor in [0.5, 1]."""
        ceiling = min(_MAX_WAIT, self.config.backoff * 2.0**attempt)
        return ceiling * random.uniform(0.5, 1.0)

    def _redact(self, text: str) -> str:
        """`text` without the API key, which an error message may echo back."""
        return text.replace(self.config.api_key.get_secret_value(), "**********")

    def _vectors(self, response: httpx.Response, count: int) -> list[list[float]]:
        """The vectors in a response, in input order, checked against the identity."""
        try:
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in data]
        except _MALFORMED as exc:
            raise EmbeddingError(f"Unexpected embeddings response: {exc!r}") from exc
        if len(vectors) != count:
            raise EmbeddingError(f"Asked for {count} vectors, the API returned {len(vectors)}")
        dimensions = self.identity.dimensions
        wrong = next((len(v) for v in vectors if len(v) != dimensions), None)
        if wrong is not None:
            raise EmbeddingError(
                f"The API returned a vector of {wrong} dimensions, not {dimensions}:"
                " check `model` and `dimensions`"
            )
        return vectors

    @property
    def _client(self) -> httpx.AsyncClient:
        if self._client_or_none is None:
            raise RuntimeError(f"{self!r} is not open: use it inside `async with`")
        return self._client_or_none


class OpenAIEmbedder(EmbeddingsApiEmbedder[OpenAIEmbedderConfig]):
    """The OpenAI API, or any server that speaks it at `base_url`."""

    def _url(self) -> str:
        return self.config.base_url.rstrip("/") + "/embeddings"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config.api_key.get_secret_value()}"}


class AzureOpenAIEmbedder(EmbeddingsApiEmbedder[AzureOpenAIEmbedderConfig]):
    """One embeddings deployment of an Azure OpenAI resource."""

    def _url(self) -> str:
        endpoint = self.config.endpoint.rstrip("/")
        return (
            f"{endpoint}/openai/deployments/{self.config.deployment}/embeddings"
            f"?api-version={self.config.api_version}"
        )

    def _auth_headers(self) -> dict[str, str]:
        return {"api-key": self.config.api_key.get_secret_value()}


@dataclass(frozen=True)
class _Failure:
    """A request that failed: why (with the key redacted), and whether to try again."""

    reason: str
    retryable: bool
    #: Seconds the API asked us to wait, if it said.
    wait: float | None = None


def _retryable(status: int) -> bool:
    return status in _RETRYABLE or status >= 500


def _retry_after(response: httpx.Response) -> float | None:
    """The wait the API asks for, in seconds, if it says (in milliseconds or seconds)."""
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = response.headers.get(header)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:  # an HTTP date: rare from this API, so fall back to backoff
            continue
        if seconds >= 0:
            return seconds
    return None


def _api_message(response: httpx.Response) -> str:
    """The error message from the API's JSON body, or the start of its text."""
    try:
        message = response.json()["error"]["message"]
    except _MALFORMED:
        return response.text[:200] or response.reason_phrase
    return str(message)
