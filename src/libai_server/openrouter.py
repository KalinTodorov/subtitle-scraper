"""OpenRouter: the default Provider of answers, through its chat completions API.

`openrouter/free` is the default: OpenRouter routes it to whichever free model
has room, where one named `:free` model is often busy or withdrawn. `models:`
under `answerer:` in libai.yaml lists the models the answer page offers (DeepSeek
beside the free router by default; it needs credits on the account), and
`model:` the one it starts on. Free models allow a limited number of requests a
day, so a rate-limited request is expected: it is an AnswerError the answer page
shows, and it is not retried.

The API key comes only from the environment (OPENROUTER_API_KEY, or a `.env`
file), never from YAML: the config has no field for it. It is kept as a
SecretStr, so reprs and logs show `**********`, and read only to build the
request's auth header. httpx's errors hold the request, and with it that
header, so none is chained to the AnswerError raised in its place.
"""

from __future__ import annotations

from typing import Any, Literal, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveFloat,
    SecretStr,
    field_validator,
    model_validator,
)

from libai_server.answering import AnswerError

#: OpenRouter's router to a free model: answering costs nothing within the
#: account's daily free requests.
DEFAULT_MODEL = "openrouter/free"

#: The models the answer page offers when libai.yaml names none: free, and DeepSeek.
DEFAULT_MODELS = (DEFAULT_MODEL, "deepseek/deepseek-v4-flash")

#: The environment variable the key is read from.
KEY_VARIABLE = "OPENROUTER_API_KEY"

#: What a parse of the API's JSON raises when the body is not the shape expected.
_MALFORMED = (ValueError, KeyError, TypeError, IndexError)


class OpenRouterConfig(BaseModel):
    """The `answerer:` section of libai.yaml, for `type: openrouter`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["openrouter"] = "openrouter"
    #: The model the answer page starts on.
    model: str = DEFAULT_MODEL
    #: The models the answer page offers; `model` is always among them.
    models: tuple[str, ...] = DEFAULT_MODELS
    base_url: str = "https://openrouter.ai/api/v1"
    #: Seconds one request may take. Free models can be slow to start.
    timeout: PositiveFloat = 60.0

    @field_validator("base_url")
    @classmethod
    def _is_a_url(cls, base_url: str) -> str:
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL as exc:
            raise ValueError(f"is not a URL: {exc}") from None
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("must be an http(s) URL")
        return base_url

    @model_validator(mode="after")
    def _offers_its_model(self) -> Self:
        if self.model not in self.models:
            object.__setattr__(self, "models", (self.model, *self.models))
        return self


def is_free(model: str) -> bool:
    """Whether OpenRouter answers with `model` at no cost."""
    return model.endswith(":free") or model == DEFAULT_MODEL


class OpenRouterProvider:
    """Completes prompts with an OpenRouter model. `transport` is for tests: a fake API."""

    def __init__(
        self,
        config: OpenRouterConfig,
        api_key: SecretStr,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._api_key = api_key
        self._transport = transport

    def __repr__(self) -> str:
        return f"OpenRouterProvider(model={self.config.model!r})"

    async def complete(self, system: str, prompt: str, model: str | None = None) -> str:
        body = {
            "model": model or self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "X-Title": "LibAI",
        }
        failure: str | None = None
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self.config.timeout
            ) as client:
                response = await client.post(
                    f"{self.config.base_url}/chat/completions", json=body, headers=headers
                )
        except httpx.HTTPError as exc:
            failure = type(exc).__name__
        if failure is not None:
            # Raised outside the except block, so not even __context__ holds the request.
            raise AnswerError(f"Cannot reach OpenRouter ({failure}): try again later")
        return _content(response)


def _content(response: httpx.Response) -> str:
    """The reply's text, or an AnswerError saying why there is none."""
    if response.status_code == 429:
        raise AnswerError(
            "OpenRouter is rate-limiting requests (429): free models allow a limited "
            "number a day and a minute. Try again later, or pick another model."
        )
    if response.is_error:
        raise AnswerError(
            f"OpenRouter refused the request ({response.status_code}): {_reason(response)}"
        )
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except _MALFORMED:
        raise AnswerError(f"OpenRouter sent no answer: {_reason(response)}") from None
    if not isinstance(content, str) or not content.strip():
        raise AnswerError("OpenRouter sent an empty answer: try again, or pick another model")
    return content


def _reason(response: httpx.Response) -> str:
    """OpenRouter's own error message, when the body has one."""
    try:
        data: Any = response.json()
        return str(data["error"]["message"])
    except _MALFORMED:
        return response.text[:200] or response.reason_phrase
