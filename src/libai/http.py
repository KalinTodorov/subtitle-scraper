"""A polite HTTP client: requests paced apart, rate limits and transient failures retried.

Shared by the components that talk to the World Bank's servers (the Documents &
Reports connector, the txturl extractor), which sit behind a firewall that
blocks clients asking too fast. Needs httpx: `pip install libai[worldbank]`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat

from libai.core import ComponentConfig, StageError

# httpx ships type hints, so it is imported here; the client's constructor raises
# if it is missing.
try:
    import httpx

    _TRANSIENT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

logger = logging.getLogger(__name__)

type Sleep = Callable[[float], Awaitable[None]]
type Clock = Callable[[], float]

_RETRYABLE = frozenset({408, 425, 429})  # and every 5xx
#: The longest wait between attempts, even when the server asks for longer.
_MAX_WAIT = 300.0


class PacedHttpConfig(ComponentConfig):
    """How a component paces and retries its requests. Its config inherits these."""

    #: Seconds between the starts of two requests.
    min_interval: NonNegativeFloat = 1.0
    #: How many times a rate-limited or failed request is sent again before giving up.
    max_retries: NonNegativeInt = 4
    #: Seconds before the first retry when the server does not say; doubled on each retry.
    backoff: PositiveFloat = 5.0
    #: Seconds one request may take (a large PDF takes a while).
    timeout: PositiveFloat = 120.0


class PacedHttpClient:
    """GETs that follow redirects, at least `min_interval` seconds apart, retried.

    A failure raises `error`, the StageError of the stage the owning component
    serves, so the Pipeline reports it at the right stage. `transport`, `sleep`
    and `clock` are for tests: a fake server, and time that does not pass on its own.
    """

    def __init__(
        self,
        config: PacedHttpConfig,
        *,
        error: type[StageError],
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
    ) -> None:
        if _missing is not None:
            raise _missing
        self.config = config
        self._error = error
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._client_or_none: httpx.AsyncClient | None = None
        self._pace = asyncio.Lock()
        self._last_request: float | None = None

    async def open(self) -> None:
        self._client_or_none = httpx.AsyncClient(
            transport=self._transport, follow_redirects=True, timeout=self.config.timeout
        )

    async def close(self) -> None:
        if self._client_or_none is not None:
            await self._client_or_none.aclose()
            self._client_or_none = None

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def is_open(self) -> bool:
        return self._client_or_none is not None

    async def get(self, url: str, params: dict[str, str | int] | None = None) -> httpx.Response:
        """A successful GET, retrying rate limits and transient failures.

        Any other refusal (a 404, say) raises at once. So does running out of
        retries.
        """
        retries = self.config.max_retries
        for attempt in range(retries + 1):
            outcome = await self._attempt(url, params)
            if isinstance(outcome, httpx.Response):
                return outcome
            if not outcome.retryable:
                raise self._error(f"GET {url} failed: {outcome.reason}")
            if attempt == retries:
                raise self._error(
                    f"GET {url} failed after {attempt + 1} attempts: {outcome.reason}"
                )
            wait = self.config.backoff * 2.0**attempt if outcome.wait is None else outcome.wait
            delay = min(_MAX_WAIT, wait)
            logger.warning(
                "GET %s failed (%s); retry %d of %d in %.1fs",
                url,
                outcome.reason,
                attempt + 1,
                retries,
                delay,
            )
            await self._sleep(delay)
        raise AssertionError("unreachable: the last attempt returns or raises")

    async def _attempt(
        self, url: str, params: dict[str, str | int] | None
    ) -> httpx.Response | _Failure:
        """One GET, at least `min_interval` seconds after the start of the one before.

        The lock covers only the wait for a turn, not the request: a long
        download does not hold up the start of the next request. The hop of a
        redirect is part of its request, so it is not paced apart.
        """
        async with self._pace:
            if self._last_request is not None:
                wait = self._last_request + self.config.min_interval - self._clock()
                if wait > 0:
                    await self._sleep(wait)
            self._last_request = self._clock()
        try:
            response = await self._client.get(url, params=params)
        except _TRANSIENT as exc:  # a timeout or a dropped connection may not recur
            return _Failure(f"{type(exc).__name__}: {exc}", retryable=True)
        except httpx.HTTPError as exc:  # a bad URL, too many redirects: waiting won't help
            return _Failure(f"{type(exc).__name__}: {exc}", retryable=False)
        if response.is_success:
            return response
        status = response.status_code
        return _Failure(
            f"HTTP {status} {response.reason_phrase}",
            retryable=status in _RETRYABLE or status >= 500,
            wait=_retry_after(response),
        )

    @property
    def _client(self) -> httpx.AsyncClient:
        if self._client_or_none is None:
            raise RuntimeError("the HTTP client is not open: use its owner inside `async with`")
        return self._client_or_none


@dataclass(frozen=True)
class _Failure:
    """A request that failed: why, and whether to try again."""

    reason: str
    retryable: bool
    #: Seconds the server asked us to wait, if it said.
    wait: float | None = None


def _retry_after(response: httpx.Response) -> float | None:
    """The `Retry-After` the server sent, in seconds (an HTTP date counts as unsaid)."""
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if seconds >= 0 else None
