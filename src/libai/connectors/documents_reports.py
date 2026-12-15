"""Connector for the World Bank Documents & Reports catalog (the v3 search API).

Optional: `pip install libai[worldbank]` (httpx, and metadataschemas for DocumentSchema).

Each catalog entry, one volume in one language, is one Record: a Document.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
)

from libai.core import (
    BaseComponent,
    ComponentConfig,
    ConnectorError,
    Provenance,
    Record,
    RecordKey,
)

# httpx ships type hints, so it is imported here (the constructor raises if it is
# missing). metadataschemas ships none: it is imported where it is used.
try:
    import httpx

    _TRANSIENT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
    _missing: ImportError | None = None
except ImportError as exc:  # the extra is not installed: the constructor says so
    _missing = exc

if TYPE_CHECKING:
    from metadataschemas.document_schema import DocumentSchema

logger = logging.getLogger(__name__)

type Sleep = Callable[[float], Awaitable[None]]
type Clock = Callable[[], float]

API_URL = "https://search.worldbank.org/api/v3/wds"

_RETRYABLE = frozenset({408, 425, 429})  # and every 5xx
#: The longest wait between attempts, even when the API asks for longer.
_MAX_WAIT = 300.0

#: The fields asked for (`fl`). Some, `lupdate` among them, come only when asked.
FIELDS = (
    "id",
    "lupdate",
    "display_title",
    "repnb",
    "volnb",
    "totvolnb",
    "lang",
    "docty",
    "majdocty",
    "docdt",
    "disclosure_date",
    "count",
    "authors",
    "abstracts",
    "keywd",
    "projectid",
    "seccl",
    "pdfurl",
    "txturl",
    "url",
    "guid",
)


class DocumentsReportsConnectorConfig(ComponentConfig):
    """Which Documents to ingest. Each filter left unset takes in everything."""

    name: str = "documents-reports"  # the Source name every Record carries
    base_url: str = API_URL
    #: `count_exact`: Documents about this country, as the catalog names it ("Kenya").
    country: str | None = None
    #: `lang_exact`: Documents in this language ("English").
    language: str | None = None
    #: `docty_exact`: Documents of this type ("Policy Research Working Paper").
    document_type: str | None = None
    #: `strdate`: Documents dated on or after this day.
    start_date: date | None = None
    #: At most this many Documents, the newest first. Unset: every one that matches.
    #: Older Documents drop out of a capped Source as new ones arrive, and the
    #: Pipeline then removes them like any Record gone from its Source (ADR 0006).
    max_records: PositiveInt | None = None
    #: Documents per API request (`rows`).
    page_size: PositiveInt = Field(default=50, le=500)
    #: Seconds between the starts of two requests, searches and downloads alike.
    #: The catalog sits behind a firewall that blocks clients asking too fast.
    min_interval: NonNegativeFloat = 1.0
    #: How many times a rate-limited or failed request is sent again before giving up.
    max_retries: NonNegativeInt = 4
    #: Seconds before the first retry when the API does not say; doubled on each retry.
    backoff: PositiveFloat = 5.0
    #: Seconds one request may take (a large PDF takes a while).
    timeout: PositiveFloat = 120.0


class DocumentsReportsConnector(BaseComponent[DocumentsReportsConnectorConfig]):
    """Yields one Record per Document; the source id is its catalog id.

    `transport`, `sleep` and `clock` are for tests: a fake API, and time that
    does not pass on its own.
    """

    def __init__(
        self,
        config: DocumentsReportsConnectorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
    ) -> None:
        try:
            if _missing is not None:
                raise _missing
            import metadataschemas.document_schema  # noqa: F401  (fail here, not mid-fetch)
        except ImportError as exc:
            raise ImportError(
                f"{type(self).__name__} needs httpx and metadataschemas:"
                " pip install libai[worldbank]"
            ) from exc
        super().__init__(config)
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._client_or_none: httpx.AsyncClient | None = None
        self._pace = asyncio.Lock()
        self._last_request: float | None = None

    @property
    def source(self) -> str:
        return self.config.name

    async def open(self) -> None:
        self._client_or_none = httpx.AsyncClient(
            transport=self._transport, follow_redirects=True, timeout=self.config.timeout
        )

    async def close(self) -> None:
        if self._client_or_none is not None:
            await self._client_or_none.aclose()
            self._client_or_none = None

    async def fetch(self) -> AsyncIterator[Record]:
        """Page through the search, newest first, up to `max_records` Documents.

        An entry with no PDF, or one DocumentSchema refuses, is passed over
        (and logged). An entry already yielded is not yielded again: one added
        to the catalog while paging pushes the rest down, so the next page
        starts with one already seen.

        The API sorts by one key only, and many Documents share a date, so
        entries that tie may swap places between two page requests and one can
        be missed. The Pipeline then removes it, and the next run brings it
        back (ADR 0006): churn, not loss.
        """
        limit = self.config.max_records
        seen: set[str] = set()
        offset = 0
        while True:
            rows = self.config.page_size
            if limit is not None:
                rows = min(rows, limit - len(seen))
            response = await self._get(self.config.base_url, params=self._query(offset, rows))
            total, entries = _search_page(response)
            for entry in entries:
                record = self._record(entry)
                if record is None or record.key.source_id in seen:
                    continue
                seen.add(record.key.source_id)
                yield record
                if limit is not None and len(seen) >= limit:
                    return
            offset += rows
            if not entries or offset >= total:
                return

    async def load(self, record: Record) -> bytes:
        """Download the Document's PDF. The catalog links to http, which redirects to https."""
        response = await self._get(record.content_ref)
        if not response.content.startswith(b"%PDF-"):  # the firewall's block page, say
            start = response.text[:80].strip()
            raise ConnectorError(f"{record.content_ref} is not a PDF: {start!r}")
        return response.content

    def _query(self, offset: int, rows: int) -> dict[str, str | int]:
        config = self.config
        query: dict[str, str | int] = {
            "format": "json",
            "rows": rows,
            "os": offset,
            # Newest first, said outright, so that pages follow on from each other.
            "srt": "docdt",
            "order": "desc",
            "fl": ",".join(FIELDS),
        }
        if config.country is not None:
            query["count_exact"] = config.country
        if config.language is not None:
            query["lang_exact"] = config.language
        if config.document_type is not None:
            query["docty_exact"] = config.document_type
        if config.start_date is not None:
            query["strdate"] = config.start_date.isoformat()
        return query

    def _record(self, entry: dict[str, Any]) -> Record | None:
        """The Record for a catalog entry, or None (logged) for one that cannot be one."""
        catalog_id, pdf = entry.get("id"), entry.get("pdfurl")
        if not catalog_id:
            logger.warning("Skipping a catalog entry with no id: %.200r", entry)
            return None
        if not pdf:
            logger.warning("Skipping Document %s: it has no PDF", catalog_id)
            return None
        try:
            schema = document_schema(entry)
        except ValidationError as exc:
            logger.warning("Skipping Document %s: its metadata does not fit: %s", catalog_id, exc)
            return None
        countries = _countries(entry.get("count"))
        return Record(
            key=RecordKey(source=self.source, source_id=str(catalog_id)),
            content_ref=str(pdf),
            mime_type="application/pdf",
            fingerprint=entry.get("lupdate"),
            metadata={
                # The filter fields (FilterFields reads them under these keys).
                "country": self._filter_country(countries),
                "language": entry.get("lang"),
                "document_type": entry.get("docty"),
                "date": _day(entry.get("docdt")),
                # The Report this Document is one volume (in one language) of.
                "report_number": entry.get("repnb"),
                "volume": _int_or_none(entry.get("volnb")),
                "volumes": _int_or_none(entry.get("totvolnb")),
                "countries": countries,
                "title": _title(entry),
                "url": entry.get("url"),
                "schema_metadata": schema,
            },
            provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="documents_reports"),
        )

    def _filter_country(self, countries: list[str]) -> str | None:
        """The one country search filters this Document by.

        A Document about one country has that one. Of several, it is the
        country this Source asked for: these Documents were fetched for it.
        """
        if len(countries) == 1:
            return countries[0]
        if self.config.country in countries:
            return self.config.country
        return None

    async def _get(self, url: str, params: dict[str, str | int] | None = None) -> httpx.Response:
        """A successful GET, retrying rate limits and transient failures.

        Any other refusal (a 404, say) raises at once. So does running out of
        retries. Either way the error is a ConnectorError.
        """
        retries = self.config.max_retries
        for attempt in range(retries + 1):
            outcome = await self._attempt(url, params)
            if isinstance(outcome, httpx.Response):
                return outcome
            if not outcome.retryable:
                raise ConnectorError(f"GET {url} failed: {outcome.reason}")
            if attempt == retries:
                raise ConnectorError(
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
            raise RuntimeError(f"{self!r} is not open: use it inside `async with`")
        return self._client_or_none


def document_schema(entry: dict[str, Any]) -> DocumentSchema:
    """A catalog entry as metadataschemas' DocumentSchema (ADR 0002).

    Raises pydantic's ValidationError for an entry the schema refuses.
    """
    from metadataschemas.document_schema import DocumentSchema

    idno = str(entry["id"])
    report_number = entry.get("repnb")
    language = entry.get("lang")
    abstract = entry.get("abstracts")
    return DocumentSchema(
        idno=idno,
        document_description={
            "title_statement": {"idno": idno, "title": _title(entry)},
            "authors": [
                {"full_name": name} for name in _numbered_list(entry.get("authors"), "author")
            ],
            "date_published": _iso_day(entry.get("docdt")),
            "date_available": _iso_day(entry.get("disclosure_date")),
            "date_modified": _iso_day(entry.get("lupdate")),
            "identifiers": (
                [{"type": "report_number", "identifier": report_number}] if report_number else []
            ),
            "type": entry.get("docty"),
            "abstract": abstract.get("cdata!") if isinstance(abstract, dict) else abstract,
            "ref_country": [{"name": name} for name in _countries(entry.get("count"))],
            "languages": [{"name": language}] if language else [],
            "volume": entry.get("volnb"),
            "url": entry.get("url"),
            "keywords": [{"name": word} for word in _numbered_list(entry.get("keywd"), "keywd")],
            "security_classification": entry.get("seccl"),
        },
    )


#: Countries in `count` are joined by bare commas; a comma inside one name
#: ("Korea, Republic of") is followed by a space.
_COUNTRY_SEPARATOR = re.compile(r",(?!\s)")


def _countries(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    return [name.strip() for name in _COUNTRY_SEPARATOR.split(value) if name.strip()]


def _numbered_list(value: object, field: str) -> list[str]:
    """The values of the API's numbered lists: `{"0": {field: v0}, "1": {field: v1}}`."""
    if not isinstance(value, dict):
        return []
    items = sorted(value.items(), key=lambda item: int(item[0]) if item[0].isdigit() else 0)
    found = (item.get(field) for _, item in items if isinstance(item, dict))
    return [text.strip() for text in found if isinstance(text, str) and text.strip()]


def _title(entry: dict[str, Any]) -> str:
    return str(entry.get("display_title") or entry["id"])


def _day(value: object) -> date | None:
    """The day of an API timestamp such as `2020-12-04T05:00:00Z`."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


def _iso_day(value: object) -> str | None:
    day = _day(value)
    return None if day is None else day.isoformat()


def _int_or_none(value: object) -> int | None:
    try:
        return int(str(value))
    except ValueError:
        return None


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


def _search_page(response: httpx.Response) -> tuple[int, list[dict[str, Any]]]:
    """The total count and this page's entries, from one search answer.

    Besides the entries, `documents` holds a `facets` key, which is skipped.
    """
    try:
        body = response.json()
    except ValueError:  # the firewall answers with an HTML page, sometimes with a 200
        start = response.text[:80].strip()
        raise ConnectorError(f"The search API's answer is not JSON: {start!r}") from None
    try:
        documents = body["documents"]
        total = int(body["total"])
        entries = [e for k, e in documents.items() if k != "facets" and isinstance(e, dict)]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConnectorError(f"Unexpected search answer: {exc!r}") from exc
    return total, entries
