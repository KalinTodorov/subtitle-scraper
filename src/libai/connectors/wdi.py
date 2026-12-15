"""Connector for the indicators of the World Bank's Indicators API (v2), WDI by default.

Optional: `pip install libai[worldbank]` (httpx, and metadataschemas for TimeseriesSchema).

Each indicator is one Record: its metadata (name, definition, topics, source),
not its data points.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import Field, PositiveInt, ValidationError

from libai.core import BaseComponent, ConnectorError, Provenance, Record, RecordKey
from libai.http import Clock, PacedHttpClient, PacedHttpConfig, Sleep

if TYPE_CHECKING:
    import httpx
    from metadataschemas.indicator_schema import TimeseriesSchema

logger = logging.getLogger(__name__)

API_URL = "https://api.worldbank.org/v2"
#: An indicator's page on the World Bank's data site, for a person to open.
DATA_URL = "https://data.worldbank.org/indicator"
#: The language of the API's answers: `/v2/` without a language prefix is English.
LANGUAGE = "English"

#: The MIME type of an indicator's text, so routers can send it to its own chunker.
INDICATOR_MIME_TYPE = "text/x-wdi-indicator"


class WdiIndicatorConnectorConfig(PacedHttpConfig):
    """Which indicators to ingest: those of one source of the Indicators API."""

    name: str = "wdi-indicators"  # the Source name every Record carries
    base_url: str = API_URL
    #: The API's id of the database the indicators come from: 2 is the World
    #: Development Indicators.
    database: PositiveInt = 2
    #: At most this many indicators, in the API's order. Unset: every one.
    max_records: PositiveInt | None = None
    #: Indicators per API request (`per_page`).
    page_size: PositiveInt = Field(default=1000, le=20000)


class WdiIndicatorConnector(BaseComponent[WdiIndicatorConnectorConfig]):
    """Yields one Record per indicator; the source id is the indicator code.

    `transport`, `sleep` and `clock` are for tests: a fake API, and time that
    does not pass on its own.
    """

    def __init__(
        self,
        config: WdiIndicatorConnectorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
    ) -> None:
        try:
            self._http = PacedHttpClient(
                config, error=ConnectorError, transport=transport, sleep=sleep, clock=clock
            )
            import metadataschemas.indicator_schema  # noqa: F401  (fail here, not mid-fetch)
        except ImportError as exc:
            raise ImportError(
                f"{type(self).__name__} needs httpx and metadataschemas:"
                " pip install libai[worldbank]"
            ) from exc
        super().__init__(config)

    @property
    def source(self) -> str:
        return self.config.name

    async def open(self) -> None:
        await self._http.open()

    async def close(self) -> None:
        await self._http.close()

    async def fetch(self) -> AsyncIterator[Record]:
        """Page through the database's indicators, in the API's order (by code).

        An entry with no id, or one TimeseriesSchema refuses, is passed over
        (and logged). An indicator already yielded is not yielded again, should
        the pages shift while they are read.
        """
        url = f"{self.config.base_url}/source/{self.config.database}/indicator"
        limit = self.config.max_records
        seen: set[str] = set()
        page = 1
        while True:
            params: dict[str, str | int] = {
                "format": "json",
                "per_page": self.config.page_size,
                "page": page,
            }
            pages, entries = _indicator_page(await self._http.get(url, params=params))
            for entry in entries:
                record = self._record(entry)
                if record is None or record.key.source_id in seen:
                    continue
                seen.add(record.key.source_id)
                yield record
                if limit is not None and len(seen) >= limit:
                    return
            if not entries or page >= pages:
                return
            page += 1

    async def load(self, record: Record) -> bytes:
        """The indicator's text, made from the metadata fetch() already holds.

        The list answer carries everything there is to read about an indicator,
        so there is nothing left to download: `content_ref` names the
        indicator's own API address, for traceability only.
        """
        return indicator_text(record.key.source_id, record.metadata).encode()

    def _record(self, entry: dict[str, Any]) -> Record | None:
        """The Record for an indicator entry, or None (logged) for one that cannot be one."""
        code = _text(entry.get("id"))
        if code is None:
            logger.warning("Skipping an indicator with no id: %.200r", entry)
            return None
        try:
            schema = timeseries_schema(entry)
        except ValidationError as exc:
            logger.warning("Skipping indicator %s: its metadata does not fit: %s", code, exc)
            return None
        source = _mapping(entry.get("source"))
        return Record(
            key=RecordKey(source=self.source, source_id=code),
            content_ref=f"{self.config.base_url}/indicator/{code}",
            mime_type=INDICATOR_MIME_TYPE,
            fingerprint=_fingerprint(entry),
            metadata={
                # The filter fields (FilterFields reads them under these keys): the
                # API answers in English, and an indicator has no one country or date.
                "language": LANGUAGE,
                "name": _text(entry.get("name")) or code,
                "unit": _text(entry.get("unit")),
                "topics": _topics(entry.get("topics")),
                "definition": _text(entry.get("sourceNote")),
                "source_organization": _text(entry.get("sourceOrganization")),
                "database": _text(source.get("value")),
                "url": f"{DATA_URL}/{code}",
                "schema_metadata": schema,
            },
            provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="wdi"),
        )


def timeseries_schema(entry: dict[str, Any]) -> TimeseriesSchema:
    """An indicator entry as metadataschemas' TimeseriesSchema (ADR 0002).

    Raises pydantic's ValidationError for an entry the schema refuses.
    """
    from metadataschemas.indicator_schema import TimeseriesSchema

    code = str(entry["id"]).strip()
    source = _mapping(entry.get("source"))
    topics = _topic_entries(entry.get("topics"))
    organization = _text(entry.get("sourceOrganization"))
    database = _text(source.get("value"))
    return TimeseriesSchema(
        series_description={
            "idno": code,
            "name": _text(entry.get("name")) or code,
            "databases": [{"id": source.get("id"), "name": database}] if database else [],
            "measurement_unit": _text(entry.get("unit")),
            "definition_long": _text(entry.get("sourceNote")),
            "topics": [
                {"id": topic.get("id"), "name": name}
                for topic in topics
                if (name := _text(topic.get("value")))
            ],
            "sources": [{"name": organization}] if organization else [],
            "languages": [{"name": LANGUAGE, "code": "en"}],
        }
    )


def indicator_text(code: str, metadata: Mapping[str, Any]) -> str:
    """What an indicator's one Chunk says: its name and code, then what it measures."""
    lines = [metadata["name"], f"Indicator {code}"]
    if metadata.get("unit"):
        lines.append(f"Unit: {metadata['unit']}")
    if metadata.get("topics"):
        lines.append(f"Topics: {'; '.join(metadata['topics'])}")
    if metadata.get("definition"):
        lines += ["", metadata["definition"]]
    if metadata.get("source_organization"):
        lines += ["", f"Source: {metadata['source_organization']}"]
    return "\n".join(lines) + "\n"


def _fingerprint(entry: dict[str, Any]) -> str:
    """A hash of the whole entry: the API dates no indicator, but each entry is all of it.

    Keys are sorted, so the same entry hashes the same whatever order the API
    sends its keys in.
    """
    canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _text(value: object) -> str | None:
    """A string field without surrounding whitespace, or None when there is no text."""
    return value.strip() or None if isinstance(value, str) else None


def _topics(value: object) -> list[str]:
    """The topic names of `[{"id": "1", "value": "Agriculture & Rural Development  "}]`."""
    names = (_text(topic.get("value")) for topic in _topic_entries(value))
    return [name for name in names if name]


def _topic_entries(value: object) -> list[dict[str, Any]]:
    """The topics of an entry: a list of `{"id", "value"}`, or nothing (WDI sends `[]`)."""
    if not isinstance(value, list):
        return []
    return [topic for topic in value if isinstance(topic, dict)]


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _indicator_page(response: httpx.Response) -> tuple[int, list[dict[str, Any]]]:
    """The number of pages and this page's indicators, from one answer: `[header, entries]`.

    The API reports a bad request with a 200 and `[{"message": [...]}]` in
    place of the header, so that is checked before anything else.
    """
    try:
        body = response.json()
    except ValueError:  # an HTML page from a proxy or firewall, say
        start = response.text[:80].strip()
        raise ConnectorError(f"The Indicators API's answer is not JSON: {start!r}") from None
    try:
        header = body[0]
        if "message" in header:
            reasons = "; ".join(f"{m.get('key')}: {m.get('value')}" for m in header["message"])
            raise ConnectorError(f"The Indicators API refused the request: {reasons}")
        pages = int(header["pages"])
        listed = body[1] if len(body) > 1 else None  # null when nothing matches
        entries = [e for e in listed or [] if isinstance(e, dict)]
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise ConnectorError(f"Unexpected Indicators API answer: {exc!r}") from exc
    return pages, entries
