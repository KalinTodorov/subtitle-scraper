"""Connector for the World Bank Documents & Reports catalog (the v3 search API).

Optional: `pip install libai[worldbank]` (httpx, and metadataschemas for DocumentSchema).

Each catalog entry, one volume in one language, is one Record: a Document.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

from pydantic import Field, PositiveInt, ValidationError

from libai.core import (
    BaseComponent,
    ConnectorError,
    Provenance,
    Record,
    RecordKey,
)
from libai.http import Clock, PacedHttpClient, PacedHttpConfig, Sleep

if TYPE_CHECKING:
    import httpx
    from metadataschemas.document_schema import DocumentSchema

logger = logging.getLogger(__name__)

API_URL = "https://search.worldbank.org/api/v3/wds"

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
    "majtheme",
    "seccl",
    "pdfurl",
    "txturl",
    "url",
    "guid",
)


#: The settings `choices()` lists values for, and the search facet each comes from:
#: the same `_exact` fields `_query` filters on.
CHOOSABLE = {"country": "count_exact", "language": "lang_exact", "document_type": "docty_exact"}

#: Values per facet (`facet.limit`); the API's default is 100, fewer than its countries.
FACET_LIMIT = 1000


class DocumentsReportsConnectorConfig(PacedHttpConfig):
    """Which Documents to ingest. Each filter left unset takes in everything.

    Requests are paced `min_interval` apart: the catalog sits behind a firewall
    that blocks clients asking too fast. Failed ones are retried (PacedHttpConfig).
    """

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
    #: `id`: only the Documents with these catalog ids, a fixed set that does not
    #: move as the catalog grows (a labelled evaluation set needs one, say).
    ids: list[str] | None = Field(default=None, min_length=1)
    #: At most this many Documents, the newest first. Unset: every one that matches.
    #: Older Documents drop out of a capped Source as new ones arrive, and the
    #: Pipeline then removes them like any Record gone from its Source (ADR 0006).
    max_records: PositiveInt | None = None
    #: Documents per API request (`rows`).
    page_size: PositiveInt = Field(default=50, le=500)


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
            self._http = PacedHttpClient(
                config, error=ConnectorError, transport=transport, sleep=sleep, clock=clock
            )
            import metadataschemas.document_schema  # noqa: F401  (fail here, not mid-fetch)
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
            response = await self._http.get(self.config.base_url, params=self._query(offset, rows))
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

    async def choices(self) -> Mapping[str, Sequence[str]]:
        """Every country, language and document type the catalog files Documents under.

        One request: the search's facets, with no Documents. Each list is the
        catalog's own spelling, the most Documents first, so a filter chosen
        from it matches.
        """
        params: dict[str, str | int] = {
            "format": "json",
            "rows": 0,
            "fct": ",".join(CHOOSABLE.values()),
            "facet.limit": FACET_LIMIT,
        }
        response = await self._http.get(self.config.base_url, params=params)
        facets = _facets(response)
        return {setting: facets.get(facet, []) for setting, facet in CHOOSABLE.items()}

    async def load(self, record: Record) -> bytes:
        """Download the Document's PDF. The catalog links to http, which redirects to https."""
        response = await self._http.get(record.content_ref)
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
        if config.ids is not None:
            query["id"] = "^".join(config.ids)  # the API's "any of these values"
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
        countries = _comma_list(entry.get("count"))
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
                # The Projects it came out of, and its major themes, for the graph.
                "project_ids": _comma_list(entry.get("projectid")),
                "topics": _comma_list(entry.get("majtheme")),
                "title": _title(entry),
                "url": entry.get("url"),
                # The catalog's own text of the Document, for when its PDF cannot be read.
                "txt_url": entry.get("txturl"),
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
            "ref_country": [{"name": name} for name in _comma_list(entry.get("count"))],
            "languages": [{"name": language}] if language else [],
            "volume": entry.get("volnb"),
            "url": entry.get("url"),
            "keywords": [{"name": word} for word in _numbered_list(entry.get("keywd"), "keywd")],
            "security_classification": entry.get("seccl"),
        },
    )


#: Names in `count` (and `projectid`, `majtheme`) are joined by bare commas; a comma inside one name
#: ("Korea, Republic of") is followed by a space.
_LIST_SEPARATOR = re.compile(r",(?!\s)")


def _comma_list(value: object) -> list[str]:
    """The names in one of the API's comma-joined strings, as `count` and `majtheme` are."""
    if not isinstance(value, str):
        return []
    return [name.strip() for name in _LIST_SEPARATOR.split(value) if name.strip()]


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


def _facets(response: httpx.Response) -> dict[str, list[str]]:
    """Each facet's value names, in the order the answer gives them (most Documents first)."""
    try:
        facets = response.json()["documents"]["facets"]
        return {
            facet: [str(v["name"]) for v in values.values() if v.get("name")]
            for facet, values in facets.items()
        }
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConnectorError(f"Unexpected facets answer: {exc!r}") from exc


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
