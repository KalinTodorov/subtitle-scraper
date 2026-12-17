"""Connector for the pages of any website, crawled from the start URLs it is given.

Optional: `pip install libai[web]` (httpx).

Each page is one Record: an HTML page, or a PDF or text file a page links to.
The crawl goes breadth first from each start URL, following links up to
`max_depth` away, and asks robots.txt first.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from pydantic import Field, NonNegativeInt, PositiveInt, field_validator

from libai.core import BaseComponent, ConnectorError, Provenance, Record, RecordKey
from libai.core.routing import bare_mime_type
from libai.http import Clock, PacedHttpClient, PacedHttpConfig, Sleep

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

#: What a page is sent as, by the `Content-Type` it came with. XHTML is HTML here.
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})


class WebConnectorConfig(PacedHttpConfig):
    """Which pages to ingest: the start URLs, and how far to follow their links.

    Requests are paced `min_interval` apart, as a polite crawler's are, and
    failed ones are retried (PacedHttpConfig).
    """

    name: str = "web"  # the Source name every Record carries
    #: The pages the crawl starts from (http or https).
    urls: list[str] = Field(min_length=1)
    #: How many links away from a start page to follow: 0 takes the start pages alone.
    max_depth: NonNegativeInt = 0
    #: Follow only links to the site (host) of the start page they were found from.
    same_site: bool = True
    #: A regular expression a followed link's URL must contain a match of. Start
    #: pages are always taken.
    include: str | None = None
    #: A regular expression no followed link's URL may contain a match of.
    exclude: str | None = None
    #: At most this many pages. A crawl can find many more than it means to.
    max_records: PositiveInt = 100
    #: The MIME types a page is taken as a Record in; others are passed over.
    mime_types: list[str] = Field(
        default=["text/html", "application/pdf", "text/plain"], min_length=1
    )
    #: Ask each site's robots.txt which pages may be fetched, and keep to it.
    respect_robots: bool = True
    #: The User-Agent sent, and the name robots.txt rules are read for.
    user_agent: str = "LibAI-web-connector/0.1"

    @field_validator("urls")
    @classmethod
    def _http_urls(cls, urls: list[str]) -> list[str]:
        for url in urls:
            if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
                raise ValueError(f"{url!r} is not an http(s) URL")
        return urls

    @field_validator("include", "exclude")
    @classmethod
    def _regex(cls, pattern: str | None) -> str | None:
        if pattern is not None:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{pattern!r} is not a regular expression: {exc}") from exc
        return pattern


class WebConnector(BaseComponent[WebConnectorConfig]):
    """Yields one Record per page; the source id is its URL, after redirects.

    The Fingerprint is a hash of the page's bytes, so a page is downloaded
    to learn whether it changed. fetch() keeps what it downloaded until load()
    asks for it (or the next fetch starts), so a changed page is not
    downloaded twice; load() of a page it does not hold downloads it again.

    `transport`, `sleep` and `clock` are for tests: a fake site, and time that
    does not pass on its own.
    """

    def __init__(
        self,
        config: WebConnectorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
        clock: Clock = time.monotonic,
    ) -> None:
        try:
            self._http = PacedHttpClient(
                config,
                error=ConnectorError,
                transport=transport,
                sleep=sleep,
                clock=clock,
                headers={"User-Agent": config.user_agent},
            )
        except ImportError as exc:
            raise ImportError(f"{type(self).__name__} needs httpx: pip install libai[web]") from exc
        super().__init__(config)
        self._include = re.compile(config.include) if config.include else None
        self._exclude = re.compile(config.exclude) if config.exclude else None
        self._accepted = frozenset(bare_mime_type(m) for m in config.mime_types)
        #: Each page fetch() downloaded and load() has not yet asked for, by URL.
        self._bodies: dict[str, bytes] = {}
        self._robots: dict[str, RobotFileParser | None] = {}

    @property
    def source(self) -> str:
        return self.config.name

    async def open(self) -> None:
        await self._http.open()

    async def close(self) -> None:
        self._bodies.clear()
        await self._http.close()

    async def fetch(self) -> AsyncIterator[Record]:
        """Crawl breadth first from the start URLs, up to `max_records` pages.

        A start page that cannot be fetched stops the fetch with a
        ConnectorError: without it the Source's pages are unknown, and the
        Pipeline would remove them all. A followed link that fails (a broken
        link, a page robots.txt forbids) is passed over and logged; if it
        held a Record, the Pipeline removes it, and the next run that reaches
        it brings it back (ADR 0006).
        """
        self._bodies.clear()
        self._robots.clear()
        limit = self.config.max_records
        #: URLs queued or fetched (as asked for, and as redirected to).
        seen: set[str] = set()
        yielded: set[str] = set()
        queue: deque[tuple[str, int, str]] = deque()  # (url, depth, site it was found from)
        for url in self.config.urls:
            url = _without_fragment(url)
            if url not in seen:
                seen.add(url)
                queue.append((url, 0, urlsplit(url).netloc))
        while queue and len(yielded) < limit:
            url, depth, site = queue.popleft()
            start = depth == 0
            if not await self._allowed(url):
                if start:
                    raise ConnectorError(f"robots.txt forbids fetching the start page {url}")
                logger.info("Skipping %s: robots.txt forbids it", url)
                continue
            try:
                response = await self._http.get(url)
            except ConnectorError:
                if start:
                    raise
                logger.warning("Skipping %s: it could not be fetched", url, exc_info=True)
                continue
            final = _without_fragment(str(response.url))
            seen.add(final)
            mime = bare_mime_type(response.headers.get("content-type", ""))
            mime = "text/html" if mime in HTML_TYPES else mime
            if mime == "text/html" and depth < self.config.max_depth:
                for link in _links(response.text, final):
                    if link not in seen and self._follows(link, site):
                        seen.add(link)
                        queue.append((link, depth + 1, site))
            if mime not in self._accepted:
                logger.info("Skipping %s: %s is not a MIME type taken", final, mime or "no type")
                continue
            if final in yielded:
                continue
            yielded.add(final)
            body = response.content
            self._bodies[final] = body
            yield self._record(final, response, mime, body, depth)

    async def load(self, record: Record) -> bytes:
        """The page's bytes: as fetch() downloaded them, or downloaded again."""
        body = self._bodies.pop(record.content_ref, None)
        if body is not None:
            return body
        return (await self._http.get(record.content_ref)).content

    def _follows(self, url: str, site: str) -> bool:
        """Whether the crawl follows a link to `url` found on a page of `site`."""
        if self.config.same_site and urlsplit(url).netloc != site:
            return False
        if self._include is not None and not self._include.search(url):
            return False
        return self._exclude is None or not self._exclude.search(url)

    async def _allowed(self, url: str) -> bool:
        """Whether robots.txt lets this connector fetch `url` (always, if it is not asked).

        Each site's robots.txt is read once per fetch. One that cannot be
        read (there is none, say) forbids nothing.
        """
        if not self.config.respect_robots:
            return True
        parts = urlsplit(url)
        site = f"{parts.scheme}://{parts.netloc}"
        if site not in self._robots:
            self._robots[site] = await self._read_robots(f"{site}/robots.txt")
        robots = self._robots[site]
        return robots is None or robots.can_fetch(self.config.user_agent, url)

    async def _read_robots(self, url: str) -> RobotFileParser | None:
        try:
            response = await self._http.get(url)
        except ConnectorError:
            logger.info("No robots.txt read at %s: every page may be fetched", url)
            return None
        robots = RobotFileParser(url)
        robots.parse(response.text.splitlines())
        return robots

    def _record(
        self, url: str, response: httpx.Response, mime: str, body: bytes, depth: int
    ) -> Record:
        charset = response.charset_encoding
        title = _title(body.decode(charset or "utf-8", "replace")) if mime == "text/html" else None
        return Record(
            key=RecordKey(source=self.source, source_id=url),
            content_ref=url,
            mime_type=f"{mime}; charset={charset}" if charset else mime,
            fingerprint=hashlib.sha256(body).hexdigest(),
            metadata={
                "title": title or url.rstrip("/").rsplit("/", 1)[-1] or url,
                "url": url,
                "site": urlsplit(url).netloc,
                "depth": depth,
            },
            provenance=Provenance(fetched_at=datetime.now(UTC), fetched_by="web"),
        )


def _without_fragment(url: str) -> str:
    return urldefrag(url).url


class _LinkParser(HTMLParser):
    """The `href` of every `<a>` (and `<base>`), and the `<title>`'s text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.base: str | None = None
        self.title_parts: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        href = dict(attrs).get("href")
        if tag == "a" and href:
            self.links.append(href.strip())
        elif tag == "base" and href and self.base is None:
            self.base = href.strip()
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)


def _links(html: str, page_url: str) -> list[str]:
    """The http(s) URLs a page links to, absolute and without fragments, in page order."""
    parser = _LinkParser()
    parser.feed(html)
    base = urljoin(page_url, parser.base) if parser.base else page_url
    found: list[str] = []
    for href in parser.links:
        url = _without_fragment(urljoin(base, href))
        if urlsplit(url).scheme in ("http", "https") and url not in found:
            found.append(url)
    return found


def _title(html: str) -> str | None:
    parser = _LinkParser()
    parser.feed(html)
    title = " ".join("".join(parser.title_parts).split())
    return title or None
