"""Extractor for HTML pages: the text a reader sees, without markup, scripts or menus."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from pydantic import Field

from libai.core import BaseComponent, ComponentConfig, Content, Position, Record, Section

#: Elements that end a line of text: a paragraph, a heading, a list item, a table row.
BLOCKS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
        "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header",
        "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "td", "th",
        "tr", "ul",
    }
)  # fmt: skip

#: Elements that hold no text (and may never be closed): nothing inside them is skipped.
VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)

_CHARSET = re.compile(rb"""<meta[^>]+charset=["']?([\w-]+)""", re.IGNORECASE)


class HtmlExtractorConfig(ComponentConfig):
    #: Elements whose text is left out: code, and the parts of a page around its content.
    skip: list[str] = Field(
        default=["script", "style", "noscript", "template", "svg", "head", "nav", "footer"]
    )
    #: When neither the Record's MIME type nor the page says its encoding.
    encoding: str = "utf-8"


class HtmlExtractor(BaseComponent[HtmlExtractorConfig]):
    """The page's text as one section: a line per paragraph, heading or list item.

    The encoding is the one the Record's MIME type names (`; charset=...`),
    else the one a `<meta charset>` names, else `encoding`. Bytes it cannot
    decode become U+FFFD rather than failing the Record.
    """

    async def extract(self, record: Record, payload: bytes) -> Content:
        html = payload.decode(self._encoding(record, payload), "replace")
        text = html_text(html, skip=frozenset(self.config.skip))
        return Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))

    def _encoding(self, record: Record, payload: bytes) -> str:
        for part in record.mime_type.split(";")[1:]:
            key, _, value = part.partition("=")
            if key.strip().lower() == "charset" and value.strip():
                return _known(value.strip().strip("\"'")) or self.config.encoding
        found = _CHARSET.search(payload[:4096])
        if found:
            return _known(found.group(1).decode("ascii", "replace")) or self.config.encoding
        return self.config.encoding


def _known(encoding: str) -> str | None:
    """`encoding` if Python can decode it, else None."""
    try:
        "".encode(encoding)
    except LookupError:
        return None
    return encoding


class _TextParser(HTMLParser):
    """Collects blocks of text: whitespace collapsed, except inside `<pre>`."""

    def __init__(self, skip: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = skip
        self._skipping: list[str] = []  # the skipped elements open around the parser
        self._pre = 0
        self.blocks: list[str] = []
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._skip and tag not in VOID:
            self._skipping.append(tag)
        elif not self._skipping and tag in BLOCKS:
            self._end_block()
            self._pre += tag == "pre"

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skipping and tag in BLOCKS:
            self._end_block()

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag in self._skipping:  # close it, and anything left open inside it
                del self._skipping[len(self._skipping) - 1 - self._skipping[::-1].index(tag) :]
        elif tag in BLOCKS:
            self._end_block()
            self._pre -= tag == "pre" and self._pre > 0

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self._text.append(data)

    def _end_block(self) -> None:
        raw = "".join(self._text)
        self._text = []
        if self._pre:
            block = "\n".join(line.rstrip() for line in raw.strip("\n").split("\n"))
        else:
            block = " ".join(raw.split())
        if block.strip():
            self.blocks.append(block)

    def text(self) -> str:
        self._end_block()
        # Blocks apart by a blank line, so a recursive chunker cuts between them.
        return "\n\n".join(self.blocks) + "\n" if self.blocks else ""


def html_text(html: str, skip: frozenset[str] = frozenset()) -> str:
    """The text of `html`: a line per block, runs of whitespace as one space."""
    parser = _TextParser(skip)
    parser.feed(html)
    parser.close()
    return parser.text()
