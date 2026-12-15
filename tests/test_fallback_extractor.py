"""The FallbackExtractor tries a primary extractor and, if it fails, a secondary one."""

from __future__ import annotations

import pytest

from libai.core import Content, ExtractionError, Position, Record, Section
from libai.extractors.fallback import FallbackExtractor
from libai.testing.contracts import make_record


def content_of(text: str) -> Content:
    return Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))


class Stub:
    """An extractor that gives fixed Content, or raises, and notes its calls."""

    def __init__(self, result: Content | Exception) -> None:
        self.result = result
        self.calls: list[str] = []

    async def __aenter__(self) -> Stub:
        self.calls.append("open")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.calls.append("close")

    async def extract(self, record: Record, payload: bytes) -> Content:
        self.calls.append("extract")
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


RECORD = make_record("doc")


async def test_uses_the_primary_when_it_succeeds() -> None:
    primary, secondary = Stub(content_of("from the pdf")), Stub(content_of("from the text"))

    content = await FallbackExtractor(primary, secondary).extract(RECORD, b"%PDF-")

    assert content == content_of("from the pdf")
    assert secondary.calls == []


async def test_falls_back_to_the_secondary_when_the_primary_raises() -> None:
    primary = Stub(ValueError("Failed to load document (PDFium: Data format error)"))
    secondary = Stub(content_of("from the text"))

    content = await FallbackExtractor(primary, secondary).extract(RECORD, b"%PDF-")

    assert content == content_of("from the text")


async def test_falls_back_when_the_primary_finds_no_text() -> None:
    """A scanned PDF has no text layer: its pages extract as blank sections."""
    blank_pages = Content(
        sections=(
            Section(text="", position=Position(start=0, end=0, page=1)),
            Section(text=" \n", position=Position(start=0, end=2, page=2)),
        )
    )
    secondary = Stub(content_of("from the text"))

    content = await FallbackExtractor(Stub(blank_pages), secondary).extract(RECORD, b"%PDF-")

    assert content == content_of("from the text")


async def test_when_both_fail_the_error_names_both_reasons() -> None:
    primary = Stub(ValueError("PDFium: Data format error"))
    secondary = Stub(ExtractionError("GET http://example.org/doc.txt failed: HTTP 404 Not Found"))

    with pytest.raises(ExtractionError, match=r"(?s)Data format error.*HTTP 404") as raised:
        await FallbackExtractor(primary, secondary).extract(RECORD, b"%PDF-")
    assert isinstance(raised.value.__cause__, ExtractionError)


async def test_opening_it_opens_and_closes_both_extractors() -> None:
    primary, secondary = Stub(content_of("a")), Stub(content_of("b"))

    async with FallbackExtractor(primary, secondary):
        assert (primary.calls, secondary.calls) == (["open"], ["open"])

    assert (primary.calls, secondary.calls) == (["open", "close"], ["open", "close"])


async def test_a_secondary_that_finds_no_text_fails_too() -> None:
    """Blank Content would replace a Record's Chunks with none: that is a failure, not a success."""
    blank = content_of("  ")

    with pytest.raises(ExtractionError, match=r"(?s)Data format error.*no text"):
        await FallbackExtractor(Stub(ValueError("Data format error")), Stub(blank)).extract(
            RECORD, b"%PDF-"
        )
