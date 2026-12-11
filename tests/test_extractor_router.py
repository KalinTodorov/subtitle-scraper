"""The ExtractorRouter hands each Record to the extractor for its MIME type."""

from __future__ import annotations

import pytest
from pdfs import make_pdf

from libai.core import Content, ExtractionError, Record
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.extractors.router import ExtractorRouter
from libai.extractors.text import TextExtractor, TextExtractorConfig
from libai.testing.contracts import make_record


def record_of(mime_type: str) -> Record:
    return make_record("doc").model_copy(update={"mime_type": mime_type})


def router() -> ExtractorRouter:
    return ExtractorRouter(
        {
            "text/plain": TextExtractor(TextExtractorConfig()),
            "application/pdf": PdfExtractor(PdfExtractorConfig()),
        }
    )


async def test_routes_each_record_by_its_mime_type() -> None:
    async with router() as extractor:
        text = await extractor.extract(record_of("text/plain"), b"plain words")
        pdf = await extractor.extract(record_of("application/pdf"), make_pdf("pdf words"))

    assert text.sections[0].text == "plain words"
    assert text.sections[0].position.page is None
    assert pdf.sections[0].text.strip() == "pdf words"
    assert pdf.sections[0].position.page == 1


async def test_a_wildcard_route_takes_any_subtype() -> None:
    extractor = ExtractorRouter({"text/*": TextExtractor(TextExtractorConfig())})

    content = await extractor.extract(record_of("text/markdown"), b"# Title")

    assert content.sections[0].text == "# Title"


async def test_an_unsupported_mime_type_is_an_extraction_error() -> None:
    with pytest.raises(ExtractionError, match="image/png"):
        await router().extract(record_of("image/png"), b"\x89PNG")


class Recording:
    """An extractor that notes when it is opened and closed."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def __aenter__(self) -> Recording:
        self.calls.append("open")
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.calls.append("close")

    async def extract(self, record: Record, payload: bytes) -> Content:
        return Content(sections=())


async def test_opening_the_router_opens_and_closes_its_extractors() -> None:
    child = Recording()

    async with ExtractorRouter({"text/plain": child}):
        assert child.calls == ["open"]

    assert child.calls == ["open", "close"]
