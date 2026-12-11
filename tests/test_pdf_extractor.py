"""PDF extraction: one section per page, each carrying its page in its Position."""

from __future__ import annotations

from pdfs import make_pdf

from libai.core import Position
from libai.extractors.pdf import PdfExtractor, PdfExtractorConfig
from libai.testing.contracts import make_record


async def test_each_page_becomes_a_section_with_its_page_number() -> None:
    payload = make_pdf("Roads were rebuilt in 2019.", "Enrolment rose by a third.")

    content = await PdfExtractor(PdfExtractorConfig()).extract(make_record("r.pdf"), payload)

    assert [s.text.strip() for s in content.sections] == [
        "Roads were rebuilt in 2019.",
        "Enrolment rose by a third.",
    ]
    assert [s.position.page for s in content.sections] == [1, 2]


async def test_offsets_run_across_pages_so_sections_never_overlap() -> None:
    payload = make_pdf("First page.", "Second page.")

    content = await PdfExtractor(PdfExtractorConfig()).extract(make_record("r.pdf"), payload)

    first, second = content.sections
    assert first.position == Position(start=0, end=len(first.text), page=1)
    assert second.position.start is not None and second.position.start >= len(first.text)
    assert second.position.end == second.position.start + len(second.text)
