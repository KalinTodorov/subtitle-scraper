"""PageAwareChunker: Chunks may run across pages, and then record the page range."""

from __future__ import annotations

import pytest

from libai.chunkers.page_aware import PageAwareChunker, PageAwareChunkerConfig
from libai.core import Chunk, ChunkingError, Content, Position, Section
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.extractors.pdf import content_from_pages
from libai.testing.contracts import make_record

RECORD = make_record("report.pdf")
WORDS = FakeEmbedder(FakeEmbedderConfig())  # its tokens are words


async def chunk(pages: list[str], max_tokens: int, overlap: int = 0) -> list[Chunk]:
    chunker = PageAwareChunker(
        PageAwareChunkerConfig(max_tokens=max_tokens, overlap=overlap), WORDS
    )
    return list(await chunker.chunk(RECORD, content_from_pages(pages)))


async def test_a_sentence_broken_by_a_page_break_stays_in_one_chunk() -> None:
    chunks = await chunk(["Roads were rebuilt in", "2019 across the north."], max_tokens=20)
    assert [c.text for c in chunks] == ["Roads were rebuilt in\n2019 across the north."]
    # Pages laid end to end: page 1 holds chars 0-21, page 2 chars 21-43.
    assert chunks[0].position == Position(start=0, end=43, page=1, page_end=2)


async def test_a_chunk_on_one_page_has_that_page_and_no_page_end() -> None:
    pages = ["Rice prices rose sharply.", "Wheat fell. Maize held steady across the region."]
    chunks = await chunk(pages, max_tokens=8)
    assert [c.text for c in chunks] == [
        "Rice prices rose sharply.",
        "Wheat fell. Maize held steady across the region.",
    ]
    # Page 2 starts at char 25, where page 1 ends.
    assert [c.position for c in chunks] == [
        Position(start=0, end=25, page=1),
        Position(start=25, end=73, page=2),
    ]


async def test_a_chunk_across_a_blank_page_records_the_whole_range() -> None:
    # A scanned page with no text layer extracts as an empty section.
    chunks = await chunk(["Roads were", "", "rebuilt in 2019."], max_tokens=20)
    assert [c.text for c in chunks] == ["Roads were\n\nrebuilt in 2019."]
    assert chunks[0].position == Position(start=0, end=26, page=1, page_end=3)


async def test_only_pages_left_blank_give_no_chunks() -> None:
    assert await chunk(["", "  \n "], max_tokens=20) == []


async def test_a_chunk_across_sections_without_offsets_is_an_error() -> None:
    # Without offsets there is no honest Position for a Chunk that spans sections.
    pages = Content(
        sections=(
            Section(text="Roads were", position=Position(page=1)),
            Section(text="rebuilt.", position=Position(page=2)),
        )
    )
    chunker = PageAwareChunker(PageAwareChunkerConfig(max_tokens=20), WORDS)
    with pytest.raises(ChunkingError, match="offsets"):
        await chunker.chunk(RECORD, pages)
