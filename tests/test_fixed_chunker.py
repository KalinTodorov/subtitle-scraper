"""FixedSizeChunker: windows of `size` characters that trace back to the text."""

from datetime import UTC, datetime

import pytest

from libai.chunkers.fixed import FixedSizeChunker, FixedSizeChunkerConfig
from libai.config import ConfigError, build_pipeline
from libai.core import Content, Position, Provenance, Record, RecordKey, Section

RECORD = Record(
    key=RecordKey(source="test", source_id="a.txt"),
    content_ref="file:///a.txt",
    mime_type="text/plain",
    provenance=Provenance(fetched_at=datetime(2026, 1, 1, tzinfo=UTC), fetched_by="test"),
)


def text_content(text: str, start: int = 0) -> Content:
    return Content(
        sections=(Section(text=text, position=Position(start=start, end=start + len(text))),)
    )


async def chunk(
    text: str, size: int, overlap: int = 0, start: int = 0
) -> list[tuple[str, int, int]]:
    chunker = FixedSizeChunker(FixedSizeChunkerConfig(size=size, overlap=overlap))
    chunks = await chunker.chunk(RECORD, text_content(text, start))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.key == RECORD.key for c in chunks)
    return [(c.text, c.position.start or 0, c.position.end or 0) for c in chunks]


async def test_text_is_cut_into_windows_of_the_configured_size() -> None:
    assert await chunk("abcdefghij", size=4) == [
        ("abcd", 0, 4),
        ("efgh", 4, 8),
        ("ij", 8, 10),
    ]


async def test_consecutive_windows_share_the_overlap() -> None:
    assert await chunk("abcdefghij", size=4, overlap=2) == [
        ("abcd", 0, 4),
        ("cdef", 2, 6),
        ("efgh", 4, 8),
        ("ghij", 6, 10),
    ]


async def test_positions_are_offsets_in_the_record_not_the_section() -> None:
    assert await chunk("abcdef", size=4, start=100) == [("abcd", 100, 104), ("ef", 104, 106)]


async def test_whitespace_only_windows_are_dropped() -> None:
    chunks = await chunk("abcd    \n   efgh", size=4)
    assert [text for text, _, _ in chunks] == ["abcd", "efgh"]


async def test_empty_content_gives_no_chunks() -> None:
    assert await chunk("", size=4) == []


def test_overlap_must_be_smaller_than_size() -> None:
    config = {
        "sources": [{"type": "files", "path": "."}],
        "extractor": {"type": "text"},
        "chunker": {"type": "fixed", "size": 4, "overlap": 4},
        "embedder": {"type": "fake"},
        "sinks": [{"type": "memory"}],
    }
    with pytest.raises(ConfigError, match="overlap"):
        build_pipeline(config)
