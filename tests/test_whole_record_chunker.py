"""WholeRecordChunker: a short Record becomes one Chunk; each section is kept whole."""

from __future__ import annotations

import pytest

from libai.chunkers.whole import WholeRecordChunker, WholeRecordChunkerConfig
from libai.core import ChunkingError, Content, Position, Section
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.testing.contracts import make_record

RECORD = make_record("indicator")
WORDS = FakeEmbedder(FakeEmbedderConfig())  # its tokens are words


def chunker(max_tokens: int = 100) -> WholeRecordChunker:
    return WholeRecordChunker(WholeRecordChunkerConfig(max_tokens=max_tokens), WORDS)


async def test_a_short_record_is_one_chunk() -> None:
    text = "\nGDP growth (annual %).\n\nAnnual percentage growth rate of GDP.\n"
    content = Content(sections=(Section(text=text, position=Position(start=0, end=len(text))),))

    chunks = await chunker().chunk(RECORD, content)

    assert [(c.text, c.position.start, c.position.end) for c in chunks] == [
        ("GDP growth (annual %).\n\nAnnual percentage growth rate of GDP.", 1, 62)
    ]


async def test_each_section_is_one_chunk_with_its_own_position() -> None:
    content = Content(
        sections=(
            Section(text="Page one.", position=Position(start=0, end=9, page=1)),
            Section(text="   ", position=Position(start=9, end=12, page=1)),
            Section(text="Page two.", position=Position(start=12, end=21, page=2)),
        )
    )

    chunks = await chunker().chunk(RECORD, content)

    assert [(c.ordinal, c.text, c.position) for c in chunks] == [
        (0, "Page one.", Position(start=0, end=9, page=1)),
        (1, "Page two.", Position(start=12, end=21, page=2)),
    ]


async def test_a_section_over_the_token_limit_is_a_chunking_error() -> None:
    content = Content(
        sections=(Section(text="one two three four", position=Position(start=0, end=18)),)
    )

    with pytest.raises(ChunkingError, match="4 tokens"):
        await chunker(max_tokens=3).chunk(RECORD, content)
