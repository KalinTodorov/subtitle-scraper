"""RecursiveTokenChunker: Chunks under a token limit, cut at the most natural boundary."""

from __future__ import annotations

from libai.chunkers.recursive import RecursiveTokenChunker, RecursiveTokenChunkerConfig
from libai.core import Content, Position, Section
from libai.embedders.fake import FakeEmbedder, FakeEmbedderConfig
from libai.testing.contracts import make_record

RECORD = make_record("notes.txt")
WORDS = FakeEmbedder(FakeEmbedderConfig())  # its tokens are words


def text_content(text: str, start: int = 0) -> Content:
    return Content(
        sections=(Section(text=text, position=Position(start=start, end=start + len(text))),)
    )


async def chunk(text: str, max_tokens: int, overlap: int = 0) -> list[str]:
    chunker = RecursiveTokenChunker(
        RecursiveTokenChunkerConfig(max_tokens=max_tokens, overlap=overlap), WORDS
    )
    return [c.text for c in await chunker.chunk(RECORD, text_content(text))]


async def test_text_under_the_limit_is_one_chunk() -> None:
    assert await chunk("Rice prices rose.\n\nWheat fell.", max_tokens=10) == [
        "Rice prices rose.\n\nWheat fell."
    ]


async def test_paragraphs_are_kept_whole_when_they_fit() -> None:
    text = "Rice prices rose sharply.\n\nWheat fell. Maize held steady."
    assert await chunk(text, max_tokens=6) == [
        "Rice prices rose sharply.",
        "Wheat fell. Maize held steady.",
    ]


async def test_a_long_paragraph_is_cut_at_lines_then_sentences_then_words() -> None:
    # Pieces from every level are then packed, in order, into the fullest Chunks that fit.
    text = "Rice rose.\nWheat fell sharply. Maize held. Barley and oats were flat all year"
    assert await chunk(text, max_tokens=4) == [
        "Rice rose.",
        "Wheat fell sharply.",
        "Maize held. Barley and",
        "oats were flat all",
        "year",
    ]


async def test_text_with_no_separator_is_cut_at_the_longest_prefix_that_fits() -> None:
    assert await chunk("one-two-three-four-five", max_tokens=2) == [
        "one-two-",
        "three-four-",
        "five",
    ]


async def test_consecutive_chunks_share_up_to_the_overlap() -> None:
    text = "a1 b2 c3 d4 e5 f6 g7"
    assert await chunk(text, max_tokens=4, overlap=2) == [
        "a1 b2 c3 d4",
        "c3 d4 e5 f6",
        "e5 f6 g7",
    ]


async def test_positions_are_record_offsets_of_the_exact_chunk_text() -> None:
    text = "  First para here.\n\nSecond para here.  "
    chunker = RecursiveTokenChunker(RecursiveTokenChunkerConfig(max_tokens=3), WORDS)

    chunks = await chunker.chunk(RECORD, text_content(text, start=100))

    assert [(c.text, c.position.start, c.position.end) for c in chunks] == [
        ("First para here.", 102, 118),
        ("Second para here.", 120, 137),
    ]


async def test_no_chunk_is_ever_over_the_token_limit() -> None:
    text = " ".join(f"word{n}." if n % 7 == 0 else f"word{n}" for n in range(300))
    text = text.replace("word50 ", "word50\n").replace("word120 ", "word120\n\n")
    chunker = RecursiveTokenChunker(RecursiveTokenChunkerConfig(max_tokens=9, overlap=3), WORDS)

    chunks = await chunker.chunk(RECORD, text_content(text))

    assert all(WORDS.count_tokens(c.text) <= 9 for c in chunks)
    assert {f"word{n}" for n in range(300)} <= {
        word.strip(".") for c in chunks for word in c.text.split()
    }, "every word lands in some Chunk"


async def test_overlap_reaches_into_a_paragraph_that_fit_whole() -> None:
    text = "a1 b2 c3 d4.\n\ne5 f6 g7 h8.\n\ni9 j10"
    assert await chunk(text, max_tokens=4, overlap=2) == [
        "a1 b2 c3 d4.",
        "c3 d4.\n\ne5 f6",
        "e5 f6 g7 h8.",
        "g7 h8.\n\ni9 j10",
    ]
