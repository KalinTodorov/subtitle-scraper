"""Position: where a Chunk sits, including a range of pages."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from libai.core import Position


def test_a_position_may_span_a_range_of_pages() -> None:
    position = Position(start=0, end=10, page=3, page_end=4)
    assert (position.page, position.page_end) == (3, 4)
    assert str(position) == "pages 3-4, chars 0-10"


def test_a_single_page_has_no_page_end() -> None:
    assert Position(page=3).page_end is None
    assert str(Position(page=3)) == "page 3"


@pytest.mark.parametrize(
    "fields",
    [
        {"page": 4, "page_end": 3},  # backwards
        {"page": 3, "page_end": 3},  # one page is written without page_end
        {"page_end": 3},  # a range needs its first page
    ],
)
def test_a_bad_page_range_is_rejected(fields: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Position(**fields)
