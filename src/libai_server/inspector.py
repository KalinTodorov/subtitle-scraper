"""What the Record inspector shows: a Record's Content, with its Chunks' boundaries marked."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import quote

from libai import Chunk, Content, RecordKey, RecordState, Section


def record_url(key: RecordKey) -> str:
    """The inspector's page for the Record `key`. A source id may hold slashes (a path)."""
    return f"/records/{quote(key.source, safe='')}/{quote(key.source_id, safe='/')}"


@dataclass(frozen=True)
class Cut:
    """Where a Chunk starts (`opens`) or ends, inside a section's text."""

    ordinal: int
    opens: bool


#: A section's text in order: plain stretches of text, and the Cuts between them.
type Piece = str | Cut


@dataclass(frozen=True)
class CutSection:
    """One section of Content, with the Cuts of every Chunk that starts or ends in it."""

    section: Section
    pieces: tuple[Piece, ...]


def cut(content: Content, chunks: Sequence[Chunk]) -> list[CutSection]:
    """Mark in each section where each Chunk starts and ends, by character offset.

    Offsets count in the whole Record, so a Chunk running across a page break
    opens in one section and ends in a later one. Where one Chunk ends and the
    next starts at the same place, the end comes first. A section or a Chunk
    without offsets gets no Cuts.
    """
    return [_cut_section(section, chunks) for section in content.sections]


def _cut_section(section: Section, chunks: Sequence[Chunk]) -> CutSection:
    start, end = section.position.start, section.position.end
    if start is None or end is None:
        return CutSection(section, (section.text,))
    marks: list[tuple[int, Cut]] = []
    for chunk in chunks:
        first, last = chunk.position.start, chunk.position.end
        if first is None or last is None:
            continue
        if start <= first < end:
            marks.append((first, Cut(chunk.ordinal, opens=True)))
        if start < last <= end:
            marks.append((last, Cut(chunk.ordinal, opens=False)))
    # Ends before starts at one offset; then by ordinal, so overlaps read in order.
    marks.sort(key=lambda mark: (mark[0], mark[1].opens, mark[1].ordinal))
    pieces: list[Piece] = []
    written_to = start  # the offset up to which the section's text is in `pieces`
    for offset, mark in marks:
        if offset > written_to:
            pieces.append(section.text[written_to - start : offset - start])
            written_to = offset
        pieces.append(mark)
    if written_to < end:
        pieces.append(section.text[written_to - start :])
    return CutSection(section, tuple(pieces))


#: Metadata keys a Record's title is read from, first found wins: a Document's title,
#: an indicator's name.
TITLE_KEYS = ("title", "name")


@dataclass(frozen=True)
class RecordSummary:
    """One line of the Records page: a Record's title and date, from its kept metadata."""

    key: RecordKey
    #: None when the metadata names none (a file, or state kept before Records were).
    title: str | None
    #: The Document's own date (`date`, as the filter fields read it), else when it
    #: was last fetched; `fetched` says which.
    day: str | None
    fetched: bool

    @classmethod
    def of(cls, state: RecordState) -> RecordSummary:
        record = state.record
        if record is None:
            return cls(state.key, None, None, fetched=False)
        title = next((str(record.metadata[k]) for k in TITLE_KEYS if record.metadata.get(k)), None)
        dated = record.metadata.get("date")
        if dated:
            return cls(state.key, title, str(dated)[:10], fetched=False)
        return cls(state.key, title, record.provenance.fetched_at.date().isoformat(), fetched=True)
