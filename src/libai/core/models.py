"""The data that flows through the pipeline: Record → Content → Chunk.

Every model is a frozen Pydantic model. Stages hand each other values, never
mutable objects, so no stage can quietly change what another stage produced.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Frozen(BaseModel):
    """Base for every core model: immutable, and unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RecordKey(Frozen):
    """Identifies a Record: the Source it came from plus that Source's own id."""

    source: str
    source_id: str

    def __str__(self) -> str:
        return f"{self.source}:{self.source_id}"


class Provenance(Frozen):
    """Where and when a Record was fetched, for traceability."""

    fetched_at: datetime
    fetched_by: str  # the connector type, e.g. "files"


class Record(Frozen):
    """One item fetched from a Source, with that Source's metadata (ADR 0002).

    The payload is lazy: a Record holds only `content_ref`, a pointer to the
    bytes. The Pipeline asks the Connector to load them only when it needs
    them, so a Record can be skipped (by Fingerprint) without downloading.
    """

    key: RecordKey
    content_ref: str
    mime_type: str
    fingerprint: str | None = None
    metadata: Mapping[str, Any] = Field(default_factory=dict)
    provenance: Provenance


class Position(Frozen):
    """Where a Chunk or section sits inside its Record.

    Text uses character offsets `[start, end)`; Documents add a page, tables a
    row. Fields that do not apply to a Record's kind stay None. A Chunk that
    runs across pages keeps its first page in `page` and its last in `page_end`;
    on a single page, `page_end` stays None.
    """

    start: int | None = None
    end: int | None = None
    page: int | None = None
    page_end: int | None = None
    row: int | None = None

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> Position:
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError(f"end ({self.end}) is before start ({self.start})")
        if self.page_end is not None and (self.page is None or self.page_end <= self.page):
            raise ValueError(
                f"page_end ({self.page_end}) must come after page ({self.page});"
                " a single page has no page_end"
            )
        return self

    def __str__(self) -> str:
        parts: list[str] = []
        if self.page_end is not None:
            parts.append(f"pages {self.page}-{self.page_end}")
        elif self.page is not None:
            parts.append(f"page {self.page}")
        if self.row is not None:
            parts.append(f"row {self.row}")
        if self.start is not None and self.end is not None:
            parts.append(f"chars {self.start}-{self.end}")
        return ", ".join(parts) or "whole record"


#: What stands between the parts of two sections in a Chunk that spans them:
#: a page break reads as a line break (ADR 0009).
SECTION_JOINER = "\n"


class Section(Frozen):
    """One ordered piece of Content, with its Position."""

    text: str
    position: Position


class Content(Frozen):
    """The readable form of a Record: ordered sections produced by extraction."""

    sections: tuple[Section, ...]

    def content_hash(self) -> str:
        """Content Hash: changes whenever any section's text or position changes."""
        digest = hashlib.sha256()
        for section in self.sections:
            digest.update(section.position.model_dump_json().encode())
            digest.update(section.text.encode())
        return digest.hexdigest()


class Chunk(Frozen):
    """A retrieval-sized piece of a Record's Content."""

    key: RecordKey
    ordinal: int  # 0-based order of this Chunk within its Record
    text: str
    position: Position

    @property
    def chunk_id(self) -> str:
        return f"{self.key}#{self.ordinal}"


class EmbedderIdentity(Frozen):
    """What produced a vector. Vectors from different identities are not comparable."""

    provider: str
    model: str
    dimensions: int


class EmbeddedChunk(Frozen):
    """A Chunk plus its vector: what Sinks receive."""

    chunk: Chunk
    vector: tuple[float, ...]


class SearchHit(Frozen):
    chunk: Chunk
    score: float


class RecordStatus(StrEnum):
    PENDING = "pending"  # being written to the Sinks; they may hold some of it, or none
    DONE = "done"  # every Sink holds exactly this Content


class RecordState(Frozen):
    """What the StateStore remembers about one Record (ADR 0004)."""

    key: RecordKey
    fingerprint: str | None
    content_hash: str
    status: RecordStatus
