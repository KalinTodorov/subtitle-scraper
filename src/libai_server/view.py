"""What the Run view shows: one row per Record, folded from a run's events."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

from libai import (
    ChunksIndexed,
    PipelineEvent,
    RecordFailed,
    RecordKey,
    RecordRemoved,
    RecordSkipped,
    RunReport,
    SkipReason,
    Stage,
    StageStarted,
)

#: The stages a Record goes through, in order, as the view draws them.
STAGES: tuple[Stage, ...] = tuple(Stage)


class Outcome(StrEnum):
    """How a Record's part in the run ended, if it has. Also the row's CSS class."""

    IN_PROGRESS = "in_progress"
    INDEXED = "indexed"
    SKIPPED = "skipped"
    REMOVED = "removed"
    FAILED = "failed"


class StageState(StrEnum):
    """How far a Record got with one stage. Also the stage's CSS class."""

    DONE = "done"
    CURRENT = "current"
    TODO = "todo"


@dataclass
class RecordRow:
    """One Record of a run: the stage it last entered and how it ended, if it has."""

    key: RecordKey
    stage: Stage | None = None
    outcome: Outcome = Outcome.IN_PROGRESS
    label: str = ""

    @property
    def dom_id(self) -> str:
        """An HTML id for the row, stable for the Record whatever its key holds."""
        return "r-" + hashlib.sha1(str(self.key).encode()).hexdigest()[:12]

    def stage_state(self, stage: Stage) -> StageState:
        """How far the Record got with `stage`."""
        if self.stage is None:
            return StageState.TODO
        here, there = STAGES.index(self.stage), STAGES.index(stage)
        if there < here or (there == here and self.outcome is Outcome.INDEXED):
            return StageState.DONE
        return StageState.CURRENT if there == here else StageState.TODO


class Change(NamedTuple):
    """The row an event changed, and whether the event is the first about its Record."""

    row: RecordRow
    new: bool


class RunView:
    """A run's Run Report plus one row per Record, kept up to date event by event."""

    def __init__(self) -> None:
        self.report = RunReport()
        self.rows: dict[RecordKey, RecordRow] = {}

    @property
    def in_progress(self) -> int:
        """Records the run has begun on but not yet finished with."""
        return sum(1 for row in self.rows.values() if row.outcome is Outcome.IN_PROGRESS)

    @classmethod
    def from_events(cls, events: Iterable[PipelineEvent]) -> RunView:
        view = cls()
        for event in events:
            view.apply(event)
        return view

    def apply(self, event: PipelineEvent) -> Change | None:
        """Take one event into account; say which row it changed, if it is about a Record."""
        self.report.apply(event)
        key = getattr(event, "key", None)
        if not isinstance(key, RecordKey):
            return None
        new = key not in self.rows
        row = self.rows.setdefault(key, RecordRow(key=key))
        match event:
            case StageStarted():
                row.stage, row.label = event.stage, f"at {event.stage}"
            case RecordSkipped(reason=SkipReason.FINGERPRINT):
                row.outcome, row.label = Outcome.SKIPPED, "skipped (unchanged)"
            case RecordSkipped(reason=SkipReason.SAME_CONTENT):
                row.outcome, row.label = Outcome.SKIPPED, "skipped (same content)"
            case ChunksIndexed():
                row.outcome, row.label = Outcome.INDEXED, f"indexed ({event.chunks} chunks)"
            case RecordRemoved():
                row.outcome, row.label = Outcome.REMOVED, "removed (gone from its Source)"
            case RecordFailed():
                row.stage = event.stage
                doing = " while removing it" if event.removing else ""
                row.outcome = Outcome.FAILED
                row.label = f"failed at {event.stage}{doing}: {event.reason}"
        return Change(row, new)
