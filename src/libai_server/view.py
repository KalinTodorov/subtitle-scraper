"""What the Run view shows: one row per Record, folded from a run's events."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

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


@dataclass
class RecordRow:
    """One Record of a run: the stage it last entered and how it ended, if it has."""

    key: RecordKey
    stage: Stage | None = None
    #: in_progress, indexed, skipped, removed or failed: also the row's CSS class.
    outcome: str = "in_progress"
    label: str = ""

    @property
    def dom_id(self) -> str:
        """An HTML id for the row, stable for the Record whatever its key holds."""
        return "r-" + hashlib.sha1(str(self.key).encode()).hexdigest()[:12]

    def stage_state(self, stage: Stage) -> str:
        """How far the Record got with `stage`: done, current or todo."""
        if self.stage is None:
            return "todo"
        here, there = STAGES.index(self.stage), STAGES.index(stage)
        if there < here or (there == here and self.outcome == "indexed"):
            return "done"
        return "current" if there == here else "todo"


class RunView:
    """A run's Run Report plus one row per Record, kept up to date event by event."""

    def __init__(self) -> None:
        self.report = RunReport()
        self.rows: dict[RecordKey, RecordRow] = {}

    @classmethod
    def from_events(cls, events: Iterable[PipelineEvent]) -> RunView:
        view = cls()
        for event in events:
            view.apply(event)
        return view

    def apply(self, event: PipelineEvent) -> tuple[RecordRow, bool] | None:
        """Take one event into account.

        Return the row it changed, and whether that row is new, if it is about a Record.
        """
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
                row.outcome, row.label = "skipped", "skipped (unchanged)"
            case RecordSkipped(reason=SkipReason.SAME_CONTENT):
                row.outcome, row.label = "skipped", "skipped (same content)"
            case ChunksIndexed():
                row.outcome, row.label = "indexed", f"indexed ({event.chunks} chunks)"
            case RecordRemoved():
                row.outcome, row.label = "removed", "removed (gone from its Source)"
            case RecordFailed():
                row.stage = event.stage
                doing = " while removing it" if event.removing else ""
                row.outcome = "failed"
                row.label = f"failed at {event.stage}{doing}: {event.reason}"
        return row, new
