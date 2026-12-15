"""RunReport: an observer that sums up one Ingestion Run from its events.

The Pipeline does no counting of its own. It hands every event to a RunReport,
as to any other observer, and returns the report. A report can also be rebuilt
later from the events the StateStore kept (`RunReport.from_events`).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from libai.core import (
    ChunksIndexed,
    PipelineEvent,
    RecordFailed,
    RecordRemoved,
    RecordSkipped,
    RunFinished,
    RunStarted,
    SkipReason,
)


class RunReport:
    """What one Ingestion Run did, kept up to date as its events arrive.

    Unlike the frozen core models it changes as the run goes, because it is an
    observer: it is complete once `finished` is True.
    """

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.started_at: datetime | None = None
        self.retry_of: str | None = None  # the run whose Failed Records this one retried
        self.sources: list[str] | None = None  # the only Sources it fetched; None for all
        self.narrowed: list[str] = []  # Sources fetched through a filter: nothing removed
        self.finished_at: datetime | None = None
        self.aborted: str | None = None  # why the run stopped early, if it did
        self.skipped = 0  # Records left alone because their Fingerprint had not changed
        self.same_content = 0  # Fingerprint changed, Content Hash did not: not re-embedded
        self.ingested = 0  # Records chunked, embedded and replaced in every Sink
        self.removed = 0  # Records gone from their Source, so taken out of every Sink
        self.chunks = 0  # Chunks written to the Sinks
        self.failed: list[RecordFailed] = []  # Failed Records, in the order they failed

    @classmethod
    def from_events(cls, events: Iterable[PipelineEvent]) -> RunReport:
        """Rebuild the report of a past run from the events the StateStore kept."""
        report = cls()
        for event in events:
            report.apply(event)
        return report

    async def notify(self, event: PipelineEvent) -> None:
        self.apply(event)

    def apply(self, event: PipelineEvent) -> None:
        """Take one event into account."""
        match event:
            case RunStarted():
                self.run_id, self.started_at = event.run_id, event.at
                self.retry_of = event.retry_of
                self.sources = None if event.sources is None else list(event.sources)
                self.narrowed = list(event.narrowed)
            case RecordSkipped(reason=SkipReason.FINGERPRINT):
                self.skipped += 1
            case RecordSkipped(reason=SkipReason.SAME_CONTENT):
                self.same_content += 1
            case ChunksIndexed():
                self.ingested += 1
                self.chunks += event.chunks
            case RecordRemoved():
                self.removed += 1
            case RecordFailed():
                self.failed.append(event)
            case RunFinished():
                self.finished_at, self.aborted = event.at, event.aborted

    @property
    def records(self) -> int:
        """Every Record the Sources yielded: skipped, ingested or failed."""
        failed_ingesting = sum(1 for failure in self.failed if not failure.removing)
        return self.skipped + self.same_content + self.ingested + failed_ingesting

    @property
    def finished(self) -> bool:
        """Whether the run's last event arrived. A process that died never finishes."""
        return self.finished_at is not None
