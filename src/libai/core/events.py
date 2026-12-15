"""What an Ingestion Run reports while it runs: typed, serialisable events.

The Pipeline emits one event per thing that happens, in order. Observers
subscribe to them (a progress display, a RunReport) and the StateStore keeps
them, so a run can be inspected after it ended. Every event carries its run's
id and the time it happened, and is a frozen model that round-trips through
JSON: `EVENT_ADAPTER.validate_json(event.model_dump_json())` gives it back.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from libai.core.models import Frozen, RecordKey


class Stage(StrEnum):
    """A stage of the Pipeline that can fail for one Record."""

    CONNECTOR = "connector"  # fetching Records, or loading one's payload
    EXTRACTION = "extraction"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    SINK = "sink"


class SkipReason(StrEnum):
    """Why a Record needed no chunking or embedding this run."""

    FINGERPRINT = "fingerprint"  # same Fingerprint: not even loaded
    SAME_CONTENT = "same_content"  # loaded, but the Content Hash matched


def _now() -> datetime:
    return datetime.now(UTC)


class _Event(Frozen):
    run_id: str
    at: datetime = Field(default_factory=_now)


class RunStarted(_Event):
    """The first event of every run: its `run_id` names the run from here on.

    `retry_of` names the earlier run whose Failed Records this run retries.
    `sources` names the only Sources the run fetched from, None for every one.
    `narrowed` names those of them fetched through a narrower Connector than
    the configured one (a country or a cap chosen in the UI, say): the run removed none
    of their Records, because its fetch did not list the whole Source.
    """

    type: Literal["run_started"] = "run_started"
    retry_of: str | None = None
    sources: tuple[str, ...] | None = None
    narrowed: tuple[str, ...] = ()


class StageStarted(_Event):
    """A Record entering one stage. Its outcome follows: indexed, skipped or failed.

    A Record skipped by its Fingerprint enters no stage, and neither does one
    being removed. One that fails stops in the stage it last entered, which its
    `RecordFailed` names too. The Sink stage is entered once, for every Sink.
    """

    type: Literal["stage_started"] = "stage_started"
    key: RecordKey
    stage: Stage


class RecordSkipped(_Event):
    """A Record that needed no chunking or embedding this run."""

    type: Literal["record_skipped"] = "record_skipped"
    key: RecordKey
    reason: SkipReason


class ChunksIndexed(_Event):
    """A Record whose Chunks replaced everything every Sink held for it."""

    type: Literal["chunks_indexed"] = "chunks_indexed"
    key: RecordKey
    chunks: int


class RecordRemoved(_Event):
    """A Record gone from its Source, taken out of every Sink and the StateStore."""

    type: Literal["record_removed"] = "record_removed"
    key: RecordKey


class RecordFailed(_Event):
    """A Failed Record: the stage that failed and why. The run goes on without it.

    `removing` is set when the Record failed while being removed (ADR 0006),
    rather than while being ingested.
    """

    type: Literal["record_failed"] = "record_failed"
    key: RecordKey
    stage: Stage
    reason: str
    removing: bool = False


class RunFinished(_Event):
    """The last event of every run. `aborted` says why, if the run stopped early."""

    type: Literal["run_finished"] = "run_finished"
    aborted: str | None = None


PipelineEvent = Annotated[
    RunStarted
    | StageStarted
    | RecordSkipped
    | ChunksIndexed
    | RecordRemoved
    | RecordFailed
    | RunFinished,
    Field(discriminator="type"),
]

EVENT_ADAPTER: TypeAdapter[PipelineEvent] = TypeAdapter(PipelineEvent)
