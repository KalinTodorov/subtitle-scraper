"""Runs started in the server, and the observer that lets pages follow one as it goes.

A run started here executes as a background task in the server process
(ADR 0005). Its events reach a LiveRun, an observer like the CLI's progress
display, which keeps them in memory so that any number of pages can follow
the run from wherever they joined it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

from libai import Observer, PipelineEvent, RunFinished, RunReport

logger = logging.getLogger(__name__)


class LiveRun:
    """An observer that keeps one run's events, and wakes whoever follows them."""

    def __init__(self) -> None:
        self.events: list[PipelineEvent] = []
        self.finished = False
        #: What stopped the run, if it raised: before its first event, it says why it never began.
        self.error: Exception | None = None
        self._changed = asyncio.Condition()

    @property
    def run_id(self) -> str | None:
        """The run's id, once its first event (RunStarted) has arrived."""
        return self.events[0].run_id if self.events else None

    async def notify(self, event: PipelineEvent) -> None:
        async with self._changed:
            self.events.append(event)
            self.finished = self.finished or isinstance(event, RunFinished)
            self._changed.notify_all()

    async def end(self, error: Exception | None = None) -> None:
        """Mark the run over even if no RunFinished came (it failed to start, say)."""
        async with self._changed:
            self.finished = True
            self.error = error
            self._changed.notify_all()

    async def started(self) -> str:
        """Wait for the run's first event; return its run id."""
        async with self._changed:
            await self._changed.wait_for(lambda: bool(self.events) or self.finished)
        if self.run_id is None:
            reason = f": {self.error}" if self.error is not None else ""
            raise RunNotStarted(
                f"The Ingestion Run ended before it started{reason}"
            ) from self.error
        return self.run_id

    async def follow(self, after: int = 0) -> AsyncIterator[PipelineEvent]:
        """Yield the events after the first `after`, as they arrive, until the run ends."""
        seen = after
        while True:
            async with self._changed:
                await self._changed.wait_for(self._beyond(seen))
                fresh = self.events[seen:]
            for event in fresh:
                yield event
            seen += len(fresh)
            if not fresh and self.finished:
                return

    def _beyond(self, seen: int) -> Callable[[], bool]:
        """Whether there are events past the first `seen`, or none will come."""
        return lambda: len(self.events) > seen or self.finished


class RunNotStarted(Exception):
    """A run ended before its first event: a component failed to open, say."""


class RunInProgress(Exception):
    """A run was asked for while another one is still going."""


#: What starts one run, sending its events to the observers it is given:
#: `lambda observers: pipeline.retry(run_id, observers=observers)`, say.
type Launch = Callable[[Sequence[Observer]], Awaitable[RunReport]]


class Runner:
    """Starts Ingestion Runs in the background, one at a time."""

    def __init__(self) -> None:
        #: The run started last; it stays here after it ends, for pages still following it.
        self.latest: LiveRun | None = None
        self._task: asyncio.Task[None] | None = None

    def following(self, run_id: str) -> LiveRun | None:
        """The run `run_id`, if it was started here last, whether or not it has ended."""
        latest = self.latest
        return latest if latest is not None and latest.run_id == run_id else None

    def live(self, run_id: str) -> LiveRun | None:
        """The run `run_id`, if it was started here and has not ended."""
        run = self.following(run_id)
        return run if run is not None and not run.finished else None

    async def start(self, launch: Launch) -> str:
        """Start the run `launch` starts; return its id once it has started.

        Raises RunInProgress if the run started before it has not ended, and
        RunNotStarted, from what it raised, if the run ended before its first
        event (a retry of a Source no longer configured, say).
        """
        if self.latest is not None and not self.latest.finished:
            raise RunInProgress(f"Run {self.latest.run_id} has not finished")
        live = LiveRun()
        self.latest = live
        self._task = asyncio.create_task(self._execute(launch, live))
        return await live.started()

    async def _execute(self, launch: Launch, live: LiveRun) -> None:
        error: Exception | None = None
        try:
            await launch([live])
        except Exception as exc:
            # The run's RunFinished already says why it stopped; the log keeps the traceback.
            logger.exception("Ingestion Run %s stopped", live.run_id)
            error = exc
        finally:
            await live.end(error)

    async def stop(self) -> None:
        """Cancel the run still going, if any, and wait for it to wind down."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
