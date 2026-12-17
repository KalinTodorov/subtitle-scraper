"""The Pipeline: Source → Record → Content → Chunk → vector → Sinks → StateStore.

The Pipeline knows only the Protocols in `libai.core`. It never names a
concrete component; the factory in `libai.config` decides which ones it gets.
Besides core it uses `libai.report`, for the RunReport it returns (an observer
like any other, built from core events only), and `libai.retrieval` for search.

Ingestion is the Pipeline's own work. Search it delegates to a Retriever
(`libai.retrieval`): the factory hands it one built from the `retrieval:`
section, and a Pipeline built without one searches its own Embedder and Sinks
through a default Retriever. Either way the search logic lives in the Retriever.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import (
    AsyncExitStack,
    aclosing,
    asynccontextmanager,
    suppress,
)
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self
from uuid import uuid4

from libai.core import (
    Choosable,
    Chunk,
    Chunker,
    ChunksIndexed,
    Connector,
    ConnectorError,
    Content,
    EmbeddedChunk,
    Embedder,
    EmbeddingError,
    Explorable,
    Extractor,
    FilterFields,
    Inspectable,
    Neighbourhood,
    Observer,
    PipelineEvent,
    Record,
    RecordAware,
    RecordFailed,
    RecordInspection,
    RecordKey,
    RecordRemoved,
    RecordSkipped,
    RecordState,
    RecordStatus,
    RunFinished,
    RunStarted,
    SearchFilters,
    SearchHit,
    SearchMode,
    Sink,
    SinkHolding,
    SkipReason,
    Stage,
    StageError,
    StageStarted,
    StateStore,
    open_components,
)
from libai.core.errors import STAGE_ERRORS
from libai.report import RunReport
from libai.retrieval import Retriever


class GraphUnavailableError(RuntimeError):
    """This Pipeline cannot show a neighbourhood: none of its Sinks is Explorable (a graph)."""


class Pipeline:
    """Wires one component per stage and runs Records through them.

    Use it as `async with pipeline:` to keep components open across several
    calls. `run()` and `search()` also work on their own: they open the
    components for the duration of the call and close them afterwards.
    """

    def __init__(
        self,
        *,
        connectors: Sequence[Connector],
        extractor: Extractor,
        chunker: Chunker,
        embedder: Embedder,
        sinks: Sequence[Sink],
        state: StateStore,
        concurrency: int = 1,
        retriever: Retriever | None = None,
    ) -> None:
        if not sinks:
            raise ValueError("A Pipeline needs at least one Sink")
        if concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, not {concurrency}")
        self.connectors = _checked_connectors(connectors)
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.sinks = tuple(sinks)
        self.state = state
        #: How many Records are processed at once.
        self.concurrency = concurrency
        #: The Retriever search delegates to; None means a default over this
        #: Pipeline's own Embedder and Sinks, built when search is called.
        self.retriever = retriever
        self._stack: AsyncExitStack | None = None
        #: The Connectors open while the Pipeline is, each with what closes it. Kept
        #: apart from `_stack` so that `replace_connectors` can close some of them.
        self._open_connectors: list[tuple[Connector, AsyncExitStack]] = []
        #: Ingestion Runs going on now: Connectors are not replaced under one.
        self._runs = 0

    # -- lifecycle ---------------------------------------------------------

    def _components(self) -> list[object]:
        # What the Retriever owns (its Reranker) is not shared like its Embedder and
        # Sinks, so the Pipeline opens it too: search must find it open.
        retriever = [] if self.retriever is None else self.retriever.owned_components()
        return [
            self.extractor,
            self.chunker,
            self.embedder,
            *self.sinks,
            self.state,
            *retriever,
        ]

    async def __aenter__(self) -> Self:
        if self._stack is not None:
            raise RuntimeError("Pipeline is already open")
        self._open_connectors = await _open_each(self.connectors)
        try:
            self._stack = await open_components(self._components())
        except BaseException:
            await _close_each(self._open_connectors)
            self._open_connectors = []
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None
        connectors, self._open_connectors = self._open_connectors, []
        try:
            if stack is not None:
                await stack.aclose()
        finally:
            await _close_each(connectors)

    @asynccontextmanager
    async def _opened(self) -> AsyncIterator[None]:
        """Open the components unless the caller already has."""
        if self._stack is not None:
            yield
            return
        async with self:
            yield

    async def replace_connectors(self, connectors: Sequence[Connector]) -> None:
        """Fetch from `connectors` from now on: Sources added, changed or removed.

        A Connector that is already one of the Pipeline's stays as it is. If
        the Pipeline is open, the new Connectors are opened first, and only
        then are those it no longer has closed; if one fails to open, nothing
        changes. A Source dropped keeps its Records in the Sinks and the
        StateStore, but no run fetches or removes them any more, and
        `record_keys()` no longer lists them.

        Raises ValueError for no Connectors or two sharing a Source name, as the
        constructor does, and RuntimeError while an Ingestion Run is going on.
        """
        checked = _checked_connectors(connectors)
        if self._runs:
            raise RuntimeError("Connectors cannot be replaced while an Ingestion Run is going on")
        if self._stack is None:
            self.connectors = checked
            return
        kept = [(c, stack) for c, stack in self._open_connectors if any(c is n for n in checked)]
        added = [c for c in checked if not any(c is k for k, _ in kept)]
        opened = await _open_each(added)
        dropped = [entry for entry in self._open_connectors if entry not in kept]
        self.connectors = checked
        self._open_connectors = [*kept, *opened]
        await _close_each(dropped)

    # -- ingestion ---------------------------------------------------------

    async def run(
        self,
        *,
        observers: Sequence[Observer] = (),
        fail_fast: bool = False,
        connectors: Sequence[Connector] | None = None,
    ) -> RunReport:
        """Bring the Sinks in line with the Sources (all, or `connectors`); return what the run did.

        Each Record goes through every stage it needs (see `_process`), up to
        `concurrency` Records at once (see `_process_all`). Once a Source's
        fetch has finished, and every Record it yielded is done, its Records
        that the StateStore knows but the fetch no longer yielded are removed
        (see `_remove_vanished`).

        Every step is sent as an event to `observers`, in order. A Record that
        fails in a stage becomes a Failed Record (a `RecordFailed` event) and
        the run goes on, unless `fail_fast` is set: then the run stops and
        raises the StageError. A fetch that fails stops the run too, with a
        ConnectorError, because the Source's Records are unknown.

        However the run stops (an error, an observer or the StateStore failing,
        cancellation), it still sends `RunFinished` with `aborted` set, to every
        recipient that will take it, and then raises the original error.

        `connectors` limits the run to some Sources: the run fetches from them
        alone, in that order, and leaves every other Source alone. Each must
        name a Source of this Pipeline, and one Source only once. A Connector
        that is one of the Pipeline's own runs its Source in full. Any other
        stands in for the configured Connector of its Source, narrowed (by a
        country or a cap chosen in the UI, say): its fetch does not list the
        whole Source, so the run removes none of that Source's Records, and
        the Records it does not yield wait for the next full run. The run
        opens and closes such a Connector itself. `RunStarted` names the
        Sources the run fetched from, and which were narrowed.

        Raises ValueError, before anything is fetched, if `connectors` is
        empty or names a Source this Pipeline does not, or one twice.
        """
        chosen = self.connectors if connectors is None else self._chosen(connectors)
        narrowed = [c for c in chosen if not any(c is own for own in self.connectors)]
        async with self._opened(), self._running(), await open_components(narrowed):
            return await self._run(
                observers,
                fail_fast,
                connectors=chosen,
                sources=None if connectors is None else tuple(c.source for c in chosen),
                narrowed=tuple(c.source for c in narrowed),
            )

    @asynccontextmanager
    async def _running(self) -> AsyncIterator[None]:
        """Count an Ingestion Run as going on while inside."""
        self._runs += 1
        try:
            yield
        finally:
            self._runs -= 1

    def _chosen(self, connectors: Sequence[Connector]) -> tuple[Connector, ...]:
        """`connectors`, once each has been checked to name a Source of this Pipeline."""
        if not connectors:
            raise ValueError("A run needs at least one Connector")
        names = [connector.source for connector in connectors]
        if len(set(names)) != len(names):
            raise ValueError(f"A run names a Source twice: {names}")
        unknown = set(names) - {connector.source for connector in self.connectors}
        if unknown:
            raise ValueError(f"No configured Source {sorted(unknown)} in this Pipeline")
        return tuple(connectors)

    async def retry(
        self, run_id: str, *, observers: Sequence[Observer] = (), fail_fast: bool = False
    ) -> RunReport:
        """Run again only the Failed Records of the Ingestion Run `run_id`.

        The retry is an Ingestion Run of its own, kept like any other, whose
        `RunStarted` names `run_id` as `retry_of`. Only the Sources a Failed
        Record came from are fetched again, and of what they yield only those
        Records are processed, exactly as `run()` would (ADR 0007). A Failed
        Record the fetch no longer yields is removed, if the StateStore still
        knows it. Every other Record waits for the next full run.

        Retrying is safe to repeat: a Record that has since been ingested is
        skipped by its Fingerprint, or else replaced whole in every Sink.

        Raises ValueError, before anything is fetched, if the StateStore kept
        no run `run_id`, or if a Failed Record's Source has no Connector in
        this Pipeline: a retry that would silently drop some Failed Records
        is refused rather than run halfway.
        """
        async with self._opened():
            events = await self.state.events(run_id)
            if not events:
                raise ValueError(f"No Ingestion Run {run_id!r} was kept")
            failed = frozenset(f.key for f in RunReport.from_events(events).failed)
            unknown = {key.source for key in failed} - {c.source for c in self.connectors}
            if unknown:
                raise ValueError(f"No Connector for the Source(s) {sorted(unknown)}")
            async with self._running():
                return await self._run(observers, fail_fast, only=failed, retry_of=run_id)

    async def _run(
        self,
        observers: Sequence[Observer],
        fail_fast: bool,
        *,
        only: frozenset[RecordKey] | None = None,
        retry_of: str | None = None,
        connectors: Sequence[Connector] | None = None,
        sources: tuple[str, ...] | None = None,
        narrowed: tuple[str, ...] = (),
    ) -> RunReport:
        """One Ingestion Run over every Record, or over the Records in `only`.

        It fetches from `connectors` (the Pipeline's own by default), and
        removes no Record of a Source in `narrowed`.
        """
        report = RunReport()
        # The StateStore keeps each event before any observer hears of it.
        recipients: tuple[Observer, ...] = (_EventLog(self.state), report, *observers)
        run = _Run(run_id=uuid4().hex, observers=recipients, fail_fast=fail_fast, only=only)
        try:
            started = RunStarted(
                run_id=run.run_id, retry_of=retry_of, sources=sources, narrowed=narrowed
            )
            await run.emit(started)
            for connector in self.connectors if connectors is None else connectors:
                if not run.wants_source(connector.source):
                    continue
                seen = await self._process_all(connector, run)
                if connector.source not in narrowed:
                    await self._remove_vanished(connector.source, seen, run)
        except BaseException as exc:
            await run.abort(_describe(exc))
            raise
        await run.emit(RunFinished(run_id=run.run_id))
        return report

    async def _process_all(self, connector: Connector, run: _Run) -> set[RecordKey]:
        """Process every Record `connector` yields, `concurrency` at a time; return their keys.

        A Record is fetched only once a slot is free, so a fast Source does not
        pile up Records ahead of the slow stages, and with one slot the next
        Record is not even fetched until the one before is done.

        A Record yielded again while its first copy is still in progress waits
        for that copy, so the last copy is the one that stays, as it would one
        at a time.

        If anything stops the run (a failed fetch, `fail_fast`), the Records
        still in progress are cancelled, and the run raises the first error.
        A cancelled Record keeps whatever state it had reached, so the next run
        takes it up again (a `pending` one is written again in full).
        """
        seen: set[RecordKey] = set()
        slots = asyncio.Semaphore(self.concurrency)
        latest: dict[RecordKey, asyncio.Task[None]] = {}

        async def process_in_slot(record: Record, earlier: asyncio.Task[None] | None) -> None:
            if earlier is not None:
                await asyncio.wait([earlier])
            try:
                await self._process(connector, record, run)
            except StageError as error:
                await run.fail(record.key, error)

        try:
            async with asyncio.TaskGroup() as tasks, aclosing(_fetch(connector)) as records:
                while True:
                    await slots.acquire()
                    try:
                        record = await anext(records)
                    except StopAsyncIteration:
                        break
                    if record.key.source != connector.source:
                        raise ValueError(
                            f"{record.key} does not belong to Source {connector.source!r}"
                        )
                    if not run.wants(record.key):
                        slots.release()
                        continue
                    seen.add(record.key)
                    task = tasks.create_task(process_in_slot(record, latest.get(record.key)))
                    # Released however the task ends, even cancelled before it started.
                    task.add_done_callback(lambda _: slots.release())
                    latest[record.key] = task
        except BaseExceptionGroup as group:
            # A TaskGroup gathers errors into a group; the caller gets the first
            # one itself, as when Records were processed one at a time.
            raise group.exceptions[0]  # noqa: B904 (its own __cause__ is kept)
        return seen

    async def _process(self, connector: Connector, record: Record, run: _Run) -> None:
        """Take one Record as far as it needs to go, and say how far it went.

        A Record that is done with the same Fingerprint is skipped before its
        payload is loaded, so skipping costs no download. A Record without a
        Fingerprint is never skipped that way. A Record whose Content Hash
        matches is not chunked or embedded again; only its new Fingerprint is
        stored. Anything else replaces all of the Record's Chunks in every Sink.

        Only a done Record is trusted: a pending one may sit in some Sinks and
        not others, so it is written again whatever its hashes say.

        A failing component raises the StageError for its stage. A failing
        StateStore is not a stage: its error stops the run.
        """
        known = await self.state.get(record.key)
        if known is not None and known.status is not RecordStatus.DONE:
            known = None
        fingerprint_unchanged = (
            known is not None
            and record.fingerprint is not None
            and known.fingerprint == record.fingerprint
        )
        if fingerprint_unchanged:
            if known is not None and known.record is None:  # state kept before Records were
                await self.state.put(known.model_copy(update={"record": record}))
            await run.emit(
                RecordSkipped(run_id=run.run_id, key=record.key, reason=SkipReason.FINGERPRINT)
            )
            return

        async def enter(stage: Stage) -> Stage:
            await run.emit(StageStarted(run_id=run.run_id, key=record.key, stage=stage))
            return stage

        payload = await _in_stage(await enter(Stage.CONNECTOR), connector.load(record))
        content = await _in_stage(
            await enter(Stage.EXTRACTION), self.extractor.extract(record, payload)
        )
        content_hash = content.content_hash()
        if known is not None and known.content_hash == content_hash:
            await self.state.put(
                known.model_copy(update={"fingerprint": record.fingerprint, "record": record})
            )
            await run.emit(
                RecordSkipped(run_id=run.run_id, key=record.key, reason=SkipReason.SAME_CONTENT)
            )
            return

        chunks = await _in_stage(await enter(Stage.CHUNKING), _chunk(self.chunker, record, content))
        vectors = await _in_stage(
            await enter(Stage.EMBEDDING),
            self.embedder.embed_documents([chunk.text for chunk in chunks]),
        )
        identity = self.embedder.identity
        try:
            embedded = [
                EmbeddedChunk(chunk=chunk, vector=tuple(vector), embedder=identity)
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        except ValueError as exc:  # one vector per Chunk is the Embedder's promise
            raise EmbeddingError(f"{len(vectors)} vectors for {len(chunks)} Chunks") from exc
        state = RecordState(
            key=record.key,
            fingerprint=record.fingerprint,
            content_hash=content_hash,
            status=RecordStatus.PENDING,
            record=record,
        )
        # Pending before any Sink is written: if one fails, the next run neither
        # trusts the old Content Hash nor loses track of a Record to remove.
        await self.state.put(state)
        await enter(Stage.SINK)
        for sink in self.sinks:
            await _in_stage(Stage.SINK, _write(sink, record, embedded))
        # Only after every Sink accepted the Record is it done (ADR 0004).
        await self.state.put(state.model_copy(update={"status": RecordStatus.DONE}))
        await run.emit(ChunksIndexed(run_id=run.run_id, key=record.key, chunks=len(embedded)))

    async def _remove_vanished(self, source: str, seen: set[RecordKey], run: _Run) -> None:
        """Remove the Records of `source` that its completed fetch did not yield.

        Called only after a fetch ran to the end: a fetch that fails raises
        before this, so a Source that is unreachable never empties the Sinks.
        Each Record leaves every Sink first and the StateStore last, so if a
        Sink fails, the StateStore still knows it and the next run retries.
        """
        for key in await self.state.keys(source):
            if key in seen or not run.wants(key):
                continue
            try:
                for sink in self.sinks:
                    await _in_stage(Stage.SINK, sink.replace(key, []))
            except StageError as error:
                await run.fail(key, error, removing=True)
                continue
            await self.state.delete(key)
            await run.emit(RecordRemoved(run_id=run.run_id, key=key))

    async def runs(self) -> Sequence[RunReport]:
        """A report for every Ingestion Run the StateStore kept, oldest first.

        A run whose process died has no RunFinished event: its report says
        `finished` is False.
        """
        async with self._opened():
            return [
                RunReport.from_events(await self.state.events(run_id))
                for run_id in await self.state.runs()
            ]

    async def events(self, run_id: str) -> Sequence[PipelineEvent]:
        """Every event the StateStore kept for one Ingestion Run, in order."""
        async with self._opened():
            return await self.state.events(run_id)

    # -- inspection --------------------------------------------------------

    async def record_keys(self) -> Sequence[RecordKey]:
        """Every Record the StateStore knows, of every configured Source, sorted."""
        async with self._opened():
            keys = [key for c in self.connectors for key in await self.state.keys(c.source)]
        return sorted(keys, key=lambda key: (key.source, key.source_id))

    async def setting_choices(self, source: str) -> Mapping[str, Sequence[str]]:
        """The values each setting of Source `source` may take, as its Connector spells them.

        Empty for a Connector that cannot say (not `Choosable`) and for a Source
        not configured. Asking may cost a request to the Source; a failure raises.
        """
        connector = next((c for c in self.connectors if c.source == source), None)
        if not isinstance(connector, Choosable):
            return {}
        async with self._opened():
            return await connector.choices()

    async def record_states(self) -> Sequence[RecordState]:
        """What the StateStore keeps of every Record `record_keys()` lists, in that order.

        Each holds the Record as last fetched, metadata and all (title, date),
        when the StateStore kept it; nothing is asked of any Source.
        """
        async with self._opened():
            keys = [key for c in self.connectors for key in await self.state.keys(c.source)]
            states = [state for key in keys if (state := await self.state.get(key)) is not None]
        return sorted(states, key=lambda state: (state.key.source, state.key.source_id))

    async def inspect(self, key: RecordKey) -> RecordInspection | None:
        """The Record `key` as the Pipeline sees it now; None if the StateStore does not know it.

        Its Content and Chunks are worked out again, through the Record's
        Connector and the configured Extractor and Chunker, exactly as a run
        would, but nothing is embedded or written (ADR 0013). If that cannot be
        done (the Record was kept before the StateStore kept Records, its
        Source is not configured, a stage fails), `problem` says why and the
        rest is still there. Each Sink that is `Inspectable` says which Chunks
        it holds.
        """
        async with self._opened():
            state = await self.state.get(key)
            if state is None:
                return None
            sinks = tuple([await _holding(sink, key) for sink in self.sinks])
            try:
                content, chunks = await self._derive(state)
            except _CannotDerive as reason:
                return RecordInspection(state=state, problem=str(reason), sinks=sinks)
            return RecordInspection(state=state, content=content, chunks=chunks, sinks=sinks)

    async def neighbourhood(self, key: RecordKey) -> Neighbourhood | None:
        """What the graph links the Record `key` to; None if the graph does not hold it.

        It comes from the first Sink that is `Explorable` (the Neo4j Sink).
        """
        graph = self._graph()
        async with self._opened():
            return await graph.neighbourhood(key)

    def _graph(self) -> Explorable:
        for sink in self.sinks:
            if isinstance(sink, Explorable):
                return sink
        raise GraphUnavailableError(
            "This Pipeline has no graph: none of the configured Sinks can show a neighbourhood"
        )

    async def _derive(self, state: RecordState) -> tuple[Content, tuple[Chunk, ...]]:
        """Load, extract and chunk the Record `state` keeps, as a run would."""
        record = state.record
        if record is None:
            raise _CannotDerive(
                "The StateStore kept this Record before it kept Records themselves;"
                " the next Ingestion Run that fetches it keeps it."
            )
        connector = next((c for c in self.connectors if c.source == record.key.source), None)
        if connector is None:
            raise _CannotDerive(f"No Connector for the Source {record.key.source!r}")
        try:
            payload = await _in_stage(Stage.CONNECTOR, connector.load(record))
            content = await _in_stage(Stage.EXTRACTION, self.extractor.extract(record, payload))
            chunks = await _in_stage(Stage.CHUNKING, _chunk(self.chunker, record, content))
        except StageError as error:
            raise _CannotDerive(_describe(error)) from error
        return content, tuple(chunks)

    # -- search (delegated to the Retriever) -------------------------------

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | None = None,
        mode: SearchMode | None = None,
        *,
        rerank: bool | None = None,
        expand: bool = False,
    ) -> Sequence[SearchHit]:
        """The `k` Chunks that best answer `query`, best first, among those `filters` keeps.

        The Retriever answers: the one the factory built from `retrieval:`, or,
        without one, a default over this Pipeline's current Embedder and Sinks.
        The Pipeline opens its own components for the call, and what its Retriever
        owns (its Reranker); the Retriever searches. A Retriever injected over other
        components must already have those open.
        Without a `mode`, the Retriever chooses: hybrid when a Sink searches by
        keyword, semantic otherwise. Without `rerank`, it reranks when it has a
        Reranker; False skips it, True fails without one (see `Retriever.search`).
        `expand` adds Records a graph Sink relates to the ones found (ADR 0014).
        """
        retriever = self.active_retriever
        async with self._opened():
            return await retriever.search(query, k, filters, mode, rerank=rerank, expand=expand)

    @property
    def active_retriever(self) -> Retriever:
        """The Retriever `search()` answers through: the injected one, or else a default
        over this Pipeline's current Embedder and Sinks (built afresh on each call).

        Ask it what a search does by default (`default_mode`, `reranker`); search
        through the Pipeline, which opens the components first.
        """
        if self.retriever is not None:
            return self.retriever
        return Retriever(embedder=self.embedder, sinks=self.sinks)

    # -- sync entry points (ADR 0001) ------------------------------------------

    def run_sync(self, *, observers: Sequence[Observer] = (), fail_fast: bool = False) -> RunReport:
        """`run()` for callers without an event loop."""
        return asyncio.run(self.run(observers=observers, fail_fast=fail_fast))

    def retry_sync(
        self, run_id: str, *, observers: Sequence[Observer] = (), fail_fast: bool = False
    ) -> RunReport:
        """`retry()` for callers without an event loop."""
        return asyncio.run(self.retry(run_id, observers=observers, fail_fast=fail_fast))

    def runs_sync(self) -> Sequence[RunReport]:
        """`runs()` for callers without an event loop."""
        return asyncio.run(self.runs())

    def events_sync(self, run_id: str) -> Sequence[PipelineEvent]:
        """`events()` for callers without an event loop."""
        return asyncio.run(self.events(run_id))

    def record_keys_sync(self) -> Sequence[RecordKey]:
        """`record_keys()` for callers without an event loop."""
        return asyncio.run(self.record_keys())

    def inspect_sync(self, key: RecordKey) -> RecordInspection | None:
        """`inspect()` for callers without an event loop."""
        return asyncio.run(self.inspect(key))

    def neighbourhood_sync(self, key: RecordKey) -> Neighbourhood | None:
        """`neighbourhood()` for callers without an event loop."""
        return asyncio.run(self.neighbourhood(key))

    def search_sync(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | None = None,
        mode: SearchMode | None = None,
        *,
        rerank: bool | None = None,
        expand: bool = False,
    ) -> Sequence[SearchHit]:
        """`search()` for callers without an event loop."""
        return asyncio.run(self.search(query, k, filters, mode, rerank=rerank, expand=expand))


# -- helpers ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Run:
    """One Ingestion Run in progress: its id, who hears its events, how it fails."""

    run_id: str
    observers: tuple[Observer, ...]
    fail_fast: bool
    #: The only Records this run processes or removes; None for every Record.
    only: frozenset[RecordKey] | None = None
    #: Records processed at once each emit events; one event reaches every
    #: observer before the next one starts, so all of them hear the same order.
    _emitting: asyncio.Lock = field(default_factory=asyncio.Lock)

    def wants(self, key: RecordKey) -> bool:
        """Whether this run processes (or removes) the Record `key`."""
        return self.only is None or key in self.only

    def wants_source(self, source: str) -> bool:
        """Whether this run fetches from `source` at all."""
        return self.only is None or any(key.source == source for key in self.only)

    async def emit(self, event: PipelineEvent) -> None:
        """Hand `event` to every recipient, in turn.

        A Record cancelled while its event is on the way (a sibling failed
        with `fail_fast`, say) does not stop the delivery halfway: every
        recipient hears the event, or none does.
        """
        await asyncio.shield(self._deliver(event))

    async def _deliver(self, event: PipelineEvent) -> None:
        async with self._emitting:
            for observer in self.observers:
                await observer.notify(event)

    async def abort(self, reason: str) -> None:
        """Send `RunFinished` to each recipient on its own, ignoring any that fail.

        The run is already stopping because of an error; one more from a
        broken observer or StateStore must neither hide it nor keep the
        others from hearing that the run ended.
        """
        event = RunFinished(run_id=self.run_id, aborted=reason)
        async with self._emitting:  # after any event still on its way
            for observer in self.observers:
                with suppress(Exception):
                    await observer.notify(event)

    async def fail(self, key: RecordKey, error: StageError, *, removing: bool = False) -> None:
        """Report a Failed Record; with `fail_fast`, stop the run by raising `error` again."""
        await self.emit(
            RecordFailed(
                run_id=self.run_id,
                key=key,
                stage=error.stage,
                reason=str(error),
                removing=removing,
            )
        )
        if self.fail_fast:
            raise error


@dataclass(frozen=True)
class _EventLog:
    """The observer that keeps every event in the StateStore."""

    state: StateStore

    async def notify(self, event: PipelineEvent) -> None:
        await self.state.add_event(event)


class _CannotDerive(Exception):
    """Why an inspected Record's Content could not be worked out again."""


def _checked_connectors(connectors: Sequence[Connector]) -> tuple[Connector, ...]:
    if not connectors:
        raise ValueError("A Pipeline needs at least one Connector")
    names = [connector.source for connector in connectors]
    if len(set(names)) != len(names):
        # Each Connector's removal pass would delete the other's Records.
        raise ValueError(f"Two Connectors share a Source name: {names}")
    return tuple(connectors)


async def _open_each(
    connectors: Sequence[Connector],
) -> list[tuple[Connector, AsyncExitStack]]:
    """Open each Connector on its own, so each can be closed alone; all or none."""
    opened: list[tuple[Connector, AsyncExitStack]] = []
    try:
        for connector in connectors:
            opened.append((connector, await open_components([connector])))
    except BaseException:
        await _close_each(opened)
        raise
    return opened


async def _close_each(opened: Sequence[tuple[Connector, AsyncExitStack]]) -> None:
    """Close Connectors in the reverse of the order they were opened in."""
    async with AsyncExitStack() as stack:
        for _, closer in opened:
            stack.push_async_callback(closer.aclose)


async def _holding(sink: Sink, key: RecordKey) -> SinkHolding:
    """What `sink` says it holds for `key`, if it can say.

    A Sink that fails to answer is shown as unable to, with the reason, so one
    unreachable store does not hide what the others and the Record show.
    """
    name = type(sink).__name__
    if not isinstance(sink, Inspectable):
        return SinkHolding(sink=name, chunks=None)
    try:
        return SinkHolding(sink=name, chunks=tuple(await sink.chunks(key)))
    except Exception as exc:
        return SinkHolding(sink=name, chunks=None, problem=_describe(exc))


async def _in_stage[T](stage: Stage, step: Awaitable[T]) -> T:
    """Await one component call; whatever it raises becomes the StageError for `stage`."""
    try:
        return await step
    except StageError:
        raise
    except Exception as exc:
        raise STAGE_ERRORS[stage](_describe(exc)) from exc


def _write(sink: Sink, record: Record, chunks: Sequence[EmbeddedChunk]) -> Awaitable[None]:
    """The call that writes a Record to `sink`: with the Record itself if the Sink wants it."""
    if isinstance(sink, RecordAware):
        return sink.replace_record(record, chunks)
    return sink.replace(record.key, chunks)


async def _chunk(chunker: Chunker, record: Record, content: Content) -> list[Chunk]:
    """Cut the Content, and give every Chunk a copy of its Record's filter fields."""
    chunks = await chunker.chunk(record, content)
    filters = FilterFields.from_record(record)  # a malformed field fails the Record here
    return [chunk.model_copy(update={"filters": filters}) for chunk in chunks]


async def _fetch(connector: Connector) -> AsyncGenerator[Record]:
    """`connector.fetch()`, with whatever it raises turned into a ConnectorError.

    Stopping early (a Record failed with `fail_fast`, say) closes the
    Connector's fetch at once if it can be closed, rather than when it is
    garbage-collected.
    """
    records = connector.fetch()
    try:
        async for record in records:
            yield record
    except StageError:
        raise
    except Exception as exc:
        raise ConnectorError(f"fetching from {connector.source!r}: {_describe(exc)}") from exc
    finally:
        if isinstance(records, AsyncGenerator):
            await records.aclose()


def _describe(exc: BaseException) -> str:
    """A one-line reason: the stage for a StageError, else the exception's type."""
    if isinstance(exc, StageError):
        return f"{exc.stage} failed: {exc}"
    return f"{type(exc).__name__}: {exc}"
