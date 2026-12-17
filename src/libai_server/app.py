"""The FastAPI app: run history, the live Run view over SSE, the Sources and their
settings, the Record inspector,
a Record's neighbourhood in the graph, search, and answers that cite the Chunks
they came from.

Pages are rendered on the server; HTMX's SSE extension applies the fragments
the stream sends, each one the row of the Record an event was about plus the
run's counts, swapped in out of band.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qs, quote

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.templating import Jinja2Templates

from libai import (
    ConfigError,
    EmbedderMismatchError,
    GraphUnavailableError,
    Pipeline,
    PipelineConfig,
    PipelineEvent,
    RecordKey,
    RunReport,
    SearchFilters,
    SearchHit,
    SearchMode,
    SearchUnavailableError,
    connector_types,
)
from libai_server.answering import Answer, Answerer, AnswerError
from libai_server.graph import elements, graph_url
from libai_server.inspector import RecordSummary, cut, record_url
from libai_server.live import Launch, RunInProgress, Runner, RunNotStarted
from libai_server.openrouter import is_free
from libai_server.searching import SearchChoice
from libai_server.sources import (
    SourceEditError,
    SourceEditor,
    SourcesFile,
    section_from_form,
    source_fields,
)
from libai_server.starting import (
    ChoiceCache,
    RunRequestError,
    chosen_connectors,
    narrowing_fields,
)
from libai_server.view import STAGES, RunView

TEMPLATES = Path(__file__).parent / "templates"


#: What the answer page says when the server was started without an Answerer.
NO_ANSWERER = (
    "Answering is off: set OPENROUTER_API_KEY in the environment (or in .env) "
    "and restart libai-server."
)


#: The most Chunks one answer is written from: each goes into the prompt.
MAX_ANSWER_CHUNKS = 20


def create_app(
    pipeline: Pipeline,
    answerer: Answerer | None = None,
    *,
    config: PipelineConfig | None = None,
    config_path: Path | None = None,
) -> FastAPI:
    """The web UI over `pipeline`, which the app keeps open while it serves.

    Without an `answerer`, every page but the answer page works as usual.
    `config` is what `pipeline` was built from: without it a run started here
    can choose Sources but not narrow them, since narrowing changes settings
    in a Source's section. `config_path` is the file it was read from: without
    it the Sources can be seen but not added, changed or removed.
    """
    runner = Runner()
    choices = ChoiceCache(pipeline)
    # build_pipeline makes one Connector per `sources:` section, in order.
    sections: dict[str, Mapping[str, Any]] = (
        {}
        if config is None
        else dict(zip((c.source for c in pipeline.connectors), config.sources, strict=True))
    )
    editor = SourceEditor(
        pipeline,
        sections,
        SourcesFile(config_path) if config is not None and config_path is not None else None,
        choices,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with pipeline:
            try:
                yield
            finally:
                await runner.stop()

    app = FastAPI(title="LibAI", lifespan=lifespan)
    templates = Jinja2Templates(directory=TEMPLATES)
    templates.env.globals["stages"] = STAGES
    templates.env.globals["record_url"] = record_url
    templates.env.globals["is_free"] = is_free
    templates.env.globals["graph_url"] = graph_url

    @app.get("/", response_class=HTMLResponse)
    async def history_view(request: Request) -> HTMLResponse:
        """Every Ingestion Run the StateStore kept, newest first, with its Failed Records.

        The form above them starts a run of the Sources chosen, each maybe narrowed.
        """
        return await history_page(request)

    async def history_page(
        request: Request, error: str | None = None, status_code: int = 200
    ) -> HTMLResponse:
        """The run history page, saying `error` above the runs if a run did not start."""
        reports = list(reversed(await pipeline.runs()))
        live_ids = {r.run_id for r in reports if r.run_id and runner.live(r.run_id)}
        context = {
            "reports": reports,
            "live_ids": live_ids,
            "sources": [
                {
                    "name": c.source,
                    "type": sections.get(c.source, {}).get("type"),
                    "narrowable": c.source in sections,
                    "fields": (
                        narrowing_fields(c.source, sections[c.source], await choices.of(c.source))
                        if c.source in sections
                        else []
                    ),
                }
                for c in pipeline.connectors
            ],
            "editable": editor.editable,
            "error": error,
        }
        return templates.TemplateResponse(request, "history.html", context, status_code=status_code)

    @app.get("/sources", response_class=HTMLResponse)
    async def sources_view(request: Request, saved: str = "") -> HTMLResponse:
        """Each Source and its section as the config file has it, to change or remove."""
        return await sources_page(request, notice=saved and f"Saved Source {saved}.")

    async def sources_page(
        request: Request, error: str | None = None, status_code: int = 200, notice: str = ""
    ) -> HTMLResponse:
        written: dict[str, dict[str, Any]] = {}
        if editor.editable:
            try:
                written = editor.written()
            except SourceEditError as exc:
                error = error or str(exc)
        context = {
            "sources": [
                {
                    "name": c.source,
                    "type": sections.get(c.source, {}).get("type"),
                    "settings": _settings_shown(written.get(c.source, {})),
                }
                for c in pipeline.connectors
            ],
            "editable": editor.editable and bool(written),
            "error": error,
            "notice": notice,
        }
        return templates.TemplateResponse(request, "sources.html", context, status_code=status_code)

    def source_form(
        request: Request,
        type_name: str,
        section: Mapping[str, Any] | None,
        *,
        editing: str | None = None,
        error: str | None = None,
        status_code: int = 200,
    ) -> HTMLResponse:
        """The form that adds a Source of `type_name`, or changes the Source `editing`."""
        if not editor.editable:
            raise HTTPException(404, "The server was started without a config file to write to")
        context = {
            "types": connector_types(),
            "type": type_name,
            "fields": source_fields(type_name, section),
            "editing": editing,
            "error": error,
        }
        return templates.TemplateResponse(
            request, "source_form.html", context, status_code=status_code
        )

    @app.get("/sources/new", response_class=HTMLResponse)
    async def new_source(request: Request, type: str = "web") -> HTMLResponse:
        """The form for a new Source, of the type chosen at its top."""
        if type not in connector_types():
            raise HTTPException(404, f"No Source type {type!r}")
        return source_form(request, type, None)

    @app.post("/sources/new", response_model=None)
    async def add_source(request: Request) -> HTMLResponse | RedirectResponse:
        """Add the Source the form describes, to the Pipeline and to the config file."""
        form = parse_qs((await request.body()).decode(), keep_blank_values=True)
        type_name = "".join(form.get("type", []))
        if type_name not in connector_types():
            raise HTTPException(400, f"No Source type {type_name!r}")
        try:
            name = await editor.add(section_from_form(type_name, form))
        except SourceEditError as exc:
            entered = _entered(type_name, form)
            return source_form(request, type_name, entered, error=str(exc), status_code=400)
        return RedirectResponse(f"/sources?saved={quote(name)}", status_code=303)

    @app.get("/sources/{name}/edit", response_class=HTMLResponse)
    async def edit_source(request: Request, name: str) -> HTMLResponse:
        """The form that changes the Source `name`, filled with its section as written."""
        if not editor.editable:
            raise HTTPException(404, "The server was started without a config file to write to")
        try:
            section = editor.written().get(name)
        except SourceEditError as exc:
            return await sources_page(request, str(exc), 409)
        if section is None:
            raise HTTPException(404, f"No Source {name!r}")
        return source_form(request, str(section["type"]), section, editing=name)

    @app.post("/sources/{name}/edit", response_model=None)
    async def change_source(request: Request, name: str) -> HTMLResponse | RedirectResponse:
        """Change the Source `name` as the form says, in the Pipeline and in the config file."""
        form = parse_qs((await request.body()).decode(), keep_blank_values=True)
        type_name = str(sections.get(name, {}).get("type", ""))
        if type_name not in connector_types():
            raise HTTPException(404, f"No Source {name!r}")
        try:
            await editor.change(name, section_from_form(type_name, form))
        except SourceEditError as exc:
            entered = _entered(type_name, form)
            return source_form(
                request, type_name, entered, editing=name, error=str(exc), status_code=400
            )
        return RedirectResponse(f"/sources?saved={quote(name)}", status_code=303)

    @app.post("/sources/{name}/remove", response_model=None)
    async def remove_source(request: Request, name: str) -> HTMLResponse | RedirectResponse:
        """Remove the Source `name` from the Pipeline and the config file. Its Records stay."""
        try:
            await editor.remove(name)
        except SourceEditError as exc:
            return await sources_page(request, str(exc), 400)
        return RedirectResponse("/sources", status_code=303)

    async def start(request: Request, launch: Launch) -> HTMLResponse | RedirectResponse:
        """Start a run in the background and show it, or say on the history page why not."""
        try:
            run_id = await runner.start(launch)
        except RunInProgress as exc:
            return await history_page(request, str(exc), 409)
        except RunNotStarted as exc:
            if isinstance(exc.__cause__, ValueError):  # the library refused the run
                return await history_page(request, str(exc), 400)
            # A component failing to open may name where it connects: the log has it all.
            message = "The Ingestion Run failed before it started; the server log says why"
            return await history_page(request, message, 500)
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.get("/search", response_class=HTMLResponse)
    async def search(
        request: Request,
        q: str = "",
        k: Annotated[int, Query(ge=1)] = 5,
        country: str = "",
        language: str = "",
        document_type: str = "",
        mode: SearchMode | None = None,
        rerank: bool | None = None,
        expand: bool = False,
    ) -> HTMLResponse:
        """The Chunks that best answer a query, narrowed by country, language and document type.

        `mode` chooses the retrieval mode (semantic, keyword or hybrid) and
        `rerank` whether the Reranker re-scores what it finds; what is not
        chosen is the Pipeline's default (see SearchChoice.of). `expand` adds
        Records a graph Sink relates to the ones found, each saying how. Each result shows its
        score, which searches found it, and links to its Record in the
        inspector. A mode the Pipeline cannot search in (no Sink for it, no
        Reranker, or an index bound to another embedder) says so on the page
        instead of failing the request.
        """
        filters = _filters(country, language, document_type)
        choice = SearchChoice.of(pipeline, mode, rerank, expand)
        hits: Sequence[SearchHit] = []
        error: str | None = None
        if q.strip():
            try:
                hits = await pipeline.search(
                    q,
                    k=k,
                    filters=filters,
                    mode=choice.mode,
                    rerank=choice.rerank,
                    expand=choice.expand,
                )
            except (SearchUnavailableError, EmbedderMismatchError) as exc:
                error = str(exc)
        return templates.TemplateResponse(
            request,
            "search.html",
            {
                "q": q,
                "k": k,
                "country": country,
                "language": language,
                "document_type": document_type,
                "modes": list(SearchMode),
                "choice": choice,
                "can_rerank": pipeline.active_retriever.reranker is not None,
                "can_expand": pipeline.active_retriever.can_expand,
                "hits": hits,
                "error": error,
            },
        )

    @app.get("/answer", response_class=HTMLResponse)
    async def answer(
        request: Request,
        q: str = "",
        k: Annotated[int, Query(ge=1, le=MAX_ANSWER_CHUNKS)] = 5,
        country: str = "",
        language: str = "",
        document_type: str = "",
        model: str = "",
    ) -> HTMLResponse:
        """An answer to a question from the Chunks a search finds, citing them by number.

        `model` picks one of the Answerer's models; empty is its first. Each
        citation links to its Chunk below the answer, and each Chunk to its
        Record. A provider that fails (rate-limited, unreachable, refusing) or a
        Pipeline that cannot search says so on the page; the server goes on.
        """
        filters = _filters(country, language, document_type)
        result: Answer | None = None
        error: str | None = None
        searched = False
        models = answerer.models if answerer is not None else ()
        chosen = model or (models[0] if models else "")
        if q.strip():
            if answerer is None:
                error = NO_ANSWERER
            else:
                try:
                    hits = await pipeline.search(q, k=k, filters=filters)
                    searched = True
                    if hits:
                        result = await answerer.answer(q, hits, chosen or None)
                except (SearchUnavailableError, EmbedderMismatchError, AnswerError) as exc:
                    error = str(exc)
        return templates.TemplateResponse(
            request,
            "answer.html",
            {
                "q": q,
                "k": k,
                "country": country,
                "language": language,
                "document_type": document_type,
                "models": models,
                "model": chosen,
                "answer": result,
                "searched": searched,
                "error": error,
            },
        )

    @app.post("/runs", response_model=None)
    async def start_run(request: Request) -> HTMLResponse | RedirectResponse:
        """Start an Ingestion Run of the Sources the form chose, each maybe narrowed.

        A narrowed Source's Records that its fetch does not yield are not
        removed; they wait for the next full run.
        """
        form = parse_qs((await request.body()).decode(), keep_blank_values=True)
        try:
            connectors = chosen_connectors(form, pipeline, sections)
        except RunRequestError as exc:
            return await history_page(request, str(exc), 400)
        return await start(
            request, lambda observers: pipeline.run(observers=observers, connectors=connectors)
        )

    @app.post("/runs/{run_id}/retry", response_model=None)
    async def retry_run(request: Request, run_id: str) -> HTMLResponse | RedirectResponse:
        """Run again, in the background, only the Failed Records of the run `run_id`.

        Safe to repeat: a Record a retry fixed is skipped by the next one, or
        else replaced whole, so no Sink holds it twice.
        """
        report = RunReport.from_events(await pipeline.events(run_id))
        if report.run_id is None:
            raise HTTPException(404, f"No Ingestion Run {run_id!r}")
        if not report.failed:
            return await history_page(request, f"Run {run_id} has no Failed Records to retry", 400)
        return await start(request, lambda observers: pipeline.retry(run_id, observers=observers))

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    async def run_view(request: Request, run_id: str) -> HTMLResponse:
        """One run's Records and how far each got; a live run keeps updating."""
        live = runner.live(run_id)
        events = list(live.events) if live is not None else await pipeline.events(run_id)
        if not events:
            raise HTTPException(404, f"No Ingestion Run {run_id!r}")
        stream = f"/runs/{run_id}/events?after={len(events)}" if live is not None else None
        context = {"view": RunView.from_events(events), "live": live is not None}
        return templates.TemplateResponse(request, "run.html", {**context, "stream": stream})

    @app.get("/runs/{run_id}/events", response_class=EventSourceResponse)
    async def run_events(
        run_id: str,
        after: int = 0,
        last_event_id: Annotated[int | None, Header()] = None,
    ) -> AsyncIterator[ServerSentEvent]:
        """The run's events after the first `after`, as HTML fragments, then `done`.

        Each is sent with its place in the run as its id, so a browser that
        reconnects (sending the last id it got) resumes after it rather than
        receiving again, and appending again, rows it already has. A run that is
        no longer live sends what is left of its kept events.
        """
        if last_event_id is not None:
            after = max(after, last_event_id + 1)
        following = runner.following(run_id)
        known: Sequence[PipelineEvent] = (
            following.events if following is not None else await pipeline.events(run_id)
        )
        view = RunView.from_events(known[:after])
        rest: AsyncIterator[PipelineEvent] = (
            following.follow(after) if following is not None else _iterate(known[after:])
        )
        async for place, event in _enumerate_from(after, rest):
            change = view.apply(event)
            fragment = templates.get_template("_update.html").render(
                view=view,
                change=change,
                live=following is not None and not following.finished,
            )
            yield ServerSentEvent(raw_data=fragment, event="message", id=str(place))
        yield ServerSentEvent(raw_data="", event="done")

    @app.get("/records", response_class=HTMLResponse)
    async def records(request: Request) -> HTMLResponse:
        """Every Record the StateStore knows, by Source, newest first, each linked to the inspector.

        Each shows its title and date from the metadata the StateStore kept;
        no Source is asked.
        """
        by_source: dict[str, list[RecordSummary]] = {}
        for state in await pipeline.record_states():
            by_source.setdefault(state.key.source, []).append(RecordSummary.of(state))
        for summaries in by_source.values():
            summaries.sort(key=lambda s: s.day or "", reverse=True)
        return templates.TemplateResponse(request, "records.html", {"by_source": by_source})

    @app.get("/records/{source}/{source_id:path}", response_class=HTMLResponse)
    async def record(request: Request, source: str, source_id: str) -> HTMLResponse:
        """One Record: its metadata, its Content cut into Chunks, and which Sinks hold it.

        The Content is worked out again from the Record's Source, so this may
        download its payload (ADR 0013).
        """
        inspection = await pipeline.inspect(RecordKey(source=source, source_id=source_id))
        if inspection is None:
            raise HTTPException(404, f"No Record {source}:{source_id} in the StateStore")
        sections = cut(inspection.content, inspection.chunks) if inspection.content else []
        context = {"inspection": inspection, "sections": sections}
        return templates.TemplateResponse(request, "record.html", context)

    @app.get("/graph/{source}/{source_id:path}", response_class=HTMLResponse)
    async def graph(request: Request, source: str, source_id: str) -> HTMLResponse:
        """A Record's neighbourhood in the graph, drawn with cytoscape.js.

        A Pipeline with no graph Sink says so on the page.
        """
        key = RecordKey(source=source, source_id=source_id)
        context: dict[str, object] = {"key": key, "error": None}
        try:
            neighbourhood = await pipeline.neighbourhood(key)
        except GraphUnavailableError as exc:
            context["error"] = str(exc)
        else:
            if neighbourhood is None:
                raise HTTPException(404, f"The graph holds no Record {key}")
            context |= {"neighbourhood": neighbourhood, "elements": elements(neighbourhood)}
        return templates.TemplateResponse(request, "graph.html", context)

    return app


def _filters(country: str, language: str, document_type: str) -> SearchFilters:
    """The search and answer forms' filter inputs, as SearchFilters."""
    return SearchFilters(
        countries=_values(country),
        languages=_values(language),
        document_types=_values(document_type),
    )


def _values(text: str) -> list[str]:
    """A filter input as the list SearchFilters allows: comma-separated, blank allows all."""
    return [part.strip() for part in text.split(",") if part.strip()]


async def _enumerate_from[T](start: int, items: AsyncIterator[T]) -> AsyncIterator[tuple[int, T]]:
    """`enumerate` for an async iterator."""
    place = start
    async for item in items:
        yield place, item
        place += 1


async def _iterate(events: Sequence[PipelineEvent]) -> AsyncIterator[PipelineEvent]:
    for event in events:
        yield event


def _settings_shown(section: Mapping[str, Any]) -> dict[str, Any]:
    """A section's settings as the Sources page lists them: all but its type and name."""
    return {key: value for key, value in section.items() if key not in ("type", "name")}


def _entered(type_name: str, form: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """What the form held, to fill it again when it is refused; as written if it cannot parse."""
    try:
        return section_from_form(type_name, form)
    except (SourceEditError, ConfigError):
        return {
            key.removeprefix("field."): "".join(values)
            for key, values in form.items()
            if key.startswith("field.")
        }
