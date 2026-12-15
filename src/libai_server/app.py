"""The FastAPI app: run history, the Run view, and its live updates over SSE.

Pages are rendered on the server; HTMX's SSE extension applies the fragments
the stream sends, each one the row of the Record an event was about plus the
run's counts, swapped in out of band.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.templating import Jinja2Templates

from libai import Pipeline, PipelineEvent
from libai_server.live import RunInProgress, Runner
from libai_server.view import STAGES, RunView

TEMPLATES = Path(__file__).parent / "templates"


def create_app(pipeline: Pipeline) -> FastAPI:
    """The web UI over `pipeline`, which the app keeps open while it serves."""
    runner = Runner(pipeline)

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

    @app.get("/", response_class=HTMLResponse)
    async def history(request: Request) -> HTMLResponse:
        """Every Ingestion Run the StateStore kept, newest first, with its Failed Records."""
        reports = list(reversed(await pipeline.runs()))
        live = {r.run_id for r in reports if r.run_id and runner.live(r.run_id)}
        return templates.TemplateResponse(
            request, "history.html", {"reports": reports, "live": live}
        )

    @app.post("/runs")
    async def start_run() -> RedirectResponse:
        """Start a full Ingestion Run in the background and show it."""
        try:
            run_id = await runner.start()
        except RunInProgress as exc:
            raise HTTPException(409, str(exc)) from exc
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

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
    async def run_events(run_id: str, after: int = 0) -> AsyncIterator[ServerSentEvent]:
        """The run's events after the first `after`, as HTML fragments, then `done`.

        A run that is no longer live sends what is left of its kept events.
        """
        following = runner.following(run_id)
        known: Sequence[PipelineEvent] = (
            following.events if following is not None else await pipeline.events(run_id)
        )
        view = RunView.from_events(known[:after])
        rest: AsyncIterator[PipelineEvent] = (
            following.follow(after) if following is not None else _iterate(known[after:])
        )
        async for event in rest:
            change = view.apply(event)
            fragment = templates.get_template("_update.html").render(
                view=view,
                row=change[0] if change else None,
                new=change[1] if change else False,
                live=following is not None and not following.finished,
            )
            yield ServerSentEvent(raw_data=fragment, event="message")
        yield ServerSentEvent(raw_data="", event="done")

    return app


async def _iterate(events: Sequence[PipelineEvent]) -> AsyncIterator[PipelineEvent]:
    for event in events:
        yield event
