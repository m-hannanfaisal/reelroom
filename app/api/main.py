"""The FastAPI app: run endpoints, health, and the Gradio UI on the same server."""

import asyncio
import contextlib
import logging
from collections.abc import Callable
from typing import Literal

import gradio as gr
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.api.runs import RunError, RunManager, default_nodes_factory
from app.api.settings import Settings
from app.core.checkpoint import checkpointer_kind, open_checkpointer, ping
from app.core.cleanup import clean_old
from app.core.models import ensure_kokoro_models
from ui.app import build_ui

log = logging.getLogger("reelroom")


class StartBody(BaseModel):
    topic: str = Field(min_length=1)
    goal: str = Field(default="", max_length=500)
    mode: Literal["demo"] = "demo"  # full mode arrives with the GPU worker


class RejectBody(BaseModel):
    feedback: str = Field(min_length=1, max_length=2000)
    target: Literal["script", "images"] | None = None  # gate 2 only; defaults to images


def manager_of(request: Request) -> RunManager:
    return request.app.state.manager


def create_app(
    settings: Settings | None = None,
    nodes_factory: Callable[[str], dict] | None = None,
    saver=None,
) -> FastAPI:
    settings = settings or Settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async with contextlib.AsyncExitStack() as stack:
            live_saver = saver
            if live_saver is None:
                live_saver = stack.enter_context(open_checkpointer())
            factory = nodes_factory or default_nodes_factory(settings)
            app.state.manager = RunManager(settings, live_saver, factory)
            app.state.db_kind = checkpointer_kind() if saver is None else "injected"
            cleaner = asyncio.create_task(cleanup_loop(settings))
            if settings.download_models:
                asyncio.create_task(asyncio.to_thread(fetch_models))
            try:
                yield
            finally:
                cleaner.cancel()

    app = FastAPI(title="ReelRoom", lifespan=lifespan)

    @app.exception_handler(RunError)
    async def run_error(request: Request, exc: RunError):
        return JSONResponse({"detail": exc.message}, status_code=exc.code)

    @app.post("/runs", status_code=202)
    def start_run(body: StartBody, background: BackgroundTasks, request: Request):
        thread_id, job = manager_of(request).start(body.topic, body.goal)
        background.add_task(job)
        return {"thread_id": thread_id}

    @app.get("/runs/{thread_id}")
    def get_run(thread_id: str, request: Request):
        return public(manager_of(request).view(thread_id))

    @app.post("/runs/{thread_id}/approve", status_code=202)
    def approve(thread_id: str, background: BackgroundTasks, request: Request):
        background.add_task(manager_of(request).approve(thread_id))
        return {"thread_id": thread_id}

    @app.post("/runs/{thread_id}/reject", status_code=202)
    def reject(thread_id: str, body: RejectBody, background: BackgroundTasks, request: Request):
        job = manager_of(request).reject(thread_id, body.feedback, body.target)
        background.add_task(job)
        return {"thread_id": thread_id}

    @app.post("/runs/{thread_id}/resume", status_code=202)
    def resume(thread_id: str, background: BackgroundTasks, request: Request):
        background.add_task(manager_of(request).resume(thread_id))
        return {"thread_id": thread_id}

    @app.get("/runs/{thread_id}/video")
    def video(thread_id: str, request: Request):
        path = manager_of(request).video_path(thread_id)
        if path is None:
            raise HTTPException(404, "this run has no video yet")
        return FileResponse(path, media_type="video/mp4", filename="reel.mp4")

    @app.get("/health")
    def health(request: Request):
        try:
            ping(manager_of(request).saver)
        except Exception:  # noqa: BLE001 - the reason could hold connection details
            return JSONResponse({"status": "degraded", "database": "unreachable"}, status_code=503)
        return {"status": "ok", "database": request.app.state.db_kind}

    ui = build_ui(lambda: app.state.manager)
    return gr.mount_gradio_app(
        app, ui, path="/", allowed_paths=[str(settings.outputs_dir.resolve())]
    )


def public(view: dict) -> dict:
    """The API leaves out the server's own file path."""
    return {key: value for key, value in view.items() if key != "video_file"}


async def cleanup_loop(settings: Settings) -> None:
    while True:
        removed = await asyncio.to_thread(
            clean_old, settings.cleanup_folders(), settings.retention_days
        )
        if removed:
            log.info("cleanup removed %d old items", removed)
        await asyncio.sleep(settings.cleanup_hours * 3600)


def fetch_models() -> None:
    try:
        fetched = ensure_kokoro_models()
        log.info("downloaded %s", ", ".join(fetched) or "nothing (already there)")
    except Exception as exc:  # noqa: BLE001 - any failure is logged by type only
        log.error("could not download the Kokoro models: %s", type(exc).__name__)


def build_default_app() -> FastAPI:
    load_dotenv(".env")  # a no-op on the Space, where there is no .env and keys are env vars
    return create_app()


app = build_default_app()
