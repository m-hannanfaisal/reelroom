"""GPU worker: claims jobs from Supabase and makes images and clips.

Run it in a Kaggle notebook (see worker/README.md). Secrets come from environment variables
and are never printed.
"""

import io
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.jobs import JobStore
from worker.models import Models

IDLE_EXIT_S = 10 * 60  # leave after this long without a job
MAX_RUNTIME_S = 11 * 60 * 60  # Kaggle stops a session at 12 hours
POLL_S = 5.0


def say(text: str) -> None:
    print(f"[worker] {text}", flush=True)


def handle(job: dict, store: JobStore, models: Models) -> tuple[str, float]:
    """Make the result, upload it, and return (result path, GPU seconds)."""
    began = time.monotonic()
    params = job.get("params") or {}
    if job["kind"] == "image":
        data, content_type = models.make_image(job["prompt"], params)
        suffix = "png"
    elif job["kind"] == "clip":
        from PIL import Image

        if not job.get("input_path"):
            raise ValueError("a clip job needs an input image")
        image = Image.open(io.BytesIO(store.download(job["input_path"])))
        with tempfile.TemporaryDirectory() as folder:
            data, content_type = models.make_clip(
                job["prompt"], image, params, str(Path(folder) / "clip.mp4")
            )
        suffix = "mp4"
    else:
        raise ValueError(f"unknown job kind {job['kind']!r}")
    result = f"{job['run_id']}/{job['id']}.{suffix}"
    store.upload(result, data, content_type)
    return result, time.monotonic() - began


def run(
    store: JobStore,
    models: Models,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    idle_exit_s: float = IDLE_EXIT_S,
    max_runtime_s: float = MAX_RUNTIME_S,
    poll_s: float = POLL_S,
) -> str:
    """Work until idle for 10 minutes or 11 hours old. Returns why it stopped."""
    began = last_job = clock()
    done = 0
    while True:
        now = clock()
        if now - began >= max_runtime_s:
            say(f"stopping after the maximum runtime; {done} job(s) done")
            return "max_runtime"
        if now - last_job >= idle_exit_s:
            say(f"stopping: no jobs for {idle_exit_s:g} s; {done} job(s) done")
            return "idle"
        job = store.claim()
        if job is None:
            sleep(poll_s)
            continue
        say(f"job {job['id']} ({job['kind']}) started")
        try:
            result, seconds = handle(job, store, models)
            store.complete(job["id"], result, seconds)
            say(f"job {job['id']} done in {seconds:.1f} s")
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the worker
            store.fail(job["id"], f"{type(exc).__name__}: {exc}")
            say(f"job {job['id']} failed: {type(exc).__name__}")
        done += 1
        last_job = clock()


def gpu_problem() -> str | None:
    """Why this machine cannot run the models, or None. Checked before any job is claimed."""
    try:
        import torch
    except ImportError:
        return "torch is not installed"
    if not torch.cuda.is_available():
        return (
            "no usable GPU (torch.cuda.is_available() is False). In Kaggle, open the notebook's "
            "Settings > Accelerator and pick GPU T4, then restart the session"
        )
    return None


def main(check_gpu=gpu_problem) -> int:
    if problem := check_gpu():
        say(f"not starting: {problem}")
        return 1
    if not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SECRET_KEY")):
        say("SUPABASE_URL and SUPABASE_SECRET_KEY must be set")
        return 1
    store = JobStore.from_env()
    run(store, Models())
    return 0


if __name__ == "__main__":
    sys.exit(main())
