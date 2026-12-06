"""AI clips: a still image plus a motion sentence become a short video through the GPU worker."""

from pathlib import Path

from app.core.gpuconfig import ClipConfig
from app.core.jobs import JobError, JobStore, JobTimeout
from app.tools.images import ImageBackend, KaggleBackend, WorkerState


class ClipError(Exception):
    pass


class ClipBackend:
    def __init__(self, store: JobStore | None, run_id: str, worker: WorkerState, config=None):
        self.store, self.run_id, self.worker = store, run_id, worker
        self.config = config or ClipConfig.from_env()

    def make(self, number: int, image: Path, motion: str, out: Path, timeout: float) -> float:
        """Make one clip at `out`. Returns GPU seconds. Raises ClipError (the scene keeps pan/zoom)."""
        if self.worker.off or self.store is None:
            raise ClipError(self.worker.reason or "the GPU worker is off")
        try:
            suffix = image.suffix.lower() or ".png"
            source = f"{self.run_id}/scene{number}_in{suffix}"
            kind = "image/png" if suffix == ".png" else "image/jpeg"
            self.store.upload(source, image.read_bytes(), kind)
            job_id = self.store.enqueue(
                self.run_id, "clip", self.config.prompt(motion), self.config.params(), source
            )
            try:
                job = self.store.wait(job_id, min(self.config.timeout_s, timeout))
            except JobTimeout as exc:
                if not exc.started:
                    self.store.cancel_pending(job_id)
                    self.worker.off = True
                    self.worker.reason = "the GPU worker is off (no job was picked up)"
                raise
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.store.download(job["result_path"]))
            return float(job.get("gpu_seconds") or 0.0)
        except JobError as exc:
            raise ClipError(f"AI clip failed: {exc}") from None
        except OSError as exc:
            raise ClipError(f"AI clip failed: {type(exc).__name__}") from None


def make_nodes_backends(backend: str, run_id: str):
    """(image backend, clip backend or None) for a run. Full mode is the "kaggle" backend."""
    from app.tools.images import BACKENDS

    if backend == "kaggle":
        return make_gpu_backends(run_id, BACKENDS["stock"]())
    return BACKENDS[backend](), None


def make_gpu_backends(
    run_id: str, fallback: ImageBackend, store: JobStore | None = None
) -> tuple[KaggleBackend, ClipBackend]:
    """The image and clip backends of one Full-mode run. Without Supabase settings the worker
    counts as off from the start and everything falls back to Demo behavior."""
    worker = WorkerState()
    if store is None:
        try:
            store = JobStore.from_env()
        except JobError as exc:
            worker.off, worker.reason = True, f"{exc}; Demo behavior was used"
        else:
            if store is None:
                worker.off = True
                worker.reason = "Supabase is not configured on the server; Demo behavior was used"
    return KaggleBackend(store, run_id, fallback, worker), ClipBackend(store, run_id, worker)
