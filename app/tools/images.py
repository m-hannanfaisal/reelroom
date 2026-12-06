"""Image backends behind one generate(prompt, size) call."""

import io
import os
from typing import Protocol

import httpx
from PIL import Image

from app.core import cache
from app.core.gpuconfig import ImageConfig
from app.core.jobs import JobError, JobTimeout

STYLE_PREFIX = "Cinematic photo, soft natural light, rich color, shallow depth of field. "
REEL_SIZE = (1080, 1920)
PIXABAY_URL = "https://pixabay.com/api/"
SEARCH_TTL = 24 * 60 * 60  # Pixabay asks for search results to be cached this long
MAX_QUERY = 100


class ImageError(Exception):
    pass


class ImageBackend(Protocol):
    name: str

    def generate(self, prompt: str, size: tuple[int, int]) -> bytes:
        """Return the encoded image bytes (PNG or JPEG)."""
        ...


class MockBackend:
    """A fixed test image, whatever the prompt."""

    name = "mock"

    def generate(self, prompt: str, size: tuple[int, int]) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", size, (60, 90, 120)).save(buffer, "PNG")
        return buffer.getvalue()


class PixabayBackend:
    """Pixabay photo search. The photo keeps its own size; the editor crops it.

    The caller saves the bytes locally: Pixabay does not allow hotlinking.
    """

    name = "stock"

    def __init__(self, *, timeout: float = 30, transport: httpx.BaseTransport | None = None):
        self.timeout = timeout
        self.transport = transport
        self.used: set[int] = set()  # so a retry or a later scene gets a different photo
        self.credit: dict | None = None  # of the last photo returned

    def generate(self, prompt: str, size: tuple[int, int]) -> bytes:
        self.credit = None
        key = os.getenv("PIXABAY_API_KEY", "").strip()
        if not key:
            raise ImageError("PIXABAY_API_KEY is not set (add it to .env)")
        # A style sentence ruins a stock search, so search for the subject only.
        query = prompt.removeprefix(STYLE_PREFIX).strip()[:MAX_QUERY]
        # Errors name only the exception type: the request URL holds the key.
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                hits = self._search(client, key, query)
                photo = next((hit for hit in hits if hit["id"] not in self.used), None)
                if photo is None:
                    raise ImageError(f"no unused stock photo for {query!r}")
                image = client.get(photo["largeImageURL"])
                image.raise_for_status()
            credit = {"source": "Pixabay", "author": photo["user"], "page_url": photo["pageURL"]}
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ImageError(f"stock search failed: {type(exc).__name__}") from None
        self.used.add(photo["id"])
        self.credit = credit
        return image.content

    def _search(self, client: httpx.Client, key: str, query: str) -> list[dict]:
        params = {
            "q": query,
            "image_type": "photo",
            "orientation": "vertical",
            "safesearch": "true",
            "per_page": 15,
        }
        path = cache.cache_file(cache.cache_dir(), [PIXABAY_URL, params])  # never the key
        record = cache.read(path, SEARCH_TTL) if cache.cache_enabled() else None
        if record:
            return record["hits"]
        response = client.get(PIXABAY_URL, params={"key": key, **params})
        response.raise_for_status()
        hits = response.json()["hits"]
        if cache.cache_enabled():
            cache.write(path, {"hits": hits})
        return hits


STOCK_PROVIDERS = {"pixabay": PixabayBackend}


def make_stock_backend() -> ImageBackend:
    """The stock backend named by STOCK_PROVIDER."""
    provider = (os.getenv("STOCK_PROVIDER") or "pixabay").strip().lower()
    if provider not in STOCK_PROVIDERS:
        raise ImageError(f"unknown STOCK_PROVIDER {provider!r}; use pixabay")
    return STOCK_PROVIDERS[provider]()


BACKENDS = {"mock": MockBackend, "stock": make_stock_backend}


class WorkerState:
    """Shared by the image and clip backends of one run. Once the worker is seen to be off
    (no Supabase settings, or a job nobody picked up), the rest of the run does not wait for it."""

    def __init__(self, off: bool = False, reason: str = ""):
        self.off, self.reason = off, reason


class KaggleBackend:
    """SDXL-Turbo through the GPU worker, with the stock backend as the fallback."""

    name = "kaggle"
    has_fallback = True

    def __init__(self, store, run_id: str, fallback: ImageBackend, worker: WorkerState, config=None):
        self.store, self.run_id, self.fallback, self.worker = store, run_id, fallback, worker
        self.config = config or ImageConfig.from_env()
        self.source, self.reason, self.gpu_seconds = "kaggle", "", 0.0
        self.count = 0

    @property
    def used(self) -> set:
        return self.fallback.used if hasattr(self.fallback, "used") else set()

    @property
    def credit(self) -> dict | None:
        return getattr(self.fallback, "credit", None) if self.source != "kaggle" else None

    def generate(self, prompt: str, size: tuple[int, int], fallback_prompt: str | None = None) -> bytes:
        self.source, self.reason, self.gpu_seconds = "kaggle", "", 0.0
        if self.worker.off:
            reason = self.worker.reason
        else:
            try:
                return self._on_gpu(prompt)
            except JobError as exc:
                reason = self.worker.reason if self.worker.off else f"GPU image failed: {exc}"
        self.source, self.reason = self.fallback.name, reason
        data = self.fallback.generate(fallback_prompt or prompt, size)
        return data

    def _on_gpu(self, prompt: str) -> bytes:
        self.count += 1
        job_id = self.store.enqueue(self.run_id, "image", prompt, self.config.params())
        try:
            job = self.store.wait(job_id, self.config.timeout_s)
        except JobTimeout as exc:
            if not exc.started:
                self.store.cancel_pending(job_id)
                self.worker.off = True
                self.worker.reason = "the GPU worker is off (no job was picked up), so stock photos were used"
            raise
        data = self.store.download(job["result_path"])
        self.gpu_seconds = float(job.get("gpu_seconds") or 0.0)
        return data
