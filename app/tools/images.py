"""Image backends behind one generate(prompt, size) call."""

import io
import os
from typing import Protocol

import httpx
from PIL import Image

STYLE_PREFIX = "Cinematic photo, soft natural light, rich color, shallow depth of field. "
REEL_SIZE = (1080, 1920)
PEXELS_URL = "https://api.pexels.com/v1/search"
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


class StockBackend:
    """Pexels portrait search. The photo keeps its own size; the editor crops it."""

    name = "stock"

    def __init__(self, *, timeout: float = 30, transport: httpx.BaseTransport | None = None):
        self.timeout = timeout
        self.transport = transport
        self.used: set[int] = set()  # so a retry or a later scene gets a different photo

    def generate(self, prompt: str, size: tuple[int, int]) -> bytes:
        key = os.getenv("PEXELS_API_KEY")
        if not key:
            raise ImageError("PEXELS_API_KEY is not set (add it to .env)")
        # A style sentence ruins a stock search, so search for the subject only.
        query = prompt.removeprefix(STYLE_PREFIX).strip()[:MAX_QUERY]
        params = {"query": query, "orientation": "portrait", "per_page": 15}
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                found = client.get(PEXELS_URL, params=params, headers={"Authorization": key})
                found.raise_for_status()
                photo = next((p for p in found.json()["photos"] if p["id"] not in self.used), None)
                if photo is None:
                    raise ImageError(f"no unused stock photo for {query!r}")
                # No auth header here: the image host does not need the key.
                image = client.get(photo["src"]["large2x"])
                image.raise_for_status()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ImageError(f"stock search failed: {type(exc).__name__}") from exc
        self.used.add(photo["id"])
        return image.content


class KaggleBackend:
    """FLUX schnell or SDXL-Turbo through the GPU worker (Part 6)."""

    name = "kaggle"

    def generate(self, prompt: str, size: tuple[int, int]) -> bytes:
        raise NotImplementedError("the Kaggle image worker is not built yet (Part 6)")


BACKENDS = {backend.name: backend for backend in (MockBackend, StockBackend, KaggleBackend)}
