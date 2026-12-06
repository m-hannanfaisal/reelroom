"""Fetch the Kokoro model files on first start, so the Docker image stays small."""

import httpx

from app.tools.tts import models_dir

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")


def ensure_kokoro_models() -> list[str]:
    """Download whatever is missing; returns the names fetched."""
    folder = models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name in FILES:
        target = folder / name
        if target.exists():
            continue
        part = target.with_suffix(target.suffix + ".part")
        with httpx.stream("GET", f"{BASE}/{name}", follow_redirects=True, timeout=120) as reply:
            reply.raise_for_status()
            with part.open("wb") as out:
                for chunk in reply.iter_bytes():
                    out.write(chunk)
        part.replace(target)
        fetched.append(name)
    return fetched
