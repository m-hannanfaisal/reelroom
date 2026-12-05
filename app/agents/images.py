"""Images node: a first picture for every scene."""

import hashlib
import io
from pathlib import Path

from PIL import Image

from app.core.state import ReelState, Scene
from app.tools.images import REEL_SIZE, STYLE_PREFIX, ImageBackend, ImageError


def first_prompt(scene: Scene, backend: ImageBackend) -> str:
    if backend.name == "stock" and scene.keywords:
        return STYLE_PREFIX + " ".join(scene.keywords)
    return STYLE_PREFIX + scene.visual_prompt


def render(backend: ImageBackend, prompt: str, stem: Path) -> Path:
    """Generate one image and save it with the extension matching its format."""
    data = backend.generate(prompt, REEL_SIZE)
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            suffix = ".jpg" if image.format == "JPEG" else f".{image.format.lower()}"
    except OSError as exc:
        raise ImageError("backend returned an unreadable image") from exc
    path = stem.with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def reel_dir(out_dir: Path, state: ReelState) -> Path:
    return out_dir / hashlib.sha256(state.topic.encode()).hexdigest()[:12]


def make_images(backend: ImageBackend, out_dir: Path):
    def images(state: ReelState) -> dict:
        log = list(state.run_log)
        results = []
        for number, scene in enumerate(state.script.scenes, 1):
            prompt = first_prompt(scene, backend)
            path = credit = None
            try:
                stem = reel_dir(out_dir, state) / f"scene{number}_try1"
                path = str(render(backend, prompt, stem))
                credit = getattr(backend, "credit", None)  # only stock photos have one
            except ImageError as exc:
                log.append(f"images: scene {number}: {exc}")
            results.append({"scene": number, "prompt": prompt, "path": path, "credit": credit})
        return {"assets": {**state.assets, "images": results}, "run_log": log}

    return images
