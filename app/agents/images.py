"""Images node: a first picture for every scene."""

import hashlib
import io
import re
from pathlib import Path

from PIL import Image

from app.core.state import ReelState, Scene
from app.tools.images import REEL_SIZE, STYLE_PREFIX, ImageBackend, ImageError


def first_prompt(scene: Scene, backend: ImageBackend) -> str:
    if backend.name == "stock" and scene.keywords:
        return STYLE_PREFIX + " ".join(scene.keywords)
    return STYLE_PREFIX + scene.visual_prompt


def render(
    backend: ImageBackend, prompt: str, stem: Path, fallback_prompt: str | None = None
) -> Path:
    """Generate one image and save it with the extension matching its format.

    A GPU backend with a stock fallback also gets the words to search for if it has to fall back.
    """
    if fallback_prompt and getattr(backend, "has_fallback", False):
        data = backend.generate(prompt, REEL_SIZE, fallback_prompt=fallback_prompt)
    else:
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
    # Agent runs get their own folder, so two runs of one topic cannot overwrite each other.
    return out_dir / hashlib.sha256((state.topic + state.run_id).encode()).hexdigest()[:12]


def stock_query(words: list[str]) -> str | None:
    return STYLE_PREFIX + " ".join(words) if words else None


def provenance(backend: ImageBackend) -> dict:
    """Which backend really made the last image, and why not the first choice."""
    return {
        "source": getattr(backend, "source", backend.name),
        "fallback_reason": getattr(backend, "reason", ""),
        "gpu_seconds": getattr(backend, "gpu_seconds", 0.0),
    }


def load_used(backend: ImageBackend, state: ReelState) -> None:
    """Tell a restarted stock backend which photos the run already took."""
    if hasattr(backend, "used"):
        backend.used.update(state.assets.get("used_photos", []))


def used_assets(backend: ImageBackend) -> dict:
    return {"used_photos": sorted(backend.used)} if hasattr(backend, "used") else {}


def parse_feedback(text: str) -> tuple[int | None, str]:
    """ "scene 2: wrists" is about scene 2 only; anything else is about every scene."""
    match = re.match(r"\s*scene\s+(\d+)\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    return (int(match[1]), match[2].strip()) if match else (None, text.strip())


def make_images(backend: ImageBackend, out_dir: Path):
    def images(state: ReelState) -> dict:
        log = list(state.run_log)
        feedback = state.assets.get("image_feedback", "")
        only, words = parse_feedback(feedback)
        previous = {item["scene"]: item for item in state.assets.get("images", [])}
        if only is not None and only not in previous:
            log.append(f"images: there is no scene {only}; nothing redone")
        revision = state.assets.get("revision", 0)
        suffix = f"_r{revision}" if revision else ""
        load_used(backend, state)
        results = []
        for number, scene in enumerate(state.script.scenes, 1):
            if feedback and only is not None and number != only and number in previous:
                results.append(previous[number])
                continue
            prompt = first_prompt(scene, backend)
            wanted = None  # what the critic should expect, when the reviewer changed it
            if only is not None and number == only:
                prompt, wanted = STYLE_PREFIX + words, words
            elif words and only is None:
                prompt = f"{prompt} {words}"
                wanted = f"{scene.visual_prompt} {words}"
            path = credit = None
            found = {}
            fallback = stock_query(words.split()) if only == number else stock_query(scene.keywords)
            try:
                stem = reel_dir(out_dir, state) / f"scene{number}_try1{suffix}"
                path = str(render(backend, prompt, stem, fallback))
                credit = getattr(backend, "credit", None)  # only stock photos have one
                found = provenance(backend)
            except ImageError as exc:
                log.append(f"images: scene {number}: {exc}")
                if feedback and number in previous:
                    results.append(previous[number])  # keep the old picture
                    continue
            item = {"scene": number, "prompt": prompt, "path": path, "credit": credit, **found}
            if wanted:
                item["wanted"] = wanted
            results.append(item)
        assets = {**state.assets, "images": results, **used_assets(backend)}
        return {"assets": assets, "run_log": log}

    return images
