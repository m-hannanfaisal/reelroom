"""Visual critic node: score each image and regenerate the weak ones."""

import io
import time
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from app.agents.images import load_used, provenance, reel_dir, render, stock_query, used_assets
from app.core.llm import LLMClient, LLMError, RateLimitError
from app.core.state import ReelState, Scene
from app.tools.images import STYLE_PREFIX, ImageBackend, ImageError

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "critic.md"
PASS_SCORE = 7
MAX_IMAGE_RETRIES = 2
CRITIC_SIDE = 512


class Critique(BaseModel):
    score: int = Field(ge=1, le=10)
    issues: list[str]
    better_prompt: str
    better_keywords: list[str] = Field(default_factory=list)  # for a stock photo search


def downscale(path: str | Path) -> bytes:
    """JPEG with the longest side at most 512 px: fewer vision tokens, same verdict."""
    with Image.open(path) as image:
        small = image.convert("RGB")
    small.thumbnail((CRITIC_SIDE, CRITIC_SIDE))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def retry_prompt(verdict: Critique, scene: Scene, item: dict, backend: ImageBackend) -> str | None:
    """The prompt for the next attempt, or None to keep the current one."""
    if backend.name == "stock":
        # A search takes a few words, so better_prompt is never used here.
        words = " ".join(w.strip() for w in verdict.better_keywords if w.strip())
        if not words and "wanted" not in item:
            words = " ".join(scene.keywords)
    else:
        words = verdict.better_prompt.removeprefix(STYLE_PREFIX).strip()
    return STYLE_PREFIX + words if words else None


def build_prompt(scene: Scene, wanted: str | None = None) -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").format(
        narration=scene.narration, visual_prompt=wanted or scene.visual_prompt, style=STYLE_PREFIX.strip()
    )


def make_visual_critic(llm: LLMClient, backend: ImageBackend, out_dir: Path):
    def visual_critic(state: ReelState) -> dict:
        deadline = time.monotonic() + state.budget.max_seconds
        log = list(state.run_log)
        results = []
        limited = False  # once rate limited, stop calling for the rest of the run
        load_used(backend, state)
        for item in state.assets["images"]:
            if item.get("checked"):  # kept from before a redo
                results.append(item)
                continue
            number = item["scene"]
            scene = state.script.scenes[number - 1]
            prompt, path, credit = item["prompt"], item["path"], item.get("credit")
            best = {**item, "score": None, "accepted": False, "checked": True}
            gpu_spent = item.get("gpu_seconds") or 0.0
            found = {k: item[k] for k in ("source", "fallback_reason") if k in item}
            fallback = stock_query(scene.keywords)
            attempts = 1 + MAX_IMAGE_RETRIES if path and not limited else 0
            for attempt in range(1, attempts + 1):
                try:
                    if attempt > 1:
                        stem = reel_dir(out_dir, state) / f"scene{number}_try{attempt}"
                        path = str(render(backend, prompt, stem, fallback))
                        credit = getattr(backend, "credit", None)
                        found = provenance(backend)
                        gpu_spent += found.pop("gpu_seconds")
                    verdict = llm.generate_structured(
                        build_prompt(scene, item.get("wanted")), Critique, deadline, image=downscale(path)
                    )
                except (ImageError, LLMError) as exc:
                    log.append(f"visual_critic: scene {number} try {attempt}: stopped: {exc}")
                    limited = isinstance(exc, RateLimitError)
                    break
                issues = "; ".join(verdict.issues) or "none"
                log.append(
                    f"visual_critic: scene {number} try {attempt}: score {verdict.score}, "
                    f"issues: {issues}, file: {path}"
                )
                if best["score"] is None or verdict.score > best["score"]:
                    best.update(prompt=prompt, path=path, credit=credit, score=verdict.score, **found)
                if verdict.score >= PASS_SCORE:
                    best["accepted"] = True
                    break
                prompt = retry_prompt(verdict, scene, item, backend) or prompt
                fallback = stock_query([w.strip() for w in verdict.better_keywords if w.strip()]) or fallback
            if not best["accepted"]:
                kept = f"kept {best['path']} (score {best['score']})" if best["path"] else "no image"
                log.append(f"visual_critic: WARNING scene {number} not accepted, {kept}")
            if gpu_spent:
                best["gpu_seconds"] = gpu_spent
            results.append(best)
        unchecked = sum(1 for r in results if r["path"] and r["score"] is None)
        if unchecked:
            total = sum(1 for r in results if r["path"])
            reason = " (rate limited)" if limited else ""
            log.append(f"visual_critic: WARNING {unchecked} of {total} images unchecked{reason}")
        return {
            "assets": {
                **state.assets,
                "images": results,
                "unchecked": unchecked,
                **used_assets(backend),
            },
            "run_log": log,
            "status": "illustrated",
        }

    return visual_critic
