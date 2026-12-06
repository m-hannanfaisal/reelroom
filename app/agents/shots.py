"""Full mode: pick the few scenes worth an AI clip (shot planner), then make the clips."""

import re
import time
from pathlib import Path

from app.agents.images import reel_dir
from app.core.gpuconfig import max_clips
from app.core.state import ReelState, Scene
from app.tools.clips import ClipBackend, ClipError

# Words that say something moves. A clip of a still pose is wasted GPU time.
MOVEMENT = {
    "walk", "walks", "walking", "run", "runs", "running", "stretch", "stretches", "stretching",
    "reach", "reaches", "reaching", "lift", "lifts", "lifting", "turn", "turns", "turning",
    "rotate", "rotates", "rotating", "wave", "waves", "waving", "pour", "pours", "pouring",
    "type", "types", "typing", "swing", "swings", "swinging", "jump", "jumps", "jumping",
    "dance", "dances", "dancing", "pan", "pans", "panning", "zoom", "zooms", "tilt", "tilts",
    "push", "pushes", "pull", "pulls", "slowly", "flow", "flows", "flowing", "spin", "spins",
    "bend", "bends", "bending", "shake", "shakes", "shaking", "roll", "rolls", "rolling",
    "move", "moves", "moving", "step", "steps", "stepping", "smile", "smiles", "smiling",
}  # fmt: skip
RESERVE_S = 180  # kept for the voice, captions and editor after the clips
MIN_WAIT_S = 30


def movement_score(scene: Scene) -> int:
    words = re.findall(r"[a-z]+", f"{scene.motion} {scene.visual_prompt}".lower())
    return sum(1 for word in words if word in MOVEMENT)


def make_shot_planner():
    def shot_planner(state: ReelState) -> dict:
        limit = max_clips()
        scored = [(movement_score(s), n) for n, s in enumerate(state.script.scenes, 1) if s.motion.strip()]
        ranked = sorted((item for item in scored if item[0] > 0), key=lambda item: (-item[0], item[1]))
        chosen = {number for _, number in ranked[:limit]}
        scores = {number: score for score, number in scored}
        shots = []
        for number in range(1, len(state.script.scenes) + 1):
            if number in chosen:
                reason = f"clip: its motion text names movement ({scores[number]} cues)"
                shots.append({"scene": number, "kind": "ai_clip", "reason": reason})
                continue
            if not state.script.scenes[number - 1].motion.strip():
                reason = "no motion description"
            elif scores.get(number, 0) == 0:
                reason = "little movement described"
            else:
                reason = f"only {limit} clips per reel"
            shots.append({"scene": number, "kind": "motion_still", "reason": reason})
        log = [*state.run_log, f"shot_planner: clips for scenes {sorted(chosen) or 'none'} (limit {limit})"]
        return {"shots": shots, "run_log": log}

    return shot_planner


def make_clips(clip_backend: ClipBackend, out_dir: Path):
    def clips(state: ReelState) -> dict:
        started = time.monotonic()
        folder = reel_dir(out_dir, state)
        images = {item["scene"]: item for item in state.assets.get("images", [])}
        previous = state.assets.get("clips", {})
        log, results = list(state.run_log), {}
        for shot in state.shots:
            number = shot["scene"]
            key = str(number)
            item = images.get(number)
            record = {"source": "motion_still", "reason": shot["reason"], "path": None,
                      "image": item["path"] if item else None, "gpu_seconds": 0.0}  # fmt: skip
            old = previous.get(key)
            if shot["kind"] != "ai_clip":
                results[key] = record
                continue
            if not item or not item.get("path"):
                record["reason"] = "no image for this scene"
            elif old and old["source"] == "ai_clip" and old["image"] == item["path"]:
                record = old  # same picture as before a redo: keep its clip
            else:
                budget_left = state.budget.max_seconds - (time.monotonic() - started) - RESERVE_S
                if budget_left < MIN_WAIT_S:
                    record["reason"] = "not enough time left in the run budget"
                else:
                    scene = state.script.scenes[number - 1]
                    out = folder / f"scene{number}_clip.mp4"
                    try:
                        gpu = clip_backend.make(number, Path(item["path"]), scene.motion, out, budget_left)
                        record.update(source="ai_clip", reason="", path=str(out), gpu_seconds=gpu)
                    except ClipError as exc:
                        record["reason"] = str(exc)
            if record["source"] != "ai_clip":
                log.append(f"clips: scene {number} kept pan/zoom: {record['reason']}")
            results[key] = record
        made = sum(1 for r in results.values() if r["source"] == "ai_clip")
        log.append(f"clips: {made} AI clip(s) of {len(results)} scenes")
        return {"assets": {**state.assets, "clips": results}, "run_log": log}

    return clips
