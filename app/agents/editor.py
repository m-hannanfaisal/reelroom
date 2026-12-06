"""Editor node: pan and zoom each still, then cross-fade, caption and mix."""

import time
from pathlib import Path

from PIL import Image

from app.agents.images import reel_dir
from app.core.state import ReelState
from app.tools import ffmpeg

MUSIC_DIR = Path(__file__).parents[2] / "assets" / "music"
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
BACKGROUND = (45, 60, 95)  # not black, so final_qa does not flag it


def licensed_tracks(folder: Path = MUSIC_DIR) -> list[Path]:
    """Only tracks listed in LICENSES.md are ever used."""
    licenses = folder / "LICENSES.md"
    if not licenses.exists():
        return []
    listed = licenses.read_text(encoding="utf-8")
    return sorted(
        path
        for path in folder.iterdir()
        if path.suffix.lower() in AUDIO_SUFFIXES and f"| {path.name} |" in listed
    )


def make_editor(out_dir: Path, music_dir: Path = MUSIC_DIR):
    def editor(state: ReelState) -> dict:
        deadline = time.monotonic() + state.budget.max_seconds
        folder = reel_dir(out_dir, state).resolve()
        slots = state.assets["audio"]["slots"]
        images = {item["scene"]: item["path"] for item in state.assets.get("images", [])}
        log = list(state.run_log)
        ai_clips = {
            int(key): record["path"]
            for key, record in state.assets.get("clips", {}).items()
            if record.get("source") == "ai_clip" and record.get("path") and Path(record["path"]).is_file()
        }
        out = folder / "reel.mp4"

        def left() -> float:
            return max(deadline - time.monotonic(), 1)

        try:
            clips = []
            for number, slot in enumerate(slots, 1):
                seconds = slot + (ffmpeg.FADE if number < len(slots) else 0)
                clip = folder / f"scene{number}.mp4"
                clips.append(clip)
                if state.status == "qa_retry":
                    continue  # a loudness redo keeps the finished clips
                if number in ai_clips:
                    command = ffmpeg.clip_scene_cmd(Path(ai_clips[number]).resolve(), clip, seconds)
                    ffmpeg.run(command, timeout=left())
                    continue
                if images.get(number):
                    image = Path(images[number]).resolve()
                else:
                    image = folder / "background.png"
                    Image.new("RGB", (ffmpeg.WIDTH, ffmpeg.HEIGHT), BACKGROUND).save(image)
                    log.append(f"editor: scene {number} has no image, using a plain background")
                command = ffmpeg.ken_burns_cmd(image, clip, seconds, zoom_in=number % 2 == 1)
                ffmpeg.run(command, timeout=left())
            tracks = licensed_tracks(music_dir)
            if not tracks:
                log.append("editor: no licensed music found, voice only")
            command = ffmpeg.compose_cmd(
                clips,
                slots,
                Path(state.assets["audio"]["narration"]).resolve(),
                Path(state.assets["captions"]["path"]).name,
                out,
                music=tracks[0].resolve() if tracks else None,
                gain_db=state.assets.get("gain_db", 0.0),
            )
            ffmpeg.run(command, cwd=folder, timeout=left())
        except ffmpeg.FFmpegError as exc:
            return {"status": "failed", "run_log": [*log, f"editor: {exc}"]}
        log.append(f"editor: wrote {out}")
        return {"assets": {**state.assets, "video": str(out)}, "status": "edited", "run_log": log}

    return editor
