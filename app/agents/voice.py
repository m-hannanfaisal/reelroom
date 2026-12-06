"""Voice node: one WAV per scene; the audio sets each scene's length."""

from pathlib import Path

import numpy as np

from app.agents.images import reel_dir
from app.core.state import ReelState, Script
from app.tools.ffmpeg import FPS
from app.tools.tts import TTSError, write_wav

PAUSE = 0.3


def scene_texts(script: Script) -> list[str]:
    """The hook opens the first scene and the call to action closes the last."""
    texts = [scene.narration for scene in script.scenes]
    texts[0] = f"{script.hook} {texts[0]}"
    texts[-1] = f"{texts[-1]} {script.cta}"
    return texts


def make_voice(tts, out_dir: Path):
    def voice(state: ReelState) -> dict:
        folder = reel_dir(out_dir, state)
        wavs, slots, track, rate = [], [], [], 0
        try:
            for number, text in enumerate(scene_texts(state.script), 1):
                samples, rate = tts.speak(text)
                path = folder / f"scene{number}.wav"
                write_wav(path, samples, rate)
                wavs.append(str(path))
                # Whole video frames, so the picture and the sound cannot drift apart.
                slot = int(np.ceil((len(samples) / rate + PAUSE) * FPS)) / FPS
                slots.append(float(slot))
                silence = np.zeros(round(slot * rate) - len(samples), dtype=np.float32)
                track += [samples, silence]
        except TTSError as exc:
            return {"status": "failed", "run_log": [*state.run_log, f"voice: {exc}"]}
        narration = folder / "narration.wav"
        write_wav(narration, np.concatenate(track), rate)
        audio = {"scenes": wavs, "slots": slots, "narration": str(narration)}
        entry = f"voice: {len(wavs)} scenes, {sum(slots):.1f} s"
        return {
            "assets": {**state.assets, "audio": audio},
            "status": "voiced",
            "run_log": [*state.run_log, entry],
        }

    return voice
