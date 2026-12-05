"""Kokoro text to speech (runs on CPU), and WAV helpers."""

import os
import wave
from pathlib import Path

import numpy as np

VOICE = "af_heart"
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0"


class TTSError(Exception):
    pass


def models_dir() -> Path:
    return Path(os.getenv("REELROOM_MODELS_DIR") or ".cache/models")


class KokoroTTS:
    def __init__(self, voice: str = VOICE):
        self.voice = voice
        self._model = None

    def speak(self, text: str) -> tuple[np.ndarray, int]:
        """Return mono float samples and their sample rate."""
        if self._model is None:
            model = models_dir() / "kokoro-v1.0.onnx"
            voices = models_dir() / "voices-v1.0.bin"
            if not (model.exists() and voices.exists()):
                raise TTSError(f"Kokoro model files missing in {models_dir()}; get {MODEL_URL}")
            from kokoro_onnx import Kokoro

            self._model = Kokoro(str(model), str(voices))
        try:
            return self._model.create(text, voice=self.voice, speed=1.0, lang="en-us")
        except Exception as exc:  # onnxruntime and the phonemizer raise many types
            raise TTSError(f"speech synthesis failed: {type(exc).__name__}: {exc}") from exc


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
