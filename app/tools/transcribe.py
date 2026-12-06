"""faster-whisper word timestamps."""

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.tools.tts import models_dir

MODEL = "base.en"


class TranscribeError(Exception):
    pass


@dataclass
class Word:
    text: str
    start: float
    end: float


def read_wav(path: Path) -> np.ndarray:
    """16-bit mono WAV as 16 kHz floats, which is what Whisper takes.

    Passing samples avoids faster-whisper's own decoder, which breaks with PyAV 19.
    """
    with wave.open(str(path), "rb") as source:
        rate = source.getframerate()
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    samples = pcm.astype(np.float32) / 32768
    times = np.arange(round(len(samples) * 16000 / rate)) / 16000
    return np.interp(times, np.arange(len(samples)) / rate, samples).astype(np.float32)


class WhisperTranscriber:
    def __init__(self):
        self._model = None

    def words(self, path: Path) -> list[Word]:
        try:
            if self._model is None:
                from faster_whisper import WhisperModel

                local = models_dir() / f"whisper-{MODEL}"
                # Without a local copy faster-whisper downloads the model by name.
                name = str(local) if local.exists() else MODEL
                self._model = WhisperModel(name, device="cpu", compute_type="int8")
            segments, _ = self._model.transcribe(
                read_wav(path), language="en", word_timestamps=True
            )
            return [
                Word(w.word.strip(), float(w.start), float(w.end))
                for segment in segments
                for w in segment.words
                if w.word.strip()
            ]
        except Exception as exc:  # model download and decoding raise many types
            raise TranscribeError(f"transcription failed: {type(exc).__name__}: {exc}") from exc
