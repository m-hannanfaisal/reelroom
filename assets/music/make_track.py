"""Synthesize the bundled background loop: python -m assets.music.make_track"""

from pathlib import Path

import numpy as np

from app.tools.tts import write_wav

RATE = 22050
CHORD_SECONDS = 4.0
CHORDS = [  # C, A minor, F, G
    (261.63, 329.63, 392.00),
    (220.00, 261.63, 329.63),
    (174.61, 220.00, 261.63),
    (196.00, 246.94, 293.66),
]


def chord(notes: tuple[float, ...]) -> np.ndarray:
    t = np.arange(int(RATE * CHORD_SECONDS)) / RATE
    pad = sum(np.sin(2 * np.pi * f * t) for f in notes) / len(notes)
    pluck = np.zeros_like(t)
    for beat in range(8):
        since = t - beat * 0.5
        tone = np.sin(2 * np.pi * notes[beat % 3] * 2 * t)
        pluck += tone * np.exp(-6 * since.clip(0)) * (since >= 0)
    fade = np.minimum(1, np.minimum(t, CHORD_SECONDS - t) / 0.3)
    return (0.35 * pad + 0.15 * pluck) * fade


if __name__ == "__main__":
    track = np.concatenate([chord(notes) for notes in CHORDS])
    write_wav(Path(__file__).parent / "soft_loop.wav", track, RATE)
