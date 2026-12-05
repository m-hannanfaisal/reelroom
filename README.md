# ReelRoom

Takes a niche and a goal and returns a finished 9:16 reel. Work in progress.

## Demo and Full modes

TODO. See [docs/SPEC.md](docs/SPEC.md).

## Setup

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `PIXABAY_API_KEY`.

Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the
[kokoro-onnx model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0)
in `.cache/models/`. The Whisper model downloads on first use. FFmpeg comes with `imageio-ffmpeg`.

    python -m app.run --topic "3 desk stretches for programmers" --mode demo

## Architecture

TODO

## Evals

TODO

## Cost and time per reel

TODO

## What failed and what I changed

TODO

## Licenses

| Part | License |
|---|---|
| Kokoro-82M voice model | Apache 2.0 |
| kokoro-onnx | MIT |
| espeak-ng (used by Kokoro's phonemizer) | GPL 3.0 |
| faster-whisper and Whisper base.en | MIT |
| FFmpeg build from imageio-ffmpeg (with x264) | GPL |
| Music | see [assets/music/LICENSES.md](assets/music/LICENSES.md) |

Stock photos come from Pixabay under the
[Pixabay Content License](https://pixabay.com/service/license-summary/).
