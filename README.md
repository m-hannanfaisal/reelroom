# ReelRoom

Takes a niche and a goal and returns a finished 9:16 reel. Work in progress.

## Demo and Full modes

**Demo** needs no GPU: stock photos (Pixabay) with pan and zoom. **Full** adds AI images
(SDXL-Turbo) and up to 3 AI clips (LTX-Video) made by a worker on a free Kaggle GPU. The app and the
worker meet in a Supabase job queue, so the worker can be off: Full mode then falls back to stock
photos and pan/zoom, and the run summary says which backend made each scene and why.

Set up Full mode: run `supabase/migrations/001_jobs.sql` in the Supabase SQL editor, set `SUPABASE_URL` and
`SUPABASE_SECRET_KEY` on the app, and start the worker as described in [worker/README.md](worker/README.md).
Then use `python -m app.agent --topic "..." --mode full`, or pick Full in the web UI.

### Model licenses

- **SDXL-Turbo** is under Stability AI's Community License (see stability.ai/license). It allows research,
  non-commercial and commercial use for individuals and organizations with under $1M annual revenue;
  commercial users must register with Stability AI (free under $1M). Fine for a portfolio demo. Register
  before selling reels to clients.
- **LTX-Video** (`Lightricks/LTX-Video`): the license depends on the model version. The original 0.9
  release used a RAIL-M license (commercial use allowed, with use restrictions). Newer versions use an
  Open Weights License: organizations with annual revenue of $10M or more need a paid commercial license.
  The worker downloads whatever the repo currently serves, so open the license file in the
  Lightricks/LTX-Video repo on Hugging Face, check the version, and record it here:
  **LTX-Video version and license: _not checked yet_.**

Music licenses are in `assets/music/LICENSES.md`.

More in [docs/SPEC.md](docs/SPEC.md).

## Setup

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `PIXABAY_API_KEY`.

Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the
[kokoro-onnx model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0)
in `.cache/models/`. The Whisper model downloads on first use. FFmpeg comes with `imageio-ffmpeg`.

    python -m app.run --topic "3 desk stretches for programmers" --mode demo

## Web app and API

    uvicorn app.api.main:app --port 7860

Open http://localhost:7860 for the UI. The API: `POST /runs`, `GET /runs/{id}`,
`POST /runs/{id}/approve`, `POST /runs/{id}/reject`, `POST /runs/{id}/resume`,
`GET /runs/{id}/video`, `GET /health`. Interactive docs are at `/docs`.
Runs are saved in SQLite, or in Postgres when `DATABASE_URL` is set.

## Deploy to Spaces

1. Create a Hugging Face Space with the **Docker** SDK (free CPU). Push this repo to it.
2. The Space's `README.md` must start with this header:

       ---
       title: ReelRoom
       sdk: docker
       app_port: 7860
       ---

3. In the Space settings add these secrets (never commit them): `GEMINI_API_KEY`,
   `PIXABAY_API_KEY`, and optionally `GROQ_API_KEY` and `DATABASE_URL`.
4. `DATABASE_URL` is the Supabase **session-mode pooler** connection string. Without it runs are
   kept in SQLite on the Space's disk and are lost when the Space restarts. The app creates its
   tables in a separate `reelroom` schema, not in `public`, which Supabase exposes over its REST API.
5. The first start downloads the Kokoro model files (about 350 MB), and Whisper downloads when the
   first reel is made, so the first reel is slow. Free Spaces also sleep when idle and take about
   30 seconds to wake.
6. Outputs and cached responses older than 7 days are deleted at startup and every 24 hours
   (`REELROOM_RETENTION_DAYS`, `CLEANUP_INTERVAL_HOURS`).
7. Keep-alive: `.github/workflows/keepalive.yml` calls `/health` and the Supabase REST API every
   3 days. Add the `SPACE_URL`, `SUPABASE_URL` and `SUPABASE_KEY` (anon key) repository secrets.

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
