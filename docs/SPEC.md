# ReelRoom spec

Takes a niche and a goal, returns a finished 9:16 reel: script, voiceover, animated captions,
2–3 AI video clips, pan-and-zoom shots, music, post caption and hashtags.
A person approves the script and the final cut. Free tools only.

## Modes

| | Demo | Full |
|---|---|---|
| GPU | none | Kaggle GPU worker |
| Images | stock photos (Pixabay) | SDXL-Turbo (fp16, 2 steps, 512x896) |
| Motion | pan and zoom on stills | up to 3 AI clips (LTX-Video, 49 frames, about 2 s, held on the last frame), pan and zoom for the rest |

Tests and CI use a third, mock image backend. FLUX.1 schnell was not used (see `docs/gpu-spike.md`).

### Full mode contract

- The app never calls Kaggle directly. It queues rows in the Supabase `jobs` table
  (`supabase/migrations/001_jobs.sql`); the worker (`worker/`) claims them with the `claim_job()`
  function (`FOR UPDATE SKIP LOCKED`), uploads to the private `assets` bucket and marks them done.
- Columns: `id`, `run_id`, `kind` (image, clip), `prompt`, `input_path`, `params`, `status`
  (pending, running, done, failed), `result_path`, `attempts`, `error`, `gpu_seconds`, `locked_at`,
  `created_at`, `updated_at`. RLS is on with no policies; only the secret key (server side) gets in.
- A job stuck `running` for 15 minutes goes back to `pending`; after 3 attempts it fails.
- Image timeout 3 minutes, clip timeout 10 minutes (each clip waited for in turn). A job nobody
  picks up marks the worker as off for the rest of the run and is cancelled, so later scenes do not wait.
- Clip settings (`CLIP_STEPS`, `CLIP_WIDTH`/`CLIP_HEIGHT`, `CLIP_FRAMES` = 8n+1, negative prompt,
  prompt template `app/prompts/clip.md`) live in `app/core/gpuconfig.py` and are read from env.
- Each scene has a one-sentence `motion` (who moves how, camera, lighting) from the scriptwriter. It is the
  clip prompt. The `shot_planner` picks at most 3 scenes with the most movement words.
- **Full mode always falls back to Demo behavior.** Worker off, job failed or timed out:
  use a stock photo and/or a `motion_still`, log why, and finish the reel. The run summary shows,
  per scene, the backend actually used, the reason for any fallback, and GPU seconds.
- Full mode's default time budget is 3600 s (Demo 900 s).

## Graph nodes

The agent (`app/agents/agent.py`, `python -m app.agent`) runs:

    idea -> scriptwriter -> approve_script -> images -> visual_critic -> voice -> captions
         -> editor -> final_qa (-> editor, once per run) -> approve_preview -> finish

Full mode adds `shot_planner -> clips` between `visual_critic` and `voice`; Demo skips them.

- Gate 1 reject sends feedback to `scriptwriter`. Gate 2 reject goes to `scriptwriter` or `images`.
- Budgets per run: steps (node executions), retries (gate rejections), seconds inside nodes.
  A limit ends the run with status `stopped` and a reason.
- Runs resume by thread id from the checkpointer (`CHECKPOINTER=sqlite`; Postgres in Part 7).
- `app/api/main.py` serves the agent: `POST /runs`, `GET /runs/{id}`, `POST /runs/{id}/approve`,
  `/reject`, `/resume`, `GET /runs/{id}/video`, `GET /health`, plus the Gradio UI at `/`.
  Runs execute in background tasks, one at a time. Checkpoints go to Postgres (`DATABASE_URL`,
  schema `reelroom`) or SQLite. Outputs older than 7 days are deleted at startup and daily.
- Today `idea` is one LLM call. `trend_scout` below is not built yet.

1. `trend_scout`: ranks 5 ideas from Reddit, YouTube and Google Trends; skips failed sources
2. `scriptwriter`: schema-valid script (hook, 4–6 scenes, cta, caption, hashtags), 30–45 s
3. `approve_script`: gate 1, interrupt to approve or edit
4. `shot_planner`: Full mode, no LLM; per scene `ai_clip` (max 3) or `motion_still`, with a one-line reason
5. `images`: one image per scene through `generate(prompt, size)` (kaggle, stock, mock)
6. `visual_critic`: scores 1–10; below 7 regenerates, max 2 retries, then keeps the best
7. `clips`: Full mode only; queues and polls clip jobs, downgrades on timeout
8. `voice`: Kokoro, one WAV per scene; audio length sets scene length
9. `captions`: faster-whisper word timestamps to ASS subtitles
10. `editor`: FFmpeg or MoviePy; 1080×1920 H.264 + AAC, cross-fades, music ducked under voice
11. `final_qa`: no LLM; length, black frames, caption timing, loudness; one send-back to `editor`
12. `approve_final`: gate 2, interrupt to approve

## Hard rules

- State is a typed Pydantic `ReelState`: topic, goal, script, shots, assets, budget, run_log, status.
- All LLM calls go through `app/core/llm.py` (Gemini, Groq backup): retry with backoff, timeout,
  token counting, structured output against a Pydantic schema.
- Model responses are cached on disk in dev and tests (key: hash of prompt + model + schema).
  Tests never touch the network; CI uses mocks and cached responses.
- Budgets: max steps, max retries per node, max seconds per run. On hitting one, stop cleanly
  and return what exists, with a reason.
- A reel never fails because the GPU is off.
- Runs resume from the checkpointer (SQLite in dev, Supabase Postgres live) without repeating
  finished paid or slow steps.
- Keys live in `.env` or Space secrets, never in the repo, UI or logs. A visitor's own Gemini key
  stays in the session only.
- Public limits: daily run cap per visitor, topic length cap, topic safety check before
  generation, outputs deleted after 7 days.
- Music must be licensed for reuse and listed in `assets/music/LICENSES.md`.
- Model licenses are checked and listed in the README.
- Every run reports steps, retries, seconds, tokens, GPU minutes and a LangSmith trace link.
