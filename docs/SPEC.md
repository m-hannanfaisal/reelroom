# ReelRoom spec

Takes a niche and a goal, returns a finished 9:16 reel: script, voiceover, animated captions,
2–3 AI video clips, pan-and-zoom shots, music, post caption and hashtags.
A person approves the script and the final cut. Free tools only.

## Modes

| | Demo | Full |
|---|---|---|
| GPU | none | Kaggle GPU worker |
| Images | stock photos (Pixabay) | FLUX.1 schnell or SDXL-Turbo |
| Motion | pan and zoom on stills | up to 3 AI clips (3–5 s), pan and zoom for the rest |

Tests and CI use a third, mock image backend.

### Full mode contract

- The app never calls Kaggle directly. It queues rows in a Supabase `jobs` table; the worker
  notebook pulls them, renders, uploads to Supabase Storage and marks them done.
- Columns: `id`, `kind` (image, clip), `prompt`, `input_image_url`,
  `status` (queued, running, done, failed), `output_url`, `attempts`.
- The worker records errors and increments `attempts`. The graph polls with a timeout.
- **Full mode always falls back to Demo behavior.** Worker off, job failed or timed out:
  use a stock photo and/or a `motion_still`, log why, and finish the reel.
- If no clip model fits the GPU (Part 1 spike), Full mode uses motion effects and the README says so.

## Graph nodes

The agent (`app/agents/agent.py`, `python -m app.agent`) runs:

    idea -> scriptwriter -> approve_script -> images -> visual_critic -> voice -> captions
         -> editor -> final_qa (-> editor, once per run) -> approve_preview -> finish

- Gate 1 reject sends feedback to `scriptwriter`. Gate 2 reject goes to `scriptwriter` or `images`.
- Budgets per run: steps (node executions), retries (gate rejections), seconds inside nodes.
  A limit ends the run with status `stopped` and a reason.
- Runs resume by thread id from the checkpointer (`CHECKPOINTER=sqlite`; Postgres in Part 7).
- `app/api/main.py` serves the agent: `POST /runs`, `GET /runs/{id}`, `POST /runs/{id}/approve`,
  `/reject`, `/resume`, `GET /runs/{id}/video`, `GET /health`, plus the Gradio UI at `/`.
  Runs execute in background tasks, one at a time. Checkpoints go to Postgres (`DATABASE_URL`,
  schema `reelroom`) or SQLite. Outputs older than 7 days are deleted at startup and daily.
- Today `idea` is one LLM call. `trend_scout`, `shot_planner` and `clips` below are not built yet.

1. `trend_scout`: ranks 5 ideas from Reddit, YouTube and Google Trends; skips failed sources
2. `scriptwriter`: schema-valid script (hook, 4–6 scenes, cta, caption, hashtags), 30–45 s
3. `approve_script`: gate 1, interrupt to approve or edit
4. `shot_planner`: per scene `ai_clip`, `motion_still` or `text_card`, with a one-line reason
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
