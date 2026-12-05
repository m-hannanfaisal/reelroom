# ReelRoom: Detailed Build Guide

Dec 5, 2026 · @Hadi

## Overview and ground rules

ReelRoom (renamed from ReelForge) takes a niche and a goal and returns a finished 9:16 reel: script, voiceover, animated captions, 2–3 AI video clips, pan-and-zoom shots, music, a post caption and hashtags. A person approves the script and the final cut. It runs on free tools only and is built over about 6 weeks part-time (Dec 5 to Jan 20).

Definition of done

- [ ] Live demo URL that works in Demo mode (no GPU) and Full mode (with AI clips)
- [ ] 90-second demo video and 5 showcase reels in the README
- [ ] Architecture diagram, eval table, cost and time per reel
- [ ] "What failed and what I changed" section
- [ ] CI green: tests plus a small eval smoke run

Six token-saving rules for every part (Claude Code credits)

- Sonnet 5.5 by default. Haiku for subagents that only run tests or read logs. Opus only for a hard design choice, then switch back. Lower /effort for routine edits.
- One part = one session. /clear when the part is done. Use /rename first if you may resume it.
- Plan mode (Shift+Tab) for anything over ~50 lines. Approve the plan, then let it build.
- Name the file and the test. "Add schema validation to app/agents/script.py; done when pytest tests/test_script.py passes" costs far less than "improve the scriptwriter".
- Keep output small. Pipe tests and FFmpeg logs through | tail -n 100. Never paste full logs; paste the last error.
- Never burn LLM quota while developing. Cache every model response on disk and replay it in tests (see Part 2), and use mocks in CI.

Free stack: Gemini free tier (text and vision) with Groq as backup, LangGraph, FastAPI + Gradio, FLUX.1 schnell or SDXL for images, an image-to-video model on Kaggle, Kokoro for voice, faster-whisper for captions, FFmpeg, Supabase free tier, Hugging Face Spaces, LangSmith free tier. Free-tier limits and model licenses change: check them when you reach each part, and note the licenses in your README.

One change from the earlier master plan: FLUX and SDXL do not run on a free CPU Space. So Demo mode takes its pictures from a free stock-photo API (Pexels or Pixabay, free key) instead, and Full mode generates images on the Kaggle GPU. Part 3 covers both.

## Part 1: Setup and GPU spike (Dec 5–9)

Goal: prove your free GPU can make a 9:16 image and a short image-to-video clip before you design anything around it. This is the biggest risk in the project, so test it first.

Steps

- [ ] Accounts: Google AI Studio (Gemini key), Groq (backup key), Kaggle (phone-verified so GPUs unlock), Hugging Face, Supabase, LangSmith, Pexels (stock photo key)
- [ ] Create the repo reelroom with this layout:

```text
reelroom/
  app/  api/  agents/  tools/  core/        # FastAPI, LangGraph graph and nodes, tools, config, llm client
  ui/                                        # Gradio front end
  workers/                                   # Kaggle notebooks: images, clips
  evals/  tests/  docs/
  CLAUDE.md  Dockerfile  .env.example  pyproject.toml  README.md
```

- [ ] Write CLAUDE.md (under 200 lines): layout, run and test commands, and your rules (typed state with Pydantic, one core/llm.py, step and retry budgets, no keys in the UI, cache model calls in dev)
- [ ] GPU spike on Kaggle: (a) generate one 9:16 image with FLUX.1 schnell in a quantized or offloaded form, with SDXL-Turbo as the fallback; (b) turn that image into a 3–5 second clip. Candidates: LTX-Video distilled or Stable Video Diffusion. Try a Wan variant only if one with image-to-video fits the GPU. Record VRAM use and seconds per output.
- [ ] Check each model's license and write it down. Some video models limit commercial use.
- [ ] Decide: if no clip model fits, Full mode uses motion-effect shots (pan, zoom, parallax) and the README says so honestly

Done when: you have one image and one clip saved from Kaggle, and a notes file with timings and licenses.

Token tips for this part

- Do the spike in a plain Kaggle notebook yourself. Don't spend Claude Code credits on trial and error with GPU libraries.
- Ask Claude Code only to scaffold the repo and CLAUDE.md (Sonnet, plan mode, one session), then /clear.
- Keep CLAUDE.md short and link to a docs/ file for details; it loads on every request.

## Part 2: Core, state and scriptwriter (Dec 10–14)

Goal: a typed pipeline skeleton and a scriptwriter that returns valid JSON every time.

Steps

- [ ] ReelState in Pydantic: topic, goal, script, shots[], assets{}, budget{}, run_log[], status
- [ ] core/llm.py: one client with a provider switch (Gemini or Groq), retry with backoff, timeout, token counting, and structured output against a Pydantic schema
- [ ] Disk cache for model calls: key = hash of prompt + model + schema, value = response. Enabled in dev and tests, so reruns cost zero quota.
- [ ] Script schema: hook, scenes[4–6] (each: narration, on_screen_text, visual_prompt, duration_s), cta, caption, hashtags
- [ ] Scriptwriter node: prompt with the schema, then validate. On a validation error, re-ask once with the error text only. Reject scripts outside 30–45 seconds total.
- [ ] A first LangGraph graph with one node, run from a CLI command: python -m app.run --topic "..."

Done when: 10 test topics all produce valid scripts, and a second run of the same topics makes zero API calls (cache hit).

Token tips for this part

- Give Claude Code the schema as a Pydantic class in your prompt instead of describing it in words. It writes the node and tests in one pass.
- Ask for tests/test_script.py with fixtures from cached responses, so tests never touch the network.
- Keep prompt templates in app/prompts/*.md. Claude only edits that file when you tune wording, so it doesn't re-read the whole node.
- /clear after the scriptwriter passes its tests.

## Part 3: Images and the visual critic (Dec 15–20)

Goal: a picture for every scene, checked by a critic that can send it back.

Steps

- [ ] ImageBackend interface with three implementations behind one generate(prompt, size) call:
  - kaggle: FLUX schnell or SDXL-Turbo through the GPU worker (Full mode)
  - stock: Pexels or Pixabay search using keywords the scriptwriter adds to each scene (Demo mode, no GPU)
  - mock: returns a fixed test image (tests and CI)
- [ ] One style prefix added to every visual prompt so the whole reel looks consistent
- [ ] Visual critic node: send a downscaled image (about 512 px) and the scene text to Gemini vision. It returns JSON: score 1–10, issues[], better_prompt. Below 7, regenerate with better_prompt, max 2 retries per shot, then keep the best one and log a warning.
- [ ] Critic checks: matches the scene, no garbled text, no obvious artifacts, matches the style
- [ ] Save every attempt and score in run_log (you'll use it for the README before-and-after image)

Done when: for 5 scripts, every scene has an accepted image or a logged best effort, and the log shows at least one image that was rejected and then fixed.

Token tips for this part

- Build the mock and stock backends first. Claude Code can finish and test the whole loop without any GPU.
- Downscale images before the critic call: far fewer vision tokens, same verdict.
- Cache critic responses on disk too (same cache as Part 2).
- In Claude Code, paste only the failing test name and last error when the loop misbehaves, not the whole log.

## Part 4: Voice, captions and the editor (Dec 21–27)

Goal: a complete reel from stills alone, with voice, synced captions and music. This is your first shippable version.

Steps

- [ ] Voice: Kokoro TTS per scene (runs on CPU). Save one WAV per scene and its duration.
- [ ] Timing: set each scene's length from its audio length, plus a small pause. The script's duration_s is only a target.
- [ ] Captions: faster-whisper on the full narration, word-level timestamps, then render word-by-word captions (a few words at a time, one highlighted) as an ASS subtitle file
- [ ] Editor (FFmpeg or MoviePy): for each scene, build a 9:16 clip from the image with a slow pan or zoom (the Ken Burns effect), then join with short cross-fades, burn in the captions, and add royalty-free music ducked under the voice. Export 1080×1920 H.264 with AAC audio.
- [ ] Music: keep a small assets/music/ folder of tracks with licenses that allow reuse, and record each license in assets/music/LICENSES.md
- [ ] Final QA node (no LLM needed): check total length, no black frames, caption timestamps inside the audio, and audio loudness. A fixable problem sends the run back to the editor once.

Done when: python -m app.run --topic "..." --mode demo produces a playable MP4 on your laptop in a few minutes, from topic to file.

Token tips for this part

- FFmpeg filter strings are error-prone. Tell Claude Code to write each filter as a small tested Python function that returns the command, and to run only the last 100 lines of FFmpeg output.
- Test with a 3-second fixture scene so each test runs in seconds.
- Don't paste video frames into the chat. Ask for a function that extracts 3 frames and prints their mean brightness instead.
- Ship this version to GitHub now. Parts 5–6 add intelligence on top of something that already works.

## Part 5: The agent brain (Dec 28 to Jan 3)

Goal: turn the pipeline into an agent that chooses, checks, retries and asks you before it commits.

Steps

- [ ] Trend scout: pull candidate topics for a niche from Reddit (public JSON), YouTube Data API search and Google Trends, then ask the LLM to rank 5 ideas, each with a hook and a reason. If a source fails, the scout continues with the others.
- [ ] Shot planner: for each scene choose ai_clip, motion_still or text_card, with a one-line reason. Total AI clips stay within the clip budget (max 3). Scenes with real motion in the narration win the clips.
- [ ] Approval gate 1 (after the script) and gate 2 (after the final QA): use LangGraph interrupts so the run pauses, saves its state, and resumes when you approve or edit
- [ ] Checkpointer: SQLite in dev, Postgres (Supabase) when live. Kill the process mid-run and confirm it resumes from the last finished node without repeating paid or slow steps.
- [ ] Budgets in state: max steps, max retries per node, max seconds per run. When one is hit, the agent stops cleanly and returns what it has, with a reason.
- [ ] Run summary: steps, retries, seconds, tokens, GPU minutes, and a LangSmith trace link, shown in the UI after every run

Done when: you can start a run, edit the script at gate 1, kill the server, restart it, approve, and get a finished reel with a summary.

Token tips for this part

- Use Opus once, in plan mode, to design the graph and the state transitions. Then switch to Sonnet to implement one node per session.
- Give Claude Code the graph as a short list of nodes and edges (the agent graph from your master plan), not prose.
- Test the gates and resume logic with a fake LLM that returns canned answers, so the tests are instant and free.
- Use a Haiku subagent to run the full test suite and report only the failures.

## Part 6: AI clip and image worker on Kaggle (Jan 4–8)

Goal: the Full mode, where real AI video clips and GPU-made images join the reel.

How it works: the API can't call a Kaggle notebook directly like a web service. So the notebook pulls jobs from a queue, renders them, and uploads the results.

Steps

- [ ] jobs table in Supabase: id, kind (image or clip), prompt, input_image_url, status (queued, running, done, failed), output_url, attempts
- [ ] Worker notebook: install the model once, loop over queued jobs, mark each running, generate, upload the file to Supabase Storage, mark done. On an error, record it and increment attempts.
- [ ] Start the notebook manually when you want Full mode (simplest and free), or push it with the Kaggle API when a job arrives. Poll the job status from the graph with a timeout.
- [ ] Timeouts and fallback: if a clip job isn't done in the allowed time, the shot planner downgrades that scene to motion_still and logs it. A reel must never fail because the GPU is off.
- [ ] Keep clips short (3–5 s), 9:16, low steps for speed, and re-encode with FFmpeg to match the other scenes
- [ ] Log GPU seconds per clip for your cost table

Done when: with the notebook running, a run produces a reel with 2–3 AI clips; with it off, the same run finishes in Demo mode and says why.

Token tips for this part

- Write the job contract (the table above) first and give it to Claude Code. The API side and the worker side then agree without long back-and-forth.
- Develop the worker logic as a plain Python module you can run on your laptop with a fake model. Paste it into Kaggle only at the end.
- Don't ask Claude Code to debug GPU memory errors. Reduce resolution or frames yourself in the notebook, and note which settings worked.
- /clear after the worker passes, then start Part 7 fresh.

## Part 7: API, UI and free live deploy (Jan 9–12)

Goal: a public URL where a stranger can make a reel without your help.

![ReelRoom architecture](architecture.png)

ReelRoom architecture · 5 components, 1 optional GPU worker

The Space holds everything that runs on CPU. Supabase is the shared memory between the Space and the GPU worker, so the worker can be off and Demo mode still works.

Steps

- [ ] FastAPI endpoints: POST /runs (topic, goal, mode), GET /runs/{id} (state, log, summary), POST /runs/{id}/approve (script edits or final approval), GET /runs/{id}/video, GET /health. Runs execute as background tasks, and state lives in the Postgres checkpointer.
- [ ] Gradio UI in four steps: topic and goal, script review and edit (gate 1), live node-by-node progress, then preview with caption, hashtags and run summary (gate 2). Show the mode (Demo or Full) and the trace ID.
- [ ] Dockerfile: slim Python image, ffmpeg and espeak-ng (Kokoro needs it), models fetched on first start into a cache folder to keep the image small
- [ ] Deploy as a Hugging Face Space (Docker SDK). Put keys in the Space secrets, never in the repo or the front end.
- [ ] Limits: daily run cap per visitor (count stored in Supabase), topic length cap, a basic safety check on the topic before any generation, outputs deleted after 7 days
- [ ] Optional "bring your own Gemini key" field, kept in the session only and never logged or stored
- [ ] Free Spaces sleep when idle: show "may take about 30 seconds to wake" beside the link

Done when: you open the live URL in a private window, make a Demo-mode reel start to finish, and download it. Write the typical time in the README.

Token tips for this part

- Use two separate sessions: API first, UI second. Give Claude Code the endpoint list above so the UI matches the API on the first try.
- Use Gradio's built-in components and skip custom styling. Polishing the look costs a lot of tokens and adds little.
- For Docker or deploy errors, paste only the failing step and its last 30 lines.
- Test the live Space yourself. Don't let Claude Code loop on a deploy you can verify in the browser.

## Part 8: Evals and CI (Jan 13–16)

Goal: numbers you can put in the README and a CI check that stops regressions.

Steps

- [ ] Eval set: 20 fixed topics across 4 niches in evals/topics.jsonl
- [ ] evals/run_evals.py runs each topic in Demo mode (and in Full mode when the worker is on) and writes evals/results/<date>.json
- [ ] Metrics to record:

| Metric | How it's measured |
|---|---|
| Script validity | % of scripts that pass the schema and the 30–45 s rule |
| First-pass image acceptance | % of images the critic accepts without a retry |
| Retries per reel | average regenerations across all shots |
| Caption sync | worst gap between caption and audio, from whisper timestamps |
| Run success | % of runs that finish with no manual fix |
| Time and cost | minutes per reel, LLM tokens, GPU minutes |
| Human score | you rate 10 reels 1–5 on hook, visuals and pacing |

- [ ] GitHub Actions: ruff and pytest on every push, plus a 3-topic smoke eval that uses the mock image backend and cached model responses, so it is fast and uses no quota
- [ ] Fail CI if script validity or run success drops below the baseline you set from your first full eval
- [ ] Add the results table and the command to rerun it to the README

Done when: CI is green, and the README shows a real results table from a full eval run.

Token tips for this part

- Write the metric definitions yourself (the table above) and ask Claude Code to implement only run_evals.py. Don't ask it to "design an eval".
- Run the full eval in your terminal and give Claude only the summary JSON when you want help reading it.
- Keep eval outputs in files. Never paste per-run logs into the chat.
- Use a Haiku subagent to run pytest and report failures only.

## Part 9: Demo, README and launch (Jan 17–20)

Goal: turn the working project into proof a client or recruiter understands in two minutes.

Steps

- [ ] 5 showcase reels in 5 different niches, made with Full mode, saved in docs/showcase/ and linked from the README (also use them as your gig gallery)
- [ ] Demo video, 60–90 seconds: show the topic going in, the script approval, a critic rejecting an image and fixing it, the final reel, and the run summary with cost and time. Put it at the top of the README.
- [ ] README in this order: pitch and live badge, demo video, what it does, architecture diagram, agent graph in 5 lines, eval table, cost and time per reel, "What failed and what I changed", run locally in 5 commands, licenses of every model and music track
- [ ] "What failed and what I changed": 3 real stories, such as a model that didn't fit the GPU, a critic that was too strict, or captions that drifted. Interviewers ask about exactly these.
- [ ] Repo hygiene: description, topics (agents, langgraph, video-generation), pin it on your GitHub profile, a tag v1.0
- [ ] Launch: one LinkedIn post with the demo video and one number from your evals; create the freelance gig "AI faceless reels from a topic, with voiceover and captions" with the showcase reels as the gallery
- [ ] Add one line to your CV: what it does, the stack, and one eval number

Done when: a stranger can read the README top to bottom, watch the video, open the live link, and know what you built and how well it works.

Token tips for this part

- Write the "What failed" stories yourself from your notes. They are the most valuable text in the repo and cost no credits.
- Ask Claude Code only to tidy the README structure and check your commands run, in one short session on Sonnet.
- Use a screen recorder for the video. Don't use Claude Code to script it.

## Progress tracker

Pick a status for each part and add one line on what broke or what you learned. Those lines become your "What failed and what I changed" section.

| Part | Dates | Status | What broke or what I learned |
|---|---|---|---|
| 1. Setup and GPU spike | Dec 5–9 | Not started |  |
| 2. Core and scriptwriter | Dec 10–14 | Not started |  |
| 3. Images and critic | Dec 15–20 | Not started |  |
| 4. Voice, captions, editor | Dec 21–27 | Not started |  |
| 5. Agent brain | Dec 28 to Jan 3 | Not started |  |
| 6. Kaggle worker | Jan 4–8 | Not started |  |
| 7. API, UI, deploy | Jan 9–12 | Not started |  |
| 8. Evals and CI | Jan 13–16 | Not started |  |
| 9. Demo and launch | Jan 17–20 | Not started |  |

If you fall behind, cut in this order: the trend scout (type the topic by hand), then the AI clips (use motion shots only), then extra showcase reels. Never cut evals or the live deploy.
