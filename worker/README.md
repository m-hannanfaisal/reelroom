# GPU worker (Kaggle)

Makes the AI images (SDXL-Turbo) and clips (LTX-Video) for Full mode. It polls the `jobs` table in
Supabase, so the app and the worker never talk directly. If it is off, Full mode falls back to stock
photos and pan/zoom, with the reason shown in the run summary.

## One-time setup

1. In Supabase, open the SQL editor and run `supabase/migrations/001_jobs.sql`.
2. In the app's environment (`.env` locally, Space secrets on Hugging Face) set `SUPABASE_URL` and
   `SUPABASE_SECRET_KEY` (the **secret** server key, not the publishable one).
3. Accept the licenses on Hugging Face for the models: SDXL-Turbo (stabilityai/sdxl-turbo, Stability
   Community License, free under $1M revenue but commercial users must register with Stability AI) and
   LTX-Video (Lightricks/LTX-Video; the license depends on the version, so read the license file in the
   repo). The main README's "Model licenses" section has the details.
   Create a read token at https://huggingface.co/settings/tokens.

## Each session

1. New Kaggle notebook, **Accelerator: GPU T4 x2** (or P100), **Internet: on**.
2. Add-ons, Secrets: add `SUPABASE_URL`, `SUPABASE_SECRET_KEY` and `HF_TOKEN`.
3. Cell 1, install and fetch the code (the repo must be public):

   ```python
   !git clone --depth 1 https://github.com/YOUR_NAME/reelroom.git
   %cd reelroom
   !pip install -q -r worker/requirements.txt
   ```

4. Cell 2, read the secrets without printing them, and run:

   ```python
   import os
   from kaggle_secrets import UserSecretsClient

   secrets = UserSecretsClient()
   for name in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "HF_TOKEN"):
       os.environ[name] = secrets.get_secret(name)

   !python -m worker.worker
   ```

The worker checks for a GPU first and exits with a message if there is none (it claims no jobs and
downloads no models). If you see "no usable GPU", set the notebook's Accelerator to GPU T4 and restart.

The worker leaves on its own after 10 minutes without a job, and after 11 hours (Kaggle stops a
session at 12). Start a Full-mode run while it is running; the first job loads a model, which takes a
minute or two. A job nobody picks up within 3 minutes (image) or 10 minutes (clip) falls back.
If the worker dies mid-job, the job returns to the queue after 15 minutes (3 attempts at most).

## Settings (on the app side)

`CLIP_STEPS` (30), `CLIP_WIDTH` x `CLIP_HEIGHT` (512x768, multiples of 32), `CLIP_FRAMES` (49; must be
8n+1, e.g. 73 is 3 s but takes about 1.5 times longer), `CLIP_FPS`, `CLIP_NEGATIVE_PROMPT`,
`CLIP_PROMPT_TEMPLATE` (default `app/prompts/clip.md`), `IMAGE_WIDTH` x `IMAGE_HEIGHT` (512x896),
`IMAGE_STEPS` (2), `MAX_CLIPS` (3 at most). Measured on a T4: SDXL-Turbo 6.7 s per image (8.6 GB),
LTX-Video 317 s per 480x704 49-frame clip at 30 steps (10.6 GB).
