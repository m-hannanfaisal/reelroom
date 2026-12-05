# ReelRoom

Niche + goal in, finished 9:16 reel out. Free tools only.

- Spec (modes, graph nodes, hard rules): `docs/SPEC.md`
- Build plan: read only the relevant Part of `docs/guide.md`. Never read the `.docx`.

## Layout

- `app/api/` FastAPI
- `app/agents/` LangGraph graph and nodes
- `app/tools/` tools
- `app/core/` config and LLM client
- `ui/` Gradio front end
- `workers/` Kaggle notebooks (images, clips)
- `evals/`, `tests/`, `docs/`

## Commands

Setup (PowerShell):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

Check:

    ruff check .
    pytest -q

Run (planned, from Part 2; `--mode` from Part 4):

    python -m app.run --topic "..." --mode demo

## Rules

- Typed state with Pydantic.
- One LLM client, `app/core/llm.py` (planned). No other code calls a model API.
- Every run has step, retry and time budgets.
- No keys in the UI, repo or logs.
- Cache model calls in dev and tests; use mocks in CI.
- Full mode always falls back to Demo behavior.
- Keep test and FFmpeg output short (last 100 lines).
- Never add Co-Authored-By, Claude-Session, or "Generated with Claude Code" lines to commit messages or PRs. Commit only as the configured git user.
