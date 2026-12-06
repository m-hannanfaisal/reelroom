# ReelRoom

Niche + goal in, finished 9:16 reel out. Free tools only.

- Spec (modes, graph nodes, hard rules): `docs/SPEC.md`
- Build plan: read only the relevant Part of `docs/guide.md`. Never read the `.docx`.

## Layout

- `app/api/` FastAPI (`main.py`), run manager (`runs.py`)
- `app/agents/` LangGraph graph and nodes
- `app/tools/` tools
- `app/core/` config and LLM client
- `ui/` Gradio front end (mounted by `app/api/main.py`)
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

Run the pipeline without gates:

    python -m app.run --topic "..." --mode demo

Web app (FastAPI + Gradio UI on one port):

    uvicorn app.api.main:app --port 7860

Agent from the terminal, with approval gates and resume (`app/agents/agent.py`):

    python -m app.agent --topic "..." --mode demo
    python -m app.agent --resume THREAD_ID

## Rules

- Typed state with Pydantic.
- One LLM client, `app/core/llm.py`. No other code calls a model API.
- Every run has step, retry and time budgets.
- No keys in the UI, repo or logs. Keys and `DATABASE_URL` come from env vars; errors never echo them.
- Cache model calls in dev and tests; use mocks in CI.
- Full mode always falls back to Demo behavior.
- Keep test and FFmpeg output short (last 100 lines).
- Never add Co-Authored-By, Claude-Session, or "Generated with Claude Code" lines to commit messages or PRs. Commit only as the configured git user.
