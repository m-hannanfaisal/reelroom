"""Idea node: choose the angle before any script is written."""

import time
from pathlib import Path

from app.core.llm import LLMClient, LLMError
from app.core.state import Idea, ReelState

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "idea.md"


def build_prompt(topic: str, goal: str) -> str:
    template = PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(topic=topic, goal=goal or "grow an audience")


def make_idea(llm: LLMClient):
    def idea(state: ReelState) -> dict:
        deadline = time.monotonic() + state.budget.max_seconds
        try:
            result = llm.generate_structured(
                build_prompt(state.topic, state.goal), Idea, deadline
            )
        except LLMError as exc:
            return {"status": "failed", "run_log": [*state.run_log, f"idea: {exc}"]}
        return {"idea": result, "run_log": [*state.run_log, f"idea: {result.angle}"]}

    return idea
