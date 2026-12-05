"""Scriptwriter node."""

import time
from pathlib import Path

from app.core.llm import LLMClient, LLMError
from app.core.state import ReelState, Script

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "script.md"


def build_prompt(topic: str, goal: str) -> str:
    template = PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(topic=topic, goal=goal or "grow an audience")


def full_prompt(state: ReelState) -> str:
    """The base prompt, plus the chosen idea and any rejection feedback."""
    prompt = build_prompt(state.topic, state.goal)
    if state.idea:
        prompt += f"\nAngle: {state.idea.angle}\nOpening line idea: {state.idea.hook}\n"
    if state.feedback and state.script:
        prompt += (
            f"\nPrevious script:\n{state.script.model_dump_json()}\n"
            f"The reviewer rejected it. Their feedback: {state.feedback}\nWrite a new script.\n"
        )
    return prompt


def make_scriptwriter(llm: LLMClient):
    def scriptwriter(state: ReelState) -> dict:
        deadline = time.monotonic() + state.budget.max_seconds
        try:
            script = llm.generate_structured(full_prompt(state), Script, deadline)
        except LLMError as exc:
            return {"status": "failed", "run_log": [*state.run_log, f"scriptwriter: {exc}"]}
        entry = f"scriptwriter: {len(script.scenes)} scenes, {script.duration_s} s"
        return {"script": script, "status": "scripted", "run_log": [*state.run_log, entry]}

    return scriptwriter
