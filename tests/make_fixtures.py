"""Rewrite tests/fixtures/llm after the prompt, schema or default model changes.

Hand-written responses, no network: python tests/make_fixtures.py
"""

import json
from pathlib import Path

from app.agents.scriptwriter import build_prompt
from app.core.llm import LLMClient
from app.core.state import Script

FIXTURES = Path(__file__).parent / "fixtures" / "llm"
TOPIC = "3 desk stretches for programmers"
REASK_TOPIC = "how to keep basil alive indoors"


def script(seconds: float) -> dict:
    lines = [
        ("Your neck is not meant to hold this all day.", "Neck check", "person at a desk"),
        ("Drop one ear toward your shoulder and breathe.", "Side stretch", "neck stretch"),
        ("Clasp your hands behind you and open your chest.", "Open up", "chest stretch"),
        ("Extend one arm and gently pull the fingers back.", "Wrist reset", "wrist stretch"),
    ]
    return {
        "hook": "Stiff after one hour of coding?",
        "scenes": [
            {"narration": n, "on_screen_text": t, "visual_prompt": v, "duration_s": seconds}
            for n, t, v in lines
        ],
        "cta": "Save this for your next break.",
        "caption": "Three stretches you can do without leaving your chair.",
        "hashtags": ["#desk", "#stretching", "#coding"],
    }


def main() -> None:
    llm = LLMClient("gemini", "gemini-3.8-flash", cache_dir=FIXTURES)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for old in FIXTURES.glob("*.json"):
        old.unlink()

    def save(prompt: str, response: dict) -> None:
        record = {"model": llm.model, "text": json.dumps(response)}
        llm.cache_path(prompt, Script).write_text(json.dumps(record, indent=2), encoding="utf-8")

    save(build_prompt(TOPIC, ""), script(9))

    first = build_prompt(REASK_TOPIC, "")
    save(first, script(5))  # 20 s: rejected
    error = "script: Value error, scene durations total 20.0 s; they must total 30-45 s"
    save(
        f"{first}\n\nYour last answer was rejected: {error}\nReturn corrected JSON only.",
        script(9),
    )


if __name__ == "__main__":
    main()
