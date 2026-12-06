"""Typed pipeline state."""

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_SECONDS, MAX_SECONDS = 30, 45
HASHTAG = re.compile(r"""#[^\s#'",\[\]{}`]+""")


class Scene(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    narration: str = Field(min_length=1)
    on_screen_text: str = Field(min_length=1)
    visual_prompt: str = Field(min_length=1)
    keywords: list[str] = Field(default_factory=list)  # for stock photo search
    motion: str = ""  # one sentence for an AI clip: who moves how, camera, lighting
    duration_s: float = Field(gt=0)


class Script(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    hook: str = Field(min_length=1)
    scenes: list[Scene] = Field(min_length=4, max_length=6)
    cta: str = Field(min_length=1)
    caption: str = Field(min_length=1)
    hashtags: list[str] = Field(min_length=1)

    @property
    def duration_s(self) -> float:
        return round(sum(scene.duration_s for scene in self.scenes), 2)

    @field_validator("hashtags")
    @classmethod
    def check_hashtags(cls, tags: list[str]) -> list[str]:
        if not all(HASHTAG.fullmatch(tag) for tag in tags):
            raise ValueError("each hashtag must be its own list item, like #word")
        return tags

    @model_validator(mode="after")
    def check_length(self) -> "Script":
        if not MIN_SECONDS <= self.duration_s <= MAX_SECONDS:
            raise ValueError(
                f"scene durations total {self.duration_s} s; "
                f"they must total {MIN_SECONDS}-{MAX_SECONDS} s"
            )
        return self


class Budget(BaseModel):
    max_steps: int = 25
    max_retries: int = 3
    max_seconds: float = 300


class Idea(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    angle: str = Field(min_length=1)
    hook: str = Field(min_length=1)


class ReelState(BaseModel):
    topic: str = Field(min_length=1)
    goal: str = ""
    script: Script | None = None
    shots: list[dict[str, Any]] = Field(default_factory=list)
    assets: dict[str, Any] = Field(default_factory=dict)
    budget: Budget = Field(default_factory=Budget)
    run_log: list[str] = Field(default_factory=list)
    status: str = "new"
    # Used by the agent (app/agents/agent.py)
    run_id: str = ""
    mode: str = "demo"
    image_backend: str = ""
    idea: Idea | None = None
    feedback: str = ""  # why the script was sent back
    steps: int = 0
    retries: int = 0  # gate rejections
    seconds: float = 0  # time inside nodes
    failure: str = ""
