"""Settings for the GPU jobs. Every value can be overridden by an environment variable."""

import os
from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).parent.parent / "prompts"
DEFAULT_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, static, still image, "
    "extra limbs, deformed hands"
)
MAX_CLIPS_PER_REEL = 3


class ConfigError(ValueError):
    pass


def number(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, not {raw!r}") from None


def check_size(width: int, height: int, multiple: int, what: str) -> None:
    if width <= 0 or height <= 0 or width % multiple or height % multiple:
        raise ConfigError(
            f"{what} size {width}x{height} must be a multiple of {multiple} "
            f"(check {what.upper()}_WIDTH and {what.upper()}_HEIGHT)"
        )


@dataclass(frozen=True)
class ImageConfig:
    width: int = 512
    height: int = 896
    steps: int = 2  # SDXL-Turbo needs 1 to 4
    timeout_s: int = 180

    @classmethod
    def from_env(cls) -> "ImageConfig":
        config = cls(
            number("IMAGE_WIDTH", cls.width),
            number("IMAGE_HEIGHT", cls.height),
            number("IMAGE_STEPS", cls.steps),
            number("IMAGE_TIMEOUT_S", cls.timeout_s),
        )
        check_size(config.width, config.height, 8, "image")
        if not 1 <= config.steps <= 8:
            raise ConfigError("IMAGE_STEPS must be between 1 and 8")
        return config

    def params(self) -> dict:
        return {"width": self.width, "height": self.height, "steps": self.steps}


@dataclass(frozen=True)
class ClipConfig:
    width: int = 512
    height: int = 768
    frames: int = 49  # must be 8n+1
    steps: int = 30
    fps: int = 24
    timeout_s: int = 600
    negative_prompt: str = DEFAULT_NEGATIVE
    template_path: Path = PROMPT_DIR / "clip.md"

    @classmethod
    def from_env(cls) -> "ClipConfig":
        config = cls(
            number("CLIP_WIDTH", cls.width),
            number("CLIP_HEIGHT", cls.height),
            number("CLIP_FRAMES", cls.frames),
            number("CLIP_STEPS", cls.steps),
            number("CLIP_FPS", cls.fps),
            number("CLIP_TIMEOUT_S", cls.timeout_s),
            os.getenv("CLIP_NEGATIVE_PROMPT", "").strip() or DEFAULT_NEGATIVE,
            Path(os.getenv("CLIP_PROMPT_TEMPLATE", "").strip() or cls.template_path),
        )
        config.check()
        return config

    def check(self) -> None:
        check_size(self.width, self.height, 32, "clip")
        if self.frames < 9 or (self.frames - 1) % 8:
            raise ConfigError(f"CLIP_FRAMES must be 8n+1 (9, 17, ... 49, ... 73), not {self.frames}")
        if self.steps < 1 or self.fps < 1:
            raise ConfigError("CLIP_STEPS and CLIP_FPS must be at least 1")

    @property
    def seconds(self) -> float:
        return self.frames / self.fps

    def prompt(self, motion: str) -> str:
        try:
            return self.template_path.read_text(encoding="utf-8").format(motion=motion.strip()).strip()
        except (OSError, KeyError, IndexError, ValueError):
            raise ConfigError(
                f"the clip prompt template {self.template_path} must be readable and use only {{motion}}"
            ) from None

    def params(self) -> dict:
        return {
            "width": self.width, "height": self.height, "num_frames": self.frames,
            "steps": self.steps, "fps": self.fps, "negative_prompt": self.negative_prompt,
        }  # fmt: skip


def max_clips() -> int:
    """At most 3 AI clips per reel, whatever MAX_CLIPS says."""
    return max(0, min(number("MAX_CLIPS", MAX_CLIPS_PER_REEL), MAX_CLIPS_PER_REEL))
