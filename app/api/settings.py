"""Settings read from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from app.core import cache


def env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


@dataclass
class Settings:
    outputs_dir: Path = field(default_factory=lambda: Path(os.getenv("REELROOM_OUTPUTS") or "outputs"))
    retention_days: float = field(default_factory=lambda: env_number("REELROOM_RETENTION_DAYS", 7))
    cleanup_hours: float = field(default_factory=lambda: env_number("CLEANUP_INTERVAL_HOURS", 24))
    max_topic_chars: int = field(default_factory=lambda: int(env_number("MAX_TOPIC_CHARS", 200)))
    image_backend: str = field(default_factory=lambda: os.getenv("REELROOM_IMAGES") or "stock")
    download_models: bool = field(default_factory=lambda: os.getenv("DOWNLOAD_MODELS") == "1")

    def cleanup_folders(self) -> list[Path]:
        # Never the models or the checkpoint database.
        return [self.outputs_dir, cache.cache_dir()]
