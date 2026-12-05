"""The disk cache for network responses: one JSON file per key."""

import hashlib
import json
import os
import time
from pathlib import Path


def cache_dir() -> Path:
    return Path(os.getenv("REELROOM_CACHE_DIR") or ".cache/llm")


def cache_enabled() -> bool:
    return os.getenv("REELROOM_CACHE", "1") != "0"


def cache_file(folder: Path, parts: list) -> Path:
    key = json.dumps(parts, sort_keys=True)
    return folder / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def read(path: Path, max_age: float | None = None) -> dict | None:
    """The stored record, or None if it is missing, older than max_age seconds or damaged."""
    try:
        if max_age is not None and time.time() - path.stat().st_mtime > max_age:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
