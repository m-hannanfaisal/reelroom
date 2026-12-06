"""Delete old outputs and cached responses."""

import shutil
import time
from pathlib import Path


def newest_mtime(path: Path) -> float:
    times = [path.stat().st_mtime]
    if path.is_dir():
        times += [p.stat().st_mtime for p in path.rglob("*") if not p.is_symlink()]
    return max(times)


def clean_old(folders: list[Path], max_age_days: float, now: float | None = None) -> int:
    """Remove entries in each folder not touched for max_age_days. Returns how many went."""
    limit = (time.time() if now is None else now) - max_age_days * 86400
    removed = 0
    for folder in folders:
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            try:
                if entry.is_symlink() or newest_mtime(entry) >= limit:
                    continue
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
                removed += 1
            except OSError:
                continue  # in use or already gone; try again next time
    return removed
