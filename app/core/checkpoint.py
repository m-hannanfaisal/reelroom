"""Where agent runs are saved. SQLite for now; Postgres arrives in Part 7."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

# The typed objects inside ReelState that may be loaded back from a checkpoint.
STATE_TYPES = [("app.core.state", name) for name in ("Budget", "Idea", "Scene", "Script")]


class CheckpointError(Exception):
    pass


@contextmanager
def open_checkpointer() -> Iterator[SqliteSaver]:
    kind = (os.getenv("CHECKPOINTER") or "sqlite").strip().lower()
    if kind != "sqlite":
        raise CheckpointError(f"CHECKPOINTER={kind!r} is not supported yet; use sqlite")
    path = Path(os.getenv("CHECKPOINT_PATH") or ".cache/checkpoints.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        yield SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
    finally:
        connection.close()
