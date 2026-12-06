"""Where agent runs are saved: Postgres when DATABASE_URL is set, otherwise SQLite."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# The typed objects inside ReelState that may be loaded back from a checkpoint.
STATE_TYPES = [("app.core.state", name) for name in ("Budget", "Idea", "Scene", "Script")]
# Supabase exposes its public schema over a REST API, so the checkpoints live apart from it.
PG_SCHEMA = "reelroom"


class CheckpointError(Exception):
    pass


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)


def checkpointer_kind() -> str:
    kind = os.getenv("CHECKPOINTER", "").strip().lower()
    return kind or ("postgres" if os.getenv("DATABASE_URL", "").strip() else "sqlite")


@contextmanager
def open_checkpointer() -> Iterator:
    kind = checkpointer_kind()
    if kind == "sqlite":
        with open_sqlite() as saver:
            yield saver
    elif kind == "postgres":
        with open_postgres() as saver:
            yield saver
    else:
        raise CheckpointError(f"CHECKPOINTER={kind!r} is not supported; use sqlite or postgres")


@contextmanager
def open_sqlite() -> Iterator:
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(os.getenv("CHECKPOINT_PATH") or ".cache/checkpoints.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        yield SqliteSaver(connection, serde=serializer())
    finally:
        connection.close()


@contextmanager
def open_postgres() -> Iterator:
    import psycopg_pool
    from langgraph.checkpoint import postgres
    from psycopg.rows import dict_row

    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise CheckpointError("CHECKPOINTER=postgres needs DATABASE_URL")

    def configure(connection) -> None:
        connection.execute(f"SET search_path TO {PG_SCHEMA}")

    pool = psycopg_pool.ConnectionPool(
        url,
        min_size=1,
        max_size=4,
        open=False,
        configure=configure,
        # Autocommit and no prepared statements: both are needed behind Supabase's pooler.
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    try:
        pool.open(wait=True, timeout=30)
        with pool.connection() as connection:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {PG_SCHEMA}")
        saver = postgres.PostgresSaver(pool, serde=serializer())
        saver.setup()
    except Exception as exc:  # noqa: BLE001 - re-raised below without the URL
        pool.close()
        # The message is fixed on purpose: errors can echo the connection string.
        raise CheckpointError(
            f"could not set up the Postgres checkpointer ({type(exc).__name__}); "
            "check DATABASE_URL"
        ) from None
    try:
        yield saver
    finally:
        pool.close()


def ping(saver) -> None:
    """Run SELECT 1 on the checkpoint database; raises if it cannot."""
    connection = saver.conn
    if hasattr(connection, "connection"):  # a Postgres pool
        with connection.connection() as live:
            live.execute("SELECT 1")
    else:
        with saver.lock:
            connection.execute("SELECT 1")
