"""The Postgres checkpointer with a mocked connection pool: no real database."""

from typing import ClassVar

import pytest

from app.core import checkpoint
from app.core.checkpoint import CheckpointError, checkpointer_kind, open_checkpointer, ping

URL = "postgresql://user:secret-pw@db.example.com:5432/postgres"


class FakeConnection:
    def __init__(self, log):
        self.log = log

    def execute(self, sql):
        self.log.append(sql)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakePool:
    instances: ClassVar[list] = []

    def __init__(self, url, **kwargs):
        self.url, self.kwargs, self.log = url, kwargs, []
        self.closed = self.opened = False
        FakePool.instances.append(self)

    def open(self, **kwargs):
        if "boom" in self.url:
            raise RuntimeError(f"cannot connect to {self.url}")
        self.opened = True

    def connection(self):
        return FakeConnection(self.log)

    def close(self):
        self.closed = True


class FakeSaver:
    def __init__(self, pool, serde=None):
        self.conn, self.serde, self.ready = pool, serde, False

    def setup(self):
        self.ready = True


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    import psycopg_pool
    from langgraph.checkpoint import postgres

    FakePool.instances.clear()
    monkeypatch.setattr(psycopg_pool, "ConnectionPool", FakePool)
    monkeypatch.setattr(postgres, "PostgresSaver", FakeSaver)
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "x.sqlite"))
    monkeypatch.delenv("CHECKPOINTER", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_sqlite_is_the_default():
    assert checkpointer_kind() == "sqlite"
    with open_checkpointer() as saver:
        ping(saver)
    assert not FakePool.instances


def test_database_url_selects_postgres(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    assert checkpointer_kind() == "postgres"
    with open_checkpointer() as saver:
        pool = FakePool.instances[0]
        assert isinstance(saver, FakeSaver) and saver.ready and pool.opened
        assert pool.url == URL
        # Needed behind Supabase's pooler: autocommit, and no prepared statements.
        assert pool.kwargs["kwargs"]["autocommit"] is True
        assert pool.kwargs["kwargs"]["prepare_threshold"] is None
        assert saver.serde is not None
        assert "CREATE SCHEMA IF NOT EXISTS reelroom" in pool.log[0]
        configure = pool.kwargs["configure"]  # runs on every new connection
        connection = FakeConnection(pool.log)
        configure(connection)
        assert pool.log[-1] == "SET search_path TO reelroom"
        ping(saver)
        assert pool.log[-1] == "SELECT 1"
    assert pool.closed


def test_checkpoints_never_go_in_the_public_schema():
    assert checkpoint.PG_SCHEMA != "public"


def test_a_failed_connection_does_not_leak_the_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret-pw@boom.example.com/db")
    with pytest.raises(CheckpointError) as error, open_checkpointer():
        pass
    assert "secret-pw" not in str(error.value) and "boom.example.com" not in str(error.value)
    assert error.value.__cause__ is None and FakePool.instances[0].closed


def test_postgres_needs_a_url_and_sqlite_can_be_forced(monkeypatch):
    monkeypatch.setenv("CHECKPOINTER", "postgres")
    with pytest.raises(CheckpointError, match="DATABASE_URL"), open_checkpointer():
        pass
    monkeypatch.setenv("CHECKPOINTER", "sqlite")
    monkeypatch.setenv("DATABASE_URL", URL)
    assert checkpointer_kind() == "sqlite"
    monkeypatch.setenv("CHECKPOINTER", "redis")
    with pytest.raises(CheckpointError, match="sqlite or postgres"), open_checkpointer():
        pass
