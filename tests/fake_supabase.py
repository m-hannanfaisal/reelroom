"""An in-memory stand-in for the Supabase client, with the claim_job rules of the SQL migration."""

import itertools
import uuid


class Reply:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, db, op, payload=None):
        self.db, self.op, self.payload, self.filters = db, op, payload, []

    def select(self, _columns="*"):
        return self

    def eq(self, column, value):
        self.filters.append((column, value))
        return self

    def execute(self):
        if self.db.fail:
            raise RuntimeError(self.db.fail)
        if self.op == "rpc":
            return Reply(self.db.claim())
        if self.op == "insert":
            return Reply([dict(self.db.insert(self.payload))])
        rows = [r for r in self.db.rows if all(r[c] == v for c, v in self.filters)]
        if self.op == "update":
            for row in rows:
                row.update(self.payload)
        return Reply([dict(r) for r in rows])


class Table:
    def __init__(self, db):
        self.db = db

    def insert(self, row):
        return Query(self.db, "insert", row)

    def select(self, _columns="*"):
        return Query(self.db, "select")

    def update(self, values):
        return Query(self.db, "update", values)


class Bucket:
    def __init__(self, files):
        self.files = files

    def upload(self, path, data, options=None):
        self.files[path] = data

    def download(self, path):
        return self.files[path]


class Storage:
    def __init__(self, files):
        self.files = files

    def from_(self, name):
        assert name == "assets"
        return Bucket(self.files)


class FakeSupabase:
    """`clock` is the database's `now()` in seconds; tests move it forward."""

    def __init__(self):
        self.rows, self.files, self.now, self.fail = [], {}, 1000.0, None
        self.counter = itertools.count()
        self.storage = Storage(self.files)

    def table(self, name):
        assert name == "jobs"
        return Table(self)

    def rpc(self, name):
        assert name == "claim_job"
        return Query(self, "rpc")

    def insert(self, row):
        job = {
            "id": str(uuid.uuid4()), "status": "pending", "attempts": 0, "error": None,
            "result_path": None, "gpu_seconds": None, "locked_at": None, "input_path": None,
            "params": {}, "created_at": next(self.counter), **row,
        }  # fmt: skip
        self.rows.append(job)
        return job

    def claim(self):
        """The same rules as claim_job() in supabase/migrations/001_jobs.sql."""
        for row in self.rows:
            if row["status"] == "running" and row["locked_at"] < self.now - 15 * 60:
                row["status"] = "failed" if row["attempts"] >= 3 else "pending"
                if row["status"] == "failed":
                    row["error"] = "worker stopped answering (3 attempts used)"
                row["locked_at"] = None
        pending = sorted((r for r in self.rows if r["status"] == "pending"), key=lambda r: r["created_at"])
        if not pending:
            return []
        job = pending[0]
        job.update(status="running", locked_at=self.now, attempts=job["attempts"] + 1, error=None)
        return [dict(job)]

    def jobs(self, **where):
        return [r for r in self.rows if all(r[k] == v for k, v in where.items())]


class Clock:
    """A fake clock whose sleep moves both it and the database's now()."""

    def __init__(self, db=None, on_sleep=None):
        self.t, self.db, self.on_sleep = 0.0, db, on_sleep

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds
        if self.db:
            self.db.now += seconds
        if self.on_sleep:
            self.on_sleep()
