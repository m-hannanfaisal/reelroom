"""The job queue between the app and the GPU worker.

The contract is the `jobs` table and the private `assets` bucket in Supabase
(supabase/migrations/001_jobs.sql). Standard library only, so the Kaggle worker can import it.
"""

import os
import time
from collections.abc import Callable

BUCKET = "assets"
CLAIM_FUNCTION = "claim_job"
MAX_ERROR_CHARS = 500


class JobError(Exception):
    pass


class JobFailed(JobError):
    """The worker marked the job failed."""


class JobTimeout(JobError):
    def __init__(self, message: str, started: bool):
        super().__init__(message)
        self.started = started  # False: no worker ever picked the job up


class JobStore:
    """Talks to Supabase through an injected client, so tests need no network."""

    def __init__(
        self,
        client,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_seconds: float = 3.0,
    ):
        self.client, self.clock, self.sleep, self.poll_seconds = client, clock, sleep, poll_seconds

    @classmethod
    def from_env(cls, **kwargs) -> "JobStore | None":
        """None when the server has no Supabase settings (Full mode then uses Demo behavior)."""
        url = os.getenv("SUPABASE_URL", "").strip()
        key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
        if not (url and key):
            return None
        try:
            from supabase import create_client

            return cls(create_client(url, key), **kwargs)
        except Exception as exc:  # noqa: BLE001 - the message must not echo the URL or key
            raise JobError(f"could not set up the Supabase client ({type(exc).__name__})") from None

    def _call(self, request: Callable):
        try:
            return request()
        except JobError:
            raise
        except Exception as exc:  # noqa: BLE001 - library errors can echo URLs and headers
            raise JobError(f"Supabase request failed ({type(exc).__name__})") from None

    # Jobs

    def enqueue(
        self, run_id: str, kind: str, prompt: str, params: dict, input_path: str | None = None
    ) -> str:
        row = {"run_id": run_id, "kind": kind, "prompt": prompt, "params": params,
               "input_path": input_path}  # fmt: skip
        reply = self._call(lambda: self.client.table("jobs").insert(row).execute())
        if not reply.data:
            raise JobError("Supabase did not return the new job")
        return reply.data[0]["id"]

    def get(self, job_id: str) -> dict:
        reply = self._call(
            lambda: self.client.table("jobs").select("*").eq("id", job_id).execute()
        )
        if not reply.data:
            raise JobError("job not found")
        return reply.data[0]

    def claim(self) -> dict | None:
        reply = self._call(lambda: self.client.rpc(CLAIM_FUNCTION).execute())
        return reply.data[0] if reply.data else None

    def complete(self, job_id: str, result_path: str, gpu_seconds: float) -> None:
        values = {"status": "done", "result_path": result_path, "gpu_seconds": gpu_seconds,
                  "error": None}  # fmt: skip
        self._call(
            lambda: self.client.table("jobs").update(values)
            .eq("id", job_id).eq("status", "running").execute()
        )  # fmt: skip

    def fail(self, job_id: str, error: str) -> None:
        values = {"status": "failed", "error": error[:MAX_ERROR_CHARS]}
        self._call(lambda: self.client.table("jobs").update(values).eq("id", job_id).execute())

    def cancel_pending(self, job_id: str) -> None:
        """Stop a job no worker has started, so it does not waste GPU time later."""
        values = {"status": "failed", "error": "cancelled: no worker picked it up in time"}
        self._call(
            lambda: self.client.table("jobs").update(values)
            .eq("id", job_id).eq("status", "pending").execute()
        )  # fmt: skip

    def wait(self, job_id: str, timeout: float) -> dict:
        """Poll until the job is done. Raises JobFailed or JobTimeout."""
        began, started = self.clock(), False
        while True:
            job = self.get(job_id)
            if job["status"] == "done" and job.get("result_path"):
                return job
            if job["status"] == "failed":
                raise JobFailed(job.get("error") or "the worker marked the job failed")
            started = started or job["status"] == "running"
            left = timeout - (self.clock() - began)
            if left <= 0:
                state = "was still running" if started else "was never picked up"
                raise JobTimeout(f"the GPU job {state} after {timeout:g} s", started)
            self.sleep(min(self.poll_seconds, left))

    # Files

    def upload(self, path: str, data: bytes, content_type: str) -> None:
        options = {"content-type": content_type, "upsert": "true"}
        self._call(lambda: self.client.storage.from_(BUCKET).upload(path, data, options))

    def download(self, path: str) -> bytes:
        return self._call(lambda: self.client.storage.from_(BUCKET).download(path))
