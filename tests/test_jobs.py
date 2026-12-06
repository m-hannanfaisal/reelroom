"""Job queue, GPU settings and the SQL contract. A fake Supabase client; no network."""

from pathlib import Path

import pytest
from fake_supabase import Clock, FakeSupabase

from app.core.gpuconfig import ClipConfig, ConfigError, ImageConfig, max_clips
from app.core.jobs import JobError, JobFailed, JobStore, JobTimeout

SQL = (Path(__file__).parents[1] / "supabase" / "migrations" / "001_jobs.sql").read_text(encoding="utf-8")


def store_for(db=None, clock=None):
    db = db or FakeSupabase()
    clock = clock or Clock(db)
    return JobStore(db, clock=clock, sleep=clock.sleep, poll_seconds=3), db, clock


def test_sql_has_the_queue_rules():
    text = " ".join(SQL.lower().split())
    for needle in (
        "for update skip locked",
        "interval '15 minutes'",
        "attempts >= 3",
        "enable row level security",
        "on conflict (id) do update set public = false",
        "grant execute on function public.claim_job() to service_role",
        "grant select, insert, update, delete on table public.jobs to service_role",
        "revoke all on function public.claim_job() from public, anon, authenticated",
    ):
        assert needle in text, needle
    assert "create policy" not in text  # no policy: only the secret key gets in
    for column in ("run_id", "kind", "prompt", "input_path", "status", "result_path", "attempts",
                   "error", "locked_at", "created_at", "updated_at"):  # fmt: skip
        assert column in text
    assert "'image', 'clip'" in text and "'pending', 'running', 'done', 'failed'" in text


def test_claim_takes_the_oldest_pending_job_once():
    store, _, _ = store_for()
    first = store.enqueue("r", "image", "a", {})
    second = store.enqueue("r", "image", "b", {})
    assert store.claim()["id"] == first
    assert store.claim()["id"] == second
    assert store.claim() is None


def test_stuck_job_returns_after_15_minutes_and_fails_after_3_attempts():
    store, db, _ = store_for()
    job = store.enqueue("r", "clip", "p", {})
    for attempt in (1, 2, 3):
        claimed = store.claim()
        assert claimed["id"] == job and claimed["attempts"] == attempt
        db.now += 14 * 60
        assert store.claim() is None  # still within the 15 minutes
        db.now += 2 * 60
    assert store.claim() is None
    row = db.jobs(id=job)[0]
    assert row["status"] == "failed" and "3 attempts" in row["error"]


def test_complete_does_not_revive_a_cancelled_job():
    store, db, _ = store_for()
    job = store.enqueue("r", "image", "p", {})
    store.cancel_pending(job)
    store.complete(job, "r/x.png", 5.0)
    assert db.jobs(id=job)[0]["status"] == "failed"
    other = store.enqueue("r", "image", "p", {})
    store.claim()
    store.complete(other, "r/y.png", 6.5)
    row = db.jobs(id=other)[0]
    assert row["status"] == "done" and row["gpu_seconds"] == 6.5


def test_wait_returns_failed_and_timed_out_jobs_as_errors():
    store, db, clock = store_for()
    job = store.enqueue("r", "image", "p", {})
    with pytest.raises(JobTimeout) as timeout:
        store.wait(job, 180)
    assert not timeout.value.started and clock.t == pytest.approx(180, abs=3)

    store.claim()
    with pytest.raises(JobTimeout) as stuck:
        store.wait(job, 30)
    assert stuck.value.started

    store.fail(job, "x" * 2000)
    with pytest.raises(JobFailed):
        store.wait(job, 30)
    assert len(db.jobs(id=job)[0]["error"]) == 500


def test_library_errors_never_leak_urls_or_keys():
    store, db, _ = store_for()
    db.fail = "https://abc.supabase.co/rest/v1 apikey=SECRET-KEY"
    with pytest.raises(JobError) as error:
        store.enqueue("r", "image", "p", {})
    assert "SECRET" not in str(error.value) and "supabase.co" not in str(error.value)


def test_store_from_env_needs_both_settings(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "k")
    assert JobStore.from_env() is None


# GPU settings


def test_defaults_match_the_measured_setup():
    clip, image = ClipConfig.from_env(), ImageConfig.from_env()
    assert (clip.width, clip.height, clip.frames, clip.steps) == (512, 768, 49, 30)
    assert (image.width, image.height, image.steps) == (512, 896, 2)
    assert clip.seconds == pytest.approx(2.04, abs=0.01)


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("CLIP_FRAMES", "73")
    monkeypatch.setenv("CLIP_STEPS", "20")
    monkeypatch.setenv("CLIP_WIDTH", "480")
    monkeypatch.setenv("CLIP_HEIGHT", "704")
    clip = ClipConfig.from_env()
    assert (clip.frames, clip.steps, clip.width, clip.height) == (73, 20, 480, 704)


@pytest.mark.parametrize(
    ("name", "value"),
    [("CLIP_FRAMES", "50"), ("CLIP_FRAMES", "x"), ("CLIP_WIDTH", "500"), ("CLIP_STEPS", "0")],
)
def test_bad_clip_settings_say_what_is_wrong(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=name.split("_")[0] + "|CLIP"):
        ClipConfig.from_env()


def test_prompt_template_wraps_the_motion_sentence(tmp_path, monkeypatch):
    assert "A woman rolls her wrists." in ClipConfig.from_env().prompt("A woman rolls her wrists.")
    template = tmp_path / "t.md"
    template.write_text("Film: {motion} End.", encoding="utf-8")
    monkeypatch.setenv("CLIP_PROMPT_TEMPLATE", str(template))
    assert ClipConfig.from_env().prompt(" Go. ") == "Film: Go. End."
    template.write_text("{nope}", encoding="utf-8")
    with pytest.raises(ConfigError, match="template"):
        ClipConfig.from_env().prompt("x")


def test_three_clips_is_a_hard_cap(monkeypatch):
    assert max_clips() == 3
    monkeypatch.setenv("MAX_CLIPS", "9")
    assert max_clips() == 3
    monkeypatch.setenv("MAX_CLIPS", "1")
    assert max_clips() == 1
