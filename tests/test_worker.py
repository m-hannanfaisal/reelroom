"""The GPU worker with fake pipelines. No torch, no GPU, no network."""

import io
from pathlib import Path

import pytest
from fake_supabase import Clock, FakeSupabase
from PIL import Image

from app.core.jobs import JobStore
from worker import models as models_module
from worker import worker as worker_module
from worker.models import Models


class FakePipe:
    def __init__(self, kind, log):
        self.kind, self.log = kind, log

    def __call__(self, **kwargs):
        self.log.append((self.kind, kwargs))
        if self.kind == "image":
            return type("R", (), {"images": [Image.new("RGB", (8, 8), (9, 9, 9))]})
        return type("R", (), {"frames": [["frame"]]})


def fake_models(calls=None):
    """Models with fake loaders that remember whether the other pipeline was still loaded."""
    log, state = calls if calls is not None else [], {"live": set(), "overlap": False}

    def loader(kind):
        def load():
            state["overlap"] |= bool(state["live"])
            state["live"].add(kind)
            return FakePipe(kind, log)

        return load

    def free():
        state["live"].clear()

    models = Models(loader("image"), loader("clip"), free)
    return models, log, state


@pytest.fixture
def clip_export(monkeypatch):
    """Stand in for diffusers' export_to_video, which needs the real library."""
    import sys
    import types

    module = types.ModuleType("diffusers.utils")
    module.export_to_video = lambda frames, path, fps: Path(path).write_bytes(b"mp4:%d" % fps)
    monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))
    monkeypatch.setitem(sys.modules, "diffusers.utils", module)


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 96), (50, 60, 70)).save(buffer, "PNG")
    return buffer.getvalue()


def setup():
    db = FakeSupabase()
    clock = Clock(db)
    return db, JobStore(db, clock=clock, sleep=clock.sleep), clock


def test_models_load_lazily_and_one_at_a_time(clip_export, tmp_path):
    models, _, state = fake_models()
    assert models.loads == []  # nothing loaded by creating the worker
    models.make_image("p", {"width": 8, "height": 8, "steps": 2})
    models.make_image("q", {"width": 8, "height": 8, "steps": 2})
    assert models.loads == ["image"]  # reused
    models.make_clip("m", Image.new("RGB", (8, 8)), {"width": 32, "height": 32, "num_frames": 9,
                                                      "steps": 1}, str(tmp_path / "clip.mp4"))  # fmt: skip
    assert models.loads == ["image", "clip"]
    assert not state["overlap"]  # the image model was freed before the clip model loaded
    assert state["live"] == {"clip"}


def test_image_call_uses_the_job_settings():
    models, log, _ = fake_models()
    data, kind = models.make_image("a cat", {"width": 512, "height": 896, "steps": 2})
    assert kind == "image/png" and data[:4] == b"\x89PNG"
    call = log[0][1]
    assert (call["width"], call["height"], call["num_inference_steps"]) == (512, 896, 2)


def test_loaders_use_dtype_not_torch_dtype():
    source = Path(models_module.__file__).read_text(encoding="utf-8")
    assert "dtype=" in source and "torch_dtype" not in source
    assert "LTXImageToVideoPipeline" in source and "enable_model_cpu_offload" in source
    assert "Lightricks/LTX-Video" in source


def test_image_job_is_uploaded_and_marked_done():
    db, store, _ = setup()
    models, _, _ = fake_models()
    job = store.enqueue("run1", "image", "a cat", {"width": 8, "height": 8, "steps": 2})
    worker_module.run(store, models, clock=store.clock, sleep=store.sleep, idle_exit_s=30)
    row = db.jobs(id=job)[0]
    assert row["status"] == "done" and row["result_path"] == f"run1/{job}.png"
    assert db.files[row["result_path"]][:4] == b"\x89PNG" and row["gpu_seconds"] is not None


def test_clip_job_gets_its_image_and_motion_prompt(clip_export):
    db, store, _ = setup()
    models, log, _ = fake_models()
    db.files["run1/in.png"] = png()
    params = {"width": 32, "height": 64, "num_frames": 49, "steps": 30, "fps": 24,
              "negative_prompt": "blurry"}  # fmt: skip
    job = store.enqueue("run1", "clip", "She rolls her wrists.", params, "run1/in.png")
    worker_module.run(store, models, clock=store.clock, sleep=store.sleep, idle_exit_s=30)
    row = db.jobs(id=job)[0]
    assert row["status"] == "done" and db.files[row["result_path"]] == b"mp4:24"
    call = log[0][1]
    assert call["prompt"] == "She rolls her wrists." and call["negative_prompt"] == "blurry"
    assert (call["num_frames"], call["num_inference_steps"]) == (49, 30)


def test_a_failing_job_is_marked_failed_and_the_worker_goes_on():
    db, store, _ = setup()
    models, _, _ = fake_models()
    bad = store.enqueue("run1", "clip", "p", {}, None)  # a clip job with no input image
    good = store.enqueue("run1", "image", "p", {"width": 8, "height": 8, "steps": 2})
    worker_module.run(store, models, clock=store.clock, sleep=store.sleep, idle_exit_s=30)
    assert db.jobs(id=bad)[0]["status"] == "failed" and "input image" in db.jobs(id=bad)[0]["error"]
    assert db.jobs(id=good)[0]["status"] == "done"


def test_worker_exits_after_ten_idle_minutes():
    _, store, clock = setup()
    models, _, _ = fake_models()
    reason = worker_module.run(store, models, clock=clock, sleep=clock.sleep)
    assert reason == "idle" and 600 <= clock.t < 610


def test_idle_clock_restarts_after_each_job_and_runtime_is_capped():
    db, store, clock = setup()
    models, _, _ = fake_models()
    for _ in range(3):
        store.enqueue("run1", "image", "p", {"width": 8, "height": 8, "steps": 2})
    # Each job takes 9 minutes of fake time; the idle clock never runs out.
    original = worker_module.handle

    def slow(job, store_, models_):
        result = original(job, store_, models_)
        clock.sleep(9 * 60)
        return result

    worker_module.handle = slow
    try:
        reason = worker_module.run(store, models, clock=clock, sleep=clock.sleep, max_runtime_s=15 * 60)
    finally:
        worker_module.handle = original
    assert reason == "max_runtime" and len(db.jobs(status="done")) == 2
    assert worker_module.MAX_RUNTIME_S == 11 * 3600 and worker_module.IDLE_EXIT_S == 600


def test_worker_refuses_to_start_without_a_gpu(monkeypatch, capsys):
    monkeypatch.setenv("SUPABASE_URL", "https://x.example")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "k")
    assert worker_module.main(check_gpu=lambda: "no usable GPU") == 1
    assert "no usable GPU" in capsys.readouterr().out


def test_main_needs_its_settings_and_never_prints_them(monkeypatch, capsys):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "very-secret")
    assert worker_module.main(check_gpu=lambda: None) == 1
    assert "very-secret" not in capsys.readouterr().out
