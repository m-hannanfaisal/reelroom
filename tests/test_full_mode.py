"""Full mode: GPU backends, fallbacks, shot planner, clips, the graph and the API.

A fake Supabase client and a fake worker stand in for the GPU; nothing touches a network.
"""

import io

import httpx
import pytest
from fake_supabase import Clock, FakeSupabase
from PIL import Image
from test_agent import NumpyWhisper, seed_critic, seed_script
from test_video import SCRIPT, FakeTTS

from app.agents.agent import FULL_BUDGET, agent_nodes, build_agent, run_config, scene_report
from app.agents.graph import VideoTools
from app.agents.images import make_images, reel_dir
from app.agents.shots import make_clips, make_shot_planner
from app.core.checkpoint import open_checkpointer
from app.core.jobs import JobStore
from app.core.state import ReelState, Script
from app.tools import ffmpeg
from app.tools.clips import ClipBackend, ClipError, make_gpu_backends
from app.tools.images import STYLE_PREFIX, ImageError, KaggleBackend, MockBackend, WorkerState
from worker import worker as worker_module
from worker.models import Models

MOTIONS = [
    "A woman slowly rolls her wrists, the camera pans left, warm window light.",
    "A man stretches his arms overhead while the camera zooms in, soft daylight.",
    "A hand types on a keyboard, the camera tilts up, cool blue light.",
    "A person walks past the desk and turns, the camera follows, evening light.",
]
FULL_SCRIPT = Script.model_validate(
    {
        **SCRIPT.model_dump(),
        "scenes": [
            {**scene.model_dump(), "motion": MOTIONS[i], "keywords": ["desk", f"k{i}"]}
            for i, scene in enumerate(SCRIPT.scenes)
        ],
    }
)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REELROOM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "runs.sqlite"))
    for name in ("LLM_PROVIDER", "LLM_MODEL", "REELROOM_CACHE", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "CHECKPOINTER", "DATABASE_URL", "SUPABASE_URL", "SUPABASE_SECRET_KEY", "MAX_CLIPS",
                 "CLIP_FRAMES", "CLIP_STEPS"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)

    def no_network(self, request):
        raise AssertionError("test tried to reach the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)


class FakeGpu:
    """A Supabase fake plus a worker that serves one job every time the app sleeps."""

    def __init__(self, serve=True):
        self.db = FakeSupabase()
        self.clock = Clock(self.db, on_sleep=self.step)
        self.store = JobStore(self.db, clock=self.clock, sleep=self.clock.sleep, poll_seconds=3)
        self.worker_store = JobStore(self.db, clock=self.clock, sleep=self.clock.sleep)
        self.serve, self.fail_kind = serve, None
        self.models = Models(lambda: self, lambda: self, lambda: None)  # loaders unused here
        self.models.make_image = lambda prompt, params: (png(), "image/png")
        self.models.make_clip = lambda prompt, image, params, out: (b"mp4", "video/mp4")

    def step(self):
        if not self.serve:
            return
        job = self.worker_store.claim()
        if job is None:
            return
        if job["kind"] == self.fail_kind:
            self.worker_store.fail(job["id"], "CUDA out of memory")
            return
        result, seconds = worker_module.handle(job, self.worker_store, self.models)
        self.worker_store.complete(job["id"], result, seconds + 5)


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 96), (50, 60, 70)).save(buffer, "PNG")
    return buffer.getvalue()


class Recorder(MockBackend):
    """The stock fallback: remembers what it was asked to search for."""

    name = "stock"

    def __init__(self):
        self.prompts = []
        self.used = set()
        self.credit = None

    def generate(self, prompt, size):
        self.prompts.append(prompt)
        return super().generate(prompt, size)


def gpu_backends(gpu, fallback=None):
    worker = WorkerState()
    return (
        KaggleBackend(gpu.store, "run1", fallback or Recorder(), worker),
        ClipBackend(gpu.store, "run1", worker),
        worker,
    )


# Image backend


def test_gpu_image_comes_back_with_its_gpu_time():
    gpu = FakeGpu()
    images, _, _ = gpu_backends(gpu)
    data = images.generate(STYLE_PREFIX + "a desk", (1080, 1920))
    assert data[:4] == b"\x89PNG" and images.source == "kaggle" and images.gpu_seconds >= 5
    job = gpu.db.jobs(kind="image")[0]
    assert job["params"] == {"width": 512, "height": 896, "steps": 2}


def test_image_never_picked_up_falls_back_after_3_minutes_and_stops_waiting():
    gpu = FakeGpu(serve=False)
    fallback = Recorder()
    images, clips, worker = gpu_backends(gpu, fallback)
    images.generate("gpu words", (1080, 1920), fallback_prompt="stock words")
    assert fallback.prompts == ["stock words"]
    assert images.source == "stock" and "worker is off" in images.reason
    assert 180 <= gpu.clock.t < 190 and worker.off
    assert gpu.db.jobs(kind="image")[0]["status"] == "failed"  # cancelled, so it cannot run later
    waited = gpu.clock.t
    images.generate("again", (1080, 1920))
    assert gpu.clock.t == waited and len(gpu.db.jobs()) == 1  # no second wait, no second job
    with pytest.raises(ClipError, match="off"):  # clips share the verdict
        clips.make(1, None, "m", None, 600)


def test_image_job_that_fails_or_hangs_while_running_falls_back_without_switching_off():
    gpu = FakeGpu()
    gpu.fail_kind = "image"
    images, _, worker = gpu_backends(gpu)
    images.generate("p", (1080, 1920))
    assert images.source == "stock" and "out of memory" in images.reason and not worker.off
    stuck = FakeGpu(serve=False)  # a worker took the job and died
    original = stuck.db.insert

    def insert_running(row):
        job = original(row)
        job.update(status="running", locked_at=stuck.db.now)
        return job

    stuck.db.insert = insert_running
    images, _, worker = gpu_backends(stuck)
    images.generate("p", (1080, 1920))
    assert "still running" in images.reason and not worker.off


def test_without_supabase_settings_everything_is_demo_behavior():
    fallback = Recorder()
    images, clips = make_gpu_backends("run1", fallback)
    images.generate("p", (1080, 1920))
    assert images.source == "stock" and "not configured" in images.reason
    with pytest.raises(ClipError, match="not configured"):
        clips.make(1, None, "m", None, 600)


# Clips


def test_clip_is_uploaded_prompted_and_downloaded(tmp_path):
    gpu = FakeGpu()
    _, clips, _ = gpu_backends(gpu)
    image = tmp_path / "s.png"
    image.write_bytes(png())
    seconds = clips.make(2, image, "A woman rolls her wrists.", tmp_path / "out" / "c.mp4", 600)
    assert (tmp_path / "out" / "c.mp4").read_bytes() == b"mp4" and seconds >= 5
    job = gpu.db.jobs(kind="clip")[0]
    assert "A woman rolls her wrists." in job["prompt"]  # the motion sentence is the LTX prompt
    assert job["input_path"] in gpu.db.files
    assert (job["params"]["num_frames"], job["params"]["steps"]) == (49, 30)
    assert (job["params"]["width"], job["params"]["height"]) == (512, 768)


def test_clip_timeout_is_10_minutes_and_keeps_pan_zoom(tmp_path):
    gpu = FakeGpu(serve=False)
    _, clips, worker = gpu_backends(gpu)
    image = tmp_path / "s.png"
    image.write_bytes(png())
    with pytest.raises(ClipError, match="never picked up"):
        clips.make(1, image, "m", tmp_path / "c.mp4", 600)
    assert 600 <= gpu.clock.t < 610 and worker.off and not (tmp_path / "c.mp4").exists()


# Planner and clips node


def state_with(script=FULL_SCRIPT, **assets):
    return ReelState(topic="t", script=script, mode="full", image_backend="kaggle", run_id="run1",
                     budget=FULL_BUDGET, assets=assets)  # fmt: skip


def test_at_most_three_clips_even_if_every_scene_moves(monkeypatch):
    monkeypatch.setenv("MAX_CLIPS", "50")
    shots = make_shot_planner()(state_with())["shots"]
    kinds = [s["kind"] for s in shots]
    assert kinds.count("ai_clip") == 3 and len(shots) == 4
    assert all(s["reason"] for s in shots)
    assert "only 3 clips" in next(s["reason"] for s in shots if s["kind"] == "motion_still")


def test_scenes_without_motion_get_no_clip():
    plain = state_with(script=SCRIPT)  # the test script has no motion sentences
    shots = make_shot_planner()(plain)["shots"]
    assert {s["kind"] for s in shots} == {"motion_still"}
    assert "no motion" in shots[0]["reason"]


def run_clips(tmp_path, gpu, state):
    _, clip_backend, _ = gpu_backends(gpu)
    picture = tmp_path / "pic.png"
    picture.write_bytes(png())
    state = state.model_copy(update={"assets": {"images": [
        {"scene": n, "path": str(picture), "source": "kaggle"} for n in range(1, 5)]}})  # fmt: skip
    state = state.model_copy(update=make_shot_planner()(state))
    return state, make_clips(clip_backend, tmp_path / "out")(state)


def test_clips_node_records_what_each_scene_got(tmp_path):
    gpu = FakeGpu()
    _, update = run_clips(tmp_path, gpu, state_with())
    clips = update["assets"]["clips"]
    assert sorted(k for k, v in clips.items() if v["source"] == "ai_clip") == ["1", "2", "3"]
    assert clips["4"]["source"] == "motion_still" and clips["4"]["reason"]
    assert len(gpu.db.jobs(kind="clip")) == 3
    sent = " ".join(j["prompt"] for j in gpu.db.jobs(kind="clip"))
    assert MOTIONS[0] in sent and MOTIONS[3] not in sent


def test_a_missing_worker_leaves_every_scene_on_pan_zoom(tmp_path):
    gpu = FakeGpu(serve=False)
    _, update = run_clips(tmp_path, gpu, state_with())
    clips = update["assets"]["clips"]
    assert {c["source"] for c in clips.values()} == {"motion_still"}
    assert "never picked up" in clips["1"]["reason"] and "off" in clips["2"]["reason"]
    assert len(gpu.db.jobs(kind="clip")) == 1 and gpu.clock.t < 700  # only the first one waited


def test_clips_stop_when_the_run_budget_is_nearly_gone(tmp_path):
    gpu = FakeGpu()
    state = state_with()
    state = state.model_copy(update={"budget": state.budget.model_copy(update={"max_seconds": 200})})
    _, update = run_clips(tmp_path, gpu, state)
    assert "not enough time" in update["assets"]["clips"]["1"]["reason"]
    assert not gpu.db.jobs(kind="clip")


def test_redo_keeps_clips_of_unchanged_pictures(tmp_path):
    gpu = FakeGpu()
    state, update = run_clips(tmp_path, gpu, state_with())
    again = state.model_copy(update={"assets": update["assets"]})
    make_clips(gpu_backends(gpu)[1], tmp_path / "out")(again)
    assert len(gpu.db.jobs(kind="clip")) == 3  # nothing new was asked for


# Images node with the GPU backend


def test_images_node_records_gpu_and_fallback_sources(tmp_path):
    gpu = FakeGpu()
    fallback = Recorder()
    images, _, _ = gpu_backends(gpu, fallback)
    update = make_images(images, tmp_path / "out")(state_with())
    items = update["assets"]["images"]
    assert {i["source"] for i in items} == {"kaggle"} and all(i["gpu_seconds"] >= 5 for i in items)
    assert not fallback.prompts

    off = FakeGpu(serve=False)
    images, _, _ = gpu_backends(off, fallback)
    update = make_images(images, tmp_path / "out2")(state_with())
    items = update["assets"]["images"]
    assert {i["source"] for i in items} == {"stock"}
    assert "worker is off" in items[0]["fallback_reason"]
    assert fallback.prompts[0] == STYLE_PREFIX + "desk k0"  # scene keywords, not the GPU prompt


# Whole graph and API


def full_nodes(tmp_path, gpu):
    images, clips, _ = gpu_backends(gpu)
    video = VideoTools(FakeTTS(), NumpyWhisper())
    nodes = agent_nodes(
        __import__("app.core.llm", fromlist=["LLMClient"]).LLMClient(), images, video,
        tmp_path / "out", clips,
    )  # fmt: skip

    def editor(state):
        return {"assets": {**state.assets, "video": "reel.mp4"}, "status": "edited"}

    nodes.update(editor=editor, final_qa=lambda state: {"status": "qa_passed"})
    return nodes


def drive_full(tmp_path, gpu):
    from langgraph.types import Command

    seed_script(script=FULL_SCRIPT)
    seed_critic(tmp_path)
    config = run_config("run1", FULL_BUDGET.max_steps)
    with open_checkpointer() as saver:
        graph = build_agent(full_nodes(tmp_path, gpu), saver)
        graph.invoke(state_with(), config)
        graph.invoke(Command(resume={"approve": True}), config)
        snapshot = graph.get_state(config)
    return ReelState.model_validate(snapshot.values), snapshot


def test_full_mode_graph_makes_gpu_images_and_three_clips(tmp_path):
    gpu = FakeGpu()
    state, snapshot = drive_full(tmp_path, gpu)
    assert snapshot.interrupts[0].value["gate"] == "preview"
    assert [s["kind"] for s in state.shots].count("ai_clip") == 3
    rows = scene_report(state)
    assert {r["image_source"] for r in rows} == {"kaggle"}
    assert [r["motion"] for r in rows] == ["ai_clip", "ai_clip", "ai_clip", "motion_still"]
    assert "shot_planner" in " ".join(state.run_log) and "3 AI clip(s)" in " ".join(state.run_log)


def test_full_mode_without_a_worker_still_finishes_with_demo_behavior(tmp_path):
    gpu = FakeGpu(serve=False)
    state, snapshot = drive_full(tmp_path, gpu)
    assert snapshot.interrupts[0].value["gate"] == "preview" and state.status == "qa_passed"
    rows = scene_report(state)
    assert {r["image_source"] for r in rows} == {"stock"}
    assert {r["motion"] for r in rows} == {"motion_still"}
    assert "worker is off" in rows[0]["image_note"] and rows[1]["motion_note"]


def test_demo_mode_never_visits_the_clip_steps(tmp_path):
    from langgraph.types import Command

    seed_script()
    seed_critic(tmp_path)
    visited = []
    nodes = full_nodes(tmp_path, FakeGpu())
    for name in ("shot_planner", "clips"):
        nodes[name] = lambda state, name=name: visited.append(name) or {}
    config = run_config("run1", 40)
    with open_checkpointer() as saver:
        graph = build_agent(nodes, saver)
        graph.invoke(ReelState(topic="t", run_id="run1"), config)
        graph.invoke(Command(resume={"approve": True}), config)
    assert visited == []


def test_api_starts_a_full_run_and_reports_each_scene(tmp_path):
    from fastapi.testclient import TestClient

    from app.api.main import create_app
    from app.api.settings import Settings
    from ui.app import summary_text

    seed_script("t", script=FULL_SCRIPT)
    seed_critic(tmp_path)
    settings = Settings(outputs_dir=tmp_path / "outputs", image_backend="mock")
    gpu = FakeGpu()
    seen = []

    def factory(backend, run_id):
        seen.append((backend, run_id))
        return full_nodes(tmp_path, gpu)

    with TestClient(create_app(settings, factory)) as client:
        assert client.post("/runs", json={"topic": "t", "mode": "wild"}).status_code == 422
        tid = client.post("/runs", json={"topic": "t", "mode": "full"}).json()["thread_id"]
        assert client.post(f"/runs/{tid}/approve").status_code == 202
        run = client.get(f"/runs/{tid}").json()
    assert seen[0] == ("kaggle", tid) and run["mode"] == "full"
    assert run["summary"]["max_seconds"] == 3600 and run["summary"]["gpu_seconds"] > 0
    assert [s["motion"] for s in run["scenes"]].count("ai_clip") == 3
    text = summary_text(run)
    assert "Scene 1: image from kaggle, motion ai_clip" in text and "GPU seconds used" in text


def test_cli_accepts_full_mode_with_a_longer_default_budget(tmp_path, monkeypatch):
    from app import agent as cli

    seen = {}

    def fake_nodes(llm, images, video, out_dir, clips=None):
        seen.update(images=images.name, clips=clips)
        raise ImageError("stop here")

    monkeypatch.setattr(cli, "drive", lambda *a, **k: 0)
    cli.main(["--topic", "t", "--mode", "full"], make_nodes=fake_nodes)
    assert seen["images"] == "kaggle" and seen["clips"] is not None


# FFmpeg


def test_a_clip_scene_plays_the_clip_then_holds_its_last_frame(tmp_path):
    source = tmp_path / "s.png"
    Image.new("RGB", (512, 768), (200, 100, 50)).save(source)
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(ffmpeg.ken_burns_cmd(source, clip, 1.0))  # a 1 s stand-in for an LTX clip
    scene = tmp_path / "scene.mp4"
    ffmpeg.run(ffmpeg.clip_scene_cmd(clip, scene, 2.5))
    info = ffmpeg.parse_probe(ffmpeg.run(ffmpeg.probe_cmd(scene)))
    assert info["size"] == (1080, 1920) and info["seconds"] == pytest.approx(2.5, abs=0.15)


def test_editor_uses_the_clip_for_a_clip_scene(tmp_path):
    from app.agents.captions import make_captions
    from app.agents.editor import make_editor
    from app.agents.voice import make_voice

    out = tmp_path / "reel"
    picture = tmp_path / "a.png"
    Image.new("RGB", (800, 1200), (200, 120, 60)).save(picture)
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(ffmpeg.ken_burns_cmd(picture, clip, 0.5))
    images = [{"scene": n, "path": str(picture)} for n in range(1, 5)]
    clips = {"2": {"source": "ai_clip", "path": str(clip), "image": str(picture), "reason": ""}}
    state = ReelState(topic="t", script=SCRIPT, assets={"images": images, "clips": clips})
    for node in (make_voice(FakeTTS(), out), make_captions(NumpyWhisper(), out), make_editor(out)):
        state = state.model_copy(update=node(state))
        assert state.status != "failed", state.run_log[-1]
    assert (reel_dir(out, state) / "scene2.mp4").is_file() and state.assets["video"].endswith("reel.mp4")
