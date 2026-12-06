"""API and UI tests. Model answers come from a seeded disk cache; speech and video are fakes."""

import os
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from test_agent import NumpyWhisper, seed_critic, seed_script
from test_video import FakeTTS

from app.agents.agent import agent_nodes
from app.agents.graph import VideoTools
from app.agents.images import reel_dir
from app.api.main import create_app
from app.api.runs import RunError
from app.api.settings import Settings
from app.core.cleanup import clean_old
from app.core.state import Budget
from app.tools.images import BACKENDS
from ui.app import escape, render, status_text, summary_text


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REELROOM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "runs.sqlite"))
    for name in ("LLM_PROVIDER", "LLM_MODEL", "REELROOM_CACHE", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "CHECKPOINTER", "DATABASE_URL"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)

    def no_network(self, request):
        raise AssertionError("test tried to reach the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    seed_script("t")
    seed_critic(tmp_path)
    seed_critic(tmp_path, wanted="wrists")


@pytest.fixture
def settings(tmp_path):
    return Settings(outputs_dir=tmp_path / "outputs", image_backend="mock")


def make_factory(settings, crash_in=None, video_outside=None):
    """Real nodes, except the editor and QA write a fake file instead of running FFmpeg."""

    def factory(backend, run_id=None):
        from app.core.llm import LLMClient

        video = VideoTools(FakeTTS(), NumpyWhisper())
        nodes = agent_nodes(LLMClient(), BACKENDS[backend](), video, settings.outputs_dir)

        def editor(state):
            folder = reel_dir(settings.outputs_dir, state)
            folder.mkdir(parents=True, exist_ok=True)
            path = video_outside or folder / "reel.mp4"
            Path(path).write_bytes(b"fake-mp4")
            return {"assets": {**state.assets, "video": str(Path(path).resolve())},
                    "status": "edited"}  # fmt: skip

        nodes["editor"] = editor
        nodes["final_qa"] = lambda state: {"status": "qa_passed"}
        if crash_in:
            def crash(state):
                raise RuntimeError("boom with a secret postgres://u:pw@h/db")

            nodes[crash_in] = crash
        return nodes

    return factory


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, make_factory(settings))) as client:
        yield client


def start(client, topic="t"):
    reply = client.post("/runs", json={"topic": topic})
    assert reply.status_code == 202
    return reply.json()["thread_id"]


def test_whole_flow_with_both_gates(client):
    tid = start(client)
    run = client.get(f"/runs/{tid}").json()
    assert run["state"] == "waiting_script" and run["step"] == "approve_script"
    assert run["script"]["hook"] == "Hook." and run["preview"] is None

    assert client.post(f"/runs/{tid}/approve").status_code == 202
    run = client.get(f"/runs/{tid}").json()
    assert run["state"] == "waiting_preview" and run["preview"] == f"/runs/{tid}/video"
    assert run["summary"]["image_backend"] == "mock" and "video_file" not in run
    video = client.get(run["preview"])
    assert video.status_code == 200 and video.content == b"fake-mp4"
    assert video.headers["content-type"] == "video/mp4"

    reject = client.post(f"/runs/{tid}/reject", json={"feedback": "scene 2: wrists"})
    assert reject.status_code == 202  # target defaults to images
    run = client.get(f"/runs/{tid}").json()
    assert run["state"] == "waiting_preview" and run["summary"]["retries"] == 1

    client.post(f"/runs/{tid}/approve")
    run = client.get(f"/runs/{tid}").json()
    assert (run["state"], run["step"], run["failure"]) == ("done", "finished", "")
    assert any("gate 2: images rejected" in line for line in run["log"])


def test_gate_1_reject_asks_for_a_new_script(client):
    seed_script("t", feedback="shorter")  # the rewrite answer; same script is fine
    tid = start(client)
    assert client.post(f"/runs/{tid}/reject", json={"feedback": "shorter"}).status_code == 202
    run = client.get(f"/runs/{tid}").json()
    assert run["state"] == "waiting_script" and run["summary"]["retries"] == 1


def test_errors(client):
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/runs/..%2Fetc").status_code == 404
    assert client.post("/runs/abc123/approve").status_code == 404
    assert client.post("/runs", json={"topic": ""}).status_code == 422
    assert client.post("/runs", json={"topic": "x" * 201}).status_code == 422
    assert client.post("/runs", json={"topic": "t", "mode": "wild"}).status_code == 422
    tid = start(client)
    assert client.get(f"/runs/{tid}/video").status_code == 404  # no video yet
    assert client.post(f"/runs/{tid}/reject", json={"feedback": ""}).status_code == 422
    client.post(f"/runs/{tid}/approve")
    bad = client.post(f"/runs/{tid}/reject", json={"feedback": "x", "target": "voice"})
    assert bad.status_code == 422
    client.post(f"/runs/{tid}/approve")  # done
    assert client.post(f"/runs/{tid}/approve").status_code == 409
    assert client.post(f"/runs/{tid}/resume").status_code == 409


def test_a_budget_stop_is_reported(settings, monkeypatch):
    monkeypatch.setattr("app.api.runs.AGENT_BUDGET", Budget(max_steps=2))
    with TestClient(create_app(settings, make_factory(settings))) as client:
        run = client.get(f"/runs/{start(client)}").json()
    assert run["state"] == "stopped" and "step budget of 2" in run["failure"]
    assert run["script"]["hook"] == "Hook."  # what was made so far is still returned
    assert "Stopped: a limit was reached" in status_text({**run, "step": "x"})


def test_resume_after_a_restart(settings):
    crashing = make_factory(settings, crash_in="voice")
    with TestClient(create_app(settings, crashing)) as first:
        tid = start(first)
        first.post(f"/runs/{tid}/approve")  # voice crashes
        run = first.get(f"/runs/{tid}").json()
        assert run["state"] == "failed" and "internal error (RuntimeError)" in run["failure"]
        assert "secret" not in run["failure"]
    # A new server process: same database, nothing in memory.
    with TestClient(create_app(settings, make_factory(settings))) as second:
        assert second.get(f"/runs/{tid}").json()["state"] == "paused"
        assert second.post(f"/runs/{tid}/resume").status_code == 202
        assert second.get(f"/runs/{tid}").json()["state"] == "waiting_preview"


def test_a_waiting_gate_survives_a_restart(settings):
    with TestClient(create_app(settings, make_factory(settings))) as first:
        tid = start(first)
    with TestClient(create_app(settings, make_factory(settings))) as second:
        assert second.get(f"/runs/{tid}").json()["state"] == "waiting_script"
        second.post(f"/runs/{tid}/approve")
        assert second.get(f"/runs/{tid}").json()["state"] == "waiting_preview"


def test_a_video_outside_outputs_is_never_served(settings, tmp_path):
    outside = tmp_path / "secret.mp4"
    factory = make_factory(settings, video_outside=outside)
    with TestClient(create_app(settings, factory)) as client:
        tid = start(client)
        client.post(f"/runs/{tid}/approve")
        assert client.get(f"/runs/{tid}").json()["preview"] is None
        assert client.get(f"/runs/{tid}/video").status_code == 404


def test_a_run_cannot_be_started_twice_at_once(settings):
    with TestClient(create_app(settings, make_factory(settings))) as client:
        manager = client.app.state.manager
        manager._claim("abc")
        with pytest.raises(RunError) as error:
            manager._claim("abc")
        assert error.value.code == 409


def test_health(client, monkeypatch):
    reply = client.get("/health")
    assert reply.json() == {"status": "ok", "database": "sqlite"}

    def down(saver):
        raise RuntimeError("postgres://user:pw@host/db is unreachable")

    monkeypatch.setattr("app.api.main.ping", down)
    reply = client.get("/health")
    assert reply.status_code == 503 and "pw" not in reply.text and "host" not in reply.text


def test_ui_is_mounted_and_api_still_works(client):
    page = client.get("/")
    assert page.status_code == 200 and "ReelRoom" in page.text
    assert client.get("/health").status_code == 200


def test_ui_panels():
    view = {
        "thread_id": "abc", "state": "waiting_preview", "step": "approve_preview",
        "script": {"hook": "H*", "scenes": [{"narration": "n"}], "cta": "c", "caption": "x",
                  "hashtags": ["#a"]},
        "video_file": "outputs/x/reel.mp4", "qa_problems": [],
        "credits": [
            {"source": "Pixabay", "author": "Ann_[x]", "page_url": "https://pixabay.com/photos/1/"},
            {"source": "Pixabay", "author": "Eve", "page_url": "https://evil.example/x"},
        ],
        "summary": {"steps": 9, "retries": 1, "seconds": 12.5, "image_backend": "stock",
                    "unchecked_images": 2, "max_steps": 40, "max_retries": 3, "max_seconds": 900},
        "failure": "",
    }  # fmt: skip
    shown = render(view)
    assert shown["preview_open"] and not shown["script_open"] and shown["video"]
    text = summary_text(view)
    assert "Steps: 9 of 40" in text and "Images from: stock" in text
    assert "**Photos from Pixabay**" in text
    assert "[Ann\\_\\[x\\]](https://pixabay.com/photos/1/)" in text
    assert "evil.example" not in text and "- Eve" in text
    assert escape("a*b") == "a\\*b"
    stopped = {**view, "state": "stopped", "failure": "retry budget of 3 used up"}
    assert "retry budget of 3 used up" in status_text(stopped)
    assert render(None, "no such run")["status"] == "no such run"


def test_cleanup_removes_only_old_items_in_the_given_folders(tmp_path):
    outputs, cache, models = tmp_path / "o", tmp_path / "c", tmp_path / "models"
    for folder in (outputs, cache, models):
        folder.mkdir()
    old, fresh = time.time() - 8 * 86400, time.time() - 1 * 86400
    (outputs / "old_run").mkdir()
    (outputs / "old_run" / "reel.mp4").write_bytes(b"x")
    (outputs / "new_run").mkdir()
    (outputs / "new_run" / "reel.mp4").write_bytes(b"x")
    (outputs / "mixed").mkdir()
    (outputs / "mixed" / "a.txt").write_text("x")  # old file, but the folder has a new one
    (outputs / "mixed" / "b.txt").write_text("x")
    (cache / "old.json").write_text("{}")
    (models / "kokoro.onnx").write_bytes(b"x")
    for path in (outputs / "old_run" / "reel.mp4", outputs / "old_run", outputs / "mixed" / "a.txt",
                 cache / "old.json", models / "kokoro.onnx"):  # fmt: skip
        os.utime(path, (old, old))
    for path in (outputs / "mixed" / "b.txt", outputs / "mixed", outputs / "new_run"):
        os.utime(path, (fresh, fresh))
    os.utime(outputs / "new_run" / "reel.mp4", (fresh, fresh))
    assert clean_old([outputs, cache, tmp_path / "missing"], 7) == 2
    assert sorted(p.name for p in outputs.iterdir()) == ["mixed", "new_run"]
    assert list(cache.iterdir()) == [] and (models / "kokoro.onnx").exists()


def test_settings_cleanup_never_includes_models_or_the_database(settings):
    folders = [p.name for p in settings.cleanup_folders()]
    assert folders == ["outputs", "cache"]  # cache is REELROOM_CACHE_DIR in this test

