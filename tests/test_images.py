import base64
import io
import json

import httpx
import pytest
from PIL import Image

from app.agents.graph import run_pipeline
from app.agents.visual_critic import downscale
from app.core.llm import LLMClient
from app.core.state import ReelState
from app.tools.images import STYLE_PREFIX, ImageError, KaggleBackend, MockBackend, StockBackend

SCRIPT = {
    "hook": "h",
    "scenes": [
        {"narration": f"n{i}", "on_screen_text": "t", "visual_prompt": f"v{i}", "duration_s": 9}
        for i in range(4)
    ],
    "cta": "c",
    "caption": "p",
    "hashtags": ["#a"],
}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REELROOM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("PEXELS_API_KEY", "pexels-key")
    for name in ("LLM_PROVIDER", "LLM_MODEL", "REELROOM_CACHE"):
        monkeypatch.delenv(name, raising=False)

    def no_network(self, request):
        raise AssertionError("test tried to reach the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)


def reply(payload: dict) -> httpx.Response:
    content = {"parts": [{"text": json.dumps(payload)}]}
    return httpx.Response(200, json={"candidates": [{"content": content}]})


def verdict(score: int, better: str = "a clearer shot") -> httpx.Response:
    return reply({"score": score, "issues": [] if score >= 7 else ["blurry"], "better_prompt": better})


class Recorder(MockBackend):
    """Mock backend whose image differs per prompt, so each retry is critiqued afresh."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, size):
        self.prompts.append(prompt)
        buffer = io.BytesIO()
        Image.new("RGB", size, (len(self.prompts), 0, 0)).save(buffer, "PNG")
        return buffer.getvalue()


def run(*critiques, backend=None, topic="t"):
    queue = [reply(SCRIPT), *critiques]
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return queue.pop(0)

    llm = LLMClient(transport=httpx.MockTransport(handle), max_retries=0)
    state = run_pipeline(ReelState(topic=topic), llm, backend or Recorder())
    assert not queue
    return state, llm, requests


def test_every_scene_accepted_first_time():
    state, _, requests = run(*[verdict(8) for _ in range(4)], backend=MockBackend())
    images = state.assets["images"]
    assert state.status == "illustrated"
    assert [i["accepted"] for i in images] == [True] * 4
    assert all(i["prompt"].startswith(STYLE_PREFIX) for i in images)
    sent = requests[1]["contents"][0]["parts"][1]["inlineData"]
    with Image.open(io.BytesIO(base64.b64decode(sent["data"]))) as small:
        assert max(small.size) == 512


def test_rejected_then_fixed():
    backend = Recorder()
    state, _, _ = run(verdict(4, "hands on a desk"), *[verdict(9) for _ in range(4)], backend=backend)
    first = state.assets["images"][0]
    assert (first["accepted"], first["score"]) == (True, 9)
    assert first["path"].endswith("scene1_try2.png")
    assert backend.prompts[-1] == STYLE_PREFIX + "hands on a desk"
    assert any("scene 1 try 1: score 4" in line for line in state.run_log)


def test_two_retries_then_keeps_best_with_warning():
    backend = Recorder()
    state, _, _ = run(
        verdict(3), verdict(6), verdict(5), *[verdict(8) for _ in range(3)], backend=backend
    )
    first = state.assets["images"][0]
    assert (first["accepted"], first["score"]) == (False, 6)
    assert first["path"].endswith("scene1_try2.png")
    assert len(backend.prompts) == 6  # 4 first images and 2 retries
    assert any("WARNING scene 1" in line for line in state.run_log)


def test_second_run_uses_the_cache():
    run(*[verdict(8) for _ in range(4)])
    llm = LLMClient()
    state = run_pipeline(ReelState(topic="t"), llm, Recorder())
    assert state.status == "illustrated"
    assert (llm.usage.api_calls, llm.usage.cache_hits) == (0, 5)


def test_critic_error_keeps_the_image():
    state, _, _ = run(httpx.Response(401), *[verdict(8) for _ in range(3)])
    first = state.assets["images"][0]
    assert first["path"] and first["score"] is None and not first["accepted"]
    assert any("401" in line for line in state.run_log)


def test_failed_image_leaves_scene_empty_and_continues():
    class Flaky(Recorder):
        def generate(self, prompt, size):
            if prompt.endswith("v0"):
                raise ImageError("nothing found")
            return super().generate(prompt, size)

    state, _, _ = run(*[verdict(8) for _ in range(3)], backend=Flaky())
    assert state.assets["images"][0]["path"] is None
    assert [i["accepted"] for i in state.assets["images"]] == [False, True, True, True]


def test_failed_script_skips_images():
    llm = LLMClient(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    state = run_pipeline(ReelState(topic="t"), llm, MockBackend())
    assert state.status == "failed" and "images" not in state.assets


def test_downscale_never_enlarges(tmp_path):
    Image.new("RGB", (100, 200)).save(tmp_path / "a.png")
    with Image.open(io.BytesIO(downscale(tmp_path / "a.png"))) as small:
        assert small.size == (100, 200)


def test_kaggle_is_a_stub():
    with pytest.raises(NotImplementedError):
        KaggleBackend().generate("p", (1080, 1920))


def test_stock_searches_subject_and_skips_used_photos():
    def handle(request):
        if request.url.host == "api.pexels.com":
            assert request.url.params["query"] == "desk stretch"
            assert request.headers["authorization"] == "pexels-key"
            photos = [{"id": i, "src": {"large2x": f"https://img.test/{i}"}} for i in (1, 2)]
            return httpx.Response(200, json={"photos": photos})
        assert "authorization" not in request.headers
        return httpx.Response(200, content=request.url.path.encode())

    stock = StockBackend(transport=httpx.MockTransport(handle))
    prompt = STYLE_PREFIX + "desk stretch"
    assert stock.generate(prompt, (1080, 1920)) == b"/1"
    assert stock.generate(prompt, (1080, 1920)) == b"/2"
    with pytest.raises(ImageError, match="no unused"):
        stock.generate(prompt, (1080, 1920))


def test_stock_without_key(monkeypatch):
    monkeypatch.delenv("PEXELS_API_KEY")
    with pytest.raises(ImageError, match="PEXELS_API_KEY"):
        StockBackend().generate("p", (1080, 1920))
