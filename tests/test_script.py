import json
import shutil
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from app.agents.graph import run_pipeline
from app.core.llm import LLMClient, LLMError
from app.core.state import ReelState, Script
from app.run import main

FIXTURES = Path(__file__).parent / "fixtures" / "llm"
TOPIC = "3 desk stretches for programmers"
REASK_TOPIC = "how to keep basil alive indoors"
VALID = {
    "hook": "h",
    "scenes": [{"narration": "n", "on_screen_text": "t", "visual_prompt": "v", "duration_s": 9}]
    * 4,
    "cta": "c",
    "caption": "p",
    "hashtags": ["#a"],
}


def no_network(request):
    raise AssertionError("test tried to reach the network")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    shutil.copytree(FIXTURES, cache)
    monkeypatch.chdir(tmp_path)  # keeps a developer's .env out of the tests
    monkeypatch.setenv("REELROOM_CACHE_DIR", str(cache))
    for name in ("LLM_PROVIDER", "LLM_MODEL", "REELROOM_CACHE", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, r: no_network(r))


def gemini_reply(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        },
    )


def mock_client(monkeypatch, *responses, **kwargs):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    queue = list(responses)
    transport = httpx.MockTransport(lambda request: queue.pop(0))
    return LLMClient(transport=transport, sleep=lambda s: None, **kwargs)


@pytest.mark.parametrize(("topic", "hits"), [(TOPIC, 1), (REASK_TOPIC, 2)])
def test_script_from_cached_fixtures(topic, hits):
    llm = LLMClient()
    state = run_pipeline(ReelState(topic=topic), llm)
    assert state.status == "scripted"
    assert 30 <= state.script.duration_s <= 45
    assert (llm.usage.api_calls, llm.usage.cache_hits) == (0, hits)


def test_second_run_makes_zero_api_calls(monkeypatch):
    first = mock_client(monkeypatch, gemini_reply(VALID))
    assert run_pipeline(ReelState(topic="new topic"), first).status == "scripted"
    assert (first.usage.api_calls, first.usage.input_tokens, first.usage.output_tokens) == (
        1,
        10,
        5,
    )

    second = LLMClient()
    assert run_pipeline(ReelState(topic="new topic"), second).status == "scripted"
    assert (second.usage.api_calls, second.usage.cache_hits) == (0, 1)


@pytest.mark.parametrize("seconds", [7, 12])
def test_rejects_wrong_length(seconds):
    scene = {**VALID["scenes"][0], "duration_s": seconds}
    with pytest.raises(ValidationError, match="30-45"):
        Script.model_validate({**VALID, "scenes": [scene] * 4})


@pytest.mark.parametrize("tag", ["#a','#b']}", "#a #b", "a"])
def test_rejects_garbled_hashtags(tag):
    with pytest.raises(ValidationError, match="hashtag"):
        Script.model_validate({**VALID, "hashtags": [tag]})


def test_two_invalid_answers_fail_and_are_not_kept(monkeypatch):
    bad = {**VALID, "scenes": VALID["scenes"][:2]}
    llm = mock_client(monkeypatch, gemini_reply(bad), gemini_reply(bad))
    state = run_pipeline(ReelState(topic="bad topic"), llm)
    assert state.status == "failed" and state.script is None
    assert llm.usage.api_calls == 2
    assert len(list(llm.cache_dir.glob("*.json"))) == len(list(FIXTURES.glob("*.json")))


def test_retries_then_succeeds(monkeypatch):
    llm = mock_client(monkeypatch, httpx.Response(429), httpx.Response(503), gemini_reply(VALID))
    assert llm.generate_structured("p", Script)
    assert llm.usage.api_calls == 3


def test_client_error_is_not_retried(monkeypatch):
    llm = mock_client(monkeypatch, httpx.Response(401))
    with pytest.raises(LLMError, match="401"):
        llm.generate("p", Script)
    assert llm.usage.api_calls == 1


def test_groq_switch(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def handle(request):
        assert request.url.host == "api.groq.com"
        message = {"content": json.dumps(VALID)}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    llm = LLMClient("groq", transport=httpx.MockTransport(handle))
    assert llm.generate_structured("p", Script).duration_s == 36


def test_cache_key_covers_prompt_model_and_schema():
    llm = LLMClient()
    keys = {
        llm.cache_path("a", Script),
        llm.cache_path("b", Script),
        llm.cache_path("a", ReelState),
        LLMClient(model="other").cache_path("a", Script),
    }
    assert len(keys) == 4


def test_cli(capsys):
    assert main(["--topic", TOPIC]) == 0
    out, err = capsys.readouterr()
    assert Script.model_validate_json(out)
    assert "api_calls=0" in err
