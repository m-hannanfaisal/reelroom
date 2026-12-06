"""Agent tests. Model answers come only from a seeded disk cache: there is no API key."""

import httpx
import numpy as np
import pytest
from test_video import SCRIPT, FakeTTS, FakeWhisper

from app import agent as cli
from app.agents import idea as idea_node
from app.agents.agent import agent_nodes, build_agent, run_config
from app.agents.final_qa import make_final_qa
from app.agents.graph import VideoTools
from app.agents.scriptwriter import full_prompt
from app.agents.visual_critic import Critique, build_prompt, downscale, retry_prompt
from app.core import cache
from app.core.checkpoint import CheckpointError, open_checkpointer
from app.core.llm import LLMClient
from app.core.state import Budget, Idea, ReelState
from app.tools.images import STYLE_PREFIX, MockBackend

IDEA = Idea(angle="three fixes", hook="Stiff?")
REVISED = SCRIPT.model_copy(update={"cta": "See you."})


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REELROOM_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("LLM_PROVIDER", "LLM_MODEL", "REELROOM_CACHE", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "CHECKPOINTER", "CHECKPOINT_PATH"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)

    def no_network(self, request):
        raise AssertionError("test tried to reach the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)


def seed(prompt, answer, image=None):
    llm = LLMClient()
    path = llm.cache_path(prompt, type(answer), image)
    cache.write(path, {"model": llm.model, "text": answer.model_dump_json()})


def seed_script(topic="t", feedback="", script=SCRIPT):
    """Seed the idea and one script answer (the first one, or the rewrite after feedback)."""
    seed(idea_node.build_prompt(topic, ""), IDEA)
    state = ReelState(topic=topic, idea=IDEA, feedback=feedback, script=SCRIPT if feedback else None)
    seed(full_prompt(state), script)


def seed_critic(tmp_path, score=8, wanted=None):
    """One verdict for the mock image, for every scene of SCRIPT."""
    picture = tmp_path / "mock.png"
    picture.write_bytes(MockBackend().generate("", (1080, 1920)))
    verdict = Critique(score=score, issues=[], better_prompt="b", better_keywords=["k"])
    for scene in SCRIPT.scenes:
        seed(build_prompt(scene, wanted), verdict, downscale(picture))


class NumpyWhisper(FakeWhisper):
    """Like the real model, which reports timestamps as numpy numbers."""

    def words(self, path):
        return [
            type(w)(w.text, np.float64(w.start), np.float64(w.end)) for w in super().words(path)
        ]


class Harness:
    """The real graph, with the slow video nodes replaced by quick fakes."""

    def __init__(self, tmp_path, lufs=(-14,), clock=None, **budget):
        self.calls = []
        self.lufs = list(lufs)
        self.out = tmp_path / "out"
        self.clock = clock
        self.budget = Budget(**{"max_steps": 40, "max_retries": 3, "max_seconds": 900, **budget})
        self.config = run_config("run1", self.budget.max_steps)

    def nodes(self):
        llm = LLMClient()
        video = VideoTools(FakeTTS(), NumpyWhisper())
        nodes = agent_nodes(llm, MockBackend(), video, self.out)

        def editor(state):
            return {"assets": {**state.assets, "video": "reel.mp4"}, "status": "edited"}

        def final_qa(state):
            lufs = self.lufs.pop(0) if len(self.lufs) > 1 else self.lufs[0]
            report = {"seconds": 36, "lufs": lufs, "problems": [], "fixable": lufs != -14}
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr("app.agents.final_qa.inspect_video", lambda *a, **k: report)
                state = state.model_copy(update={"assets": {**state.assets, "video": "reel.mp4",
                    "captions": {"times": []}, "audio": {"slots": [1]}}})  # fmt: skip
                return make_final_qa()(state)

        nodes.update(editor=editor, final_qa=final_qa)

        def counted(name, node):
            def run(state):
                self.calls.append(name)
                return node(state)

            return run

        return {name: counted(name, node) for name, node in nodes.items()}

    def drive(self, *answers, topic="t"):
        """Start or continue the run with a fresh graph and database connection each call."""
        from langgraph.types import Command

        with open_checkpointer() as saver:
            extra = {"clock": self.clock} if self.clock else {}
            graph = build_agent(self.nodes(), saver, **extra)
            if not graph.get_state(self.config).values:
                first = ReelState(topic=topic, budget=self.budget, run_id="run1")
                graph.invoke(first, self.config)
            for answer in answers:
                assert graph.get_state(self.config).interrupts, "not waiting at a gate"
                graph.invoke(Command(resume=answer), self.config)
            snapshot = graph.get_state(self.config)
        gate = snapshot.interrupts[0].value["gate"] if snapshot.interrupts else None
        return ReelState.model_validate(snapshot.values), gate


APPROVE = {"approve": True}


def reject(feedback="try again", target="script"):
    return {"approve": False, "feedback": feedback, "target": target}


@pytest.fixture
def ready(tmp_path):
    seed_script()
    seed_critic(tmp_path)


def test_approve_both_gates(tmp_path, ready):
    run = Harness(tmp_path)
    state, gate = run.drive()
    assert gate == "script" and "images" not in run.calls
    state, gate = run.drive(APPROVE)
    assert gate == "preview"
    state, gate = run.drive(APPROVE)
    assert (gate, state.status, state.failure) == (None, "done", "")
    post = (tmp_path / "out").glob("*/post.txt")
    assert "#a" in next(post).read_text(encoding="utf-8")


def test_resume_does_not_repeat_finished_nodes(tmp_path, ready):
    run = Harness(tmp_path)
    run.drive()
    run.calls.clear()
    _, gate = run.drive(APPROVE)  # new graph and connection, as after a restart
    assert gate == "preview"
    assert not {"idea", "scriptwriter"} & set(run.calls)
    run.calls.clear()
    state, _ = run.drive(APPROVE)
    assert run.calls == ["approve_preview", "finish"] and state.status == "done"


def test_gate_1_reject_rewrites_the_script(tmp_path, ready):
    seed_script(feedback="shorter", script=REVISED)
    run = Harness(tmp_path)
    run.drive()
    state, gate = run.drive(reject("shorter"))
    assert gate == "script" and state.script.cta == "See you." and state.retries == 1
    assert run.calls.count("scriptwriter") == 2 and "images" not in run.calls


def test_gate_2_script_reject_goes_back_through_gate_1(tmp_path, ready):
    seed_script(feedback="new angle", script=REVISED)
    run = Harness(tmp_path)
    run.drive(APPROVE)
    state, gate = run.drive(reject("new angle"))
    assert gate == "script" and not {"images", "audio", "video"} & set(state.assets)
    state, gate = run.drive(APPROVE)
    assert gate == "preview" and run.calls.count("voice") == 2


def test_gate_2_image_reject_redoes_one_scene_and_keeps_the_voice(tmp_path, ready):
    seed_critic(tmp_path, wanted="wrists")
    run = Harness(tmp_path)
    before, _ = run.drive(APPROVE)
    run.calls.clear()
    state, gate = run.drive(reject("scene 2: wrists", "images"))
    assert gate == "preview"
    assert run.calls == ["approve_preview", "images", "visual_critic", "editor", "final_qa",
                         "approve_preview"]  # fmt: skip
    old, new = before.assets["images"], state.assets["images"]
    assert new[1]["prompt"] == STYLE_PREFIX + "wrists" and new[1]["path"] != old[1]["path"]
    assert [new[i] for i in (0, 2, 3)] == [old[i] for i in (0, 2, 3)]


def test_retry_budget(tmp_path, ready):
    run = Harness(tmp_path, max_retries=0)
    run.drive()
    state, gate = run.drive(reject())
    assert (gate, state.status) == (None, "stopped")
    assert "retry budget" in state.failure and state.script


def test_step_budget(tmp_path, ready):
    run = Harness(tmp_path, max_steps=2)
    state, gate = run.drive()
    assert (gate, state.status) == (None, "stopped")
    assert "step budget" in state.failure and run.calls == ["idea", "scriptwriter"]


def test_time_budget(tmp_path, ready):
    ticks = iter(range(0, 1000, 10))  # every node appears to take 10 s
    run = Harness(tmp_path, clock=lambda: next(ticks), max_seconds=15)
    state, gate = run.drive()
    assert (gate, state.status) == (None, "stopped")
    assert "time budget" in state.failure and state.script


def test_node_failure_ends_with_a_reason(tmp_path):
    state, gate = Harness(tmp_path).drive(topic="nothing cached")
    assert (gate, state.status) == (None, "failed") and "idea:" in state.failure


def test_final_qa_sends_back_to_the_editor_once_per_run(tmp_path, ready):
    run = Harness(tmp_path, lufs=(-20,))  # never gets better
    _, gate = run.drive(APPROVE)
    assert gate == "preview" and run.calls.count("editor") == 2
    run.calls.clear()
    seed_critic(tmp_path, wanted="v blue")
    run.drive(reject("blue", "images"))
    assert run.calls.count("editor") == 1  # a gate redo does not reset the cap


def test_critic_retries_each_image_twice(tmp_path):
    seed_script()
    seed_critic(tmp_path, score=3)
    state, _ = Harness(tmp_path).drive(APPROVE)
    assert sum(": score 3," in line for line in state.run_log) == 4 * 3
    assert not any(item["accepted"] for item in state.assets["images"])


def test_stock_retry_searches_keywords_never_better_prompt():
    class Stock:
        name = "stock"

    scene = SCRIPT.scenes[0].model_copy(update={"keywords": ["desk", "neck"]})
    verdict = Critique(score=2, issues=[], better_prompt="a very long description",
                       better_keywords=["wrist", "stretch"])  # fmt: skip
    assert retry_prompt(verdict, scene, {}, Stock()) == STYLE_PREFIX + "wrist stretch"
    empty = verdict.model_copy(update={"better_keywords": []})
    assert retry_prompt(empty, scene, {}, Stock()) == STYLE_PREFIX + "desk neck"
    assert retry_prompt(empty, scene, {"wanted": "x"}, Stock()) is None
    assert retry_prompt(verdict, scene, {}, MockBackend()).endswith("a very long description")


def test_other_checkpointers_are_refused(monkeypatch):
    monkeypatch.setenv("CHECKPOINTER", "redis")
    with pytest.raises(CheckpointError, match="sqlite or postgres"), open_checkpointer():
        pass


def test_cli_gates_interrupt_and_resume(tmp_path, ready, monkeypatch, capsys):
    """Real FFmpeg here: quit at gate 1, resume by thread id, finish."""
    seed(idea_node.build_prompt("t", ""), IDEA)
    monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(EOFError()))
    assert cli.main(["--topic", "t", "--images", "mock"], make_nodes=fake_speech) == 130
    thread_id = capsys.readouterr().err.split("thread id: ")[1].split()[0]
    answers = iter(["a", "reject", "images", "scene 9: nothing", "a"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    code = cli.main(["--resume", thread_id], make_nodes=fake_speech)
    out, err = capsys.readouterr()
    assert "Gate 2" in out and "there is no scene 9" in err
    assert code == 0 and "status=done" in err and "api_calls=0" in err
    assert list((tmp_path / "outputs").glob("*/reel.mp4"))
    assert cli.main(["--resume", "unknown"], make_nodes=fake_speech) == 1


def fake_speech(llm, images, video, out_dir, clips=None):
    nodes = agent_nodes(llm, images, VideoTools(FakeTTS(), FakeWhisper()), out_dir)
    nodes["final_qa"] = make_final_qa(low=1, high=60)  # the fixture reel is about 3 s
    return nodes

