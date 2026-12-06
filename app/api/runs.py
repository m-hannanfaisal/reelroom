"""Runs: start, watch and answer the agent's gates. Shared by the REST API and the UI."""

import logging
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

from langgraph.types import Command

from app.agents.agent import (
    AGENT_BUDGET,
    FULL_BUDGET,
    NODE_NAMES,
    REVISE_TARGETS,
    agent_nodes,
    build_agent,
    gpu_seconds,
    run_config,
    scene_report,
)
from app.agents.graph import VideoTools
from app.api.settings import Settings
from app.core.llm import LLMClient
from app.core.state import ReelState
from app.tools.clips import make_nodes_backends
from app.tools.transcribe import WhisperTranscriber
from app.tools.tts import KokoroTTS

log = logging.getLogger("reelroom")
LOG_LINES = 50


class RunError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def default_nodes_factory(settings: Settings) -> Callable[[str, str], dict]:
    """Nodes for one run. The models are shared, so they load once for the whole server."""
    llm = LLMClient()
    video = VideoTools(KokoroTTS(), WhisperTranscriber())

    def factory(backend: str, run_id: str) -> dict:
        images, clips = make_nodes_backends(backend, run_id)
        return agent_nodes(llm, images, video, settings.outputs_dir, clips)

    return factory


class RunManager:
    def __init__(self, settings: Settings, saver, nodes_factory: Callable[[str, str], dict]):
        self.settings, self.saver, self.nodes_factory = settings, saver, nodes_factory
        self.active: set[str] = set()
        self.errors: dict[str, str] = {}
        self._mutex = threading.Lock()
        self._one_run_at_a_time = threading.Lock()  # a CPU Space cannot render two reels at once
        noop = {name: (lambda state: {}) for name in NODE_NAMES}
        self._reader = build_agent(noop, saver)  # only reads checkpoints

    # Reading

    def _snapshot(self, thread_id: str):
        if len(thread_id) > 64 or not thread_id.isalnum():
            raise RunError(404, "no such run")
        snapshot = self._reader.get_state(run_config(thread_id, AGENT_BUDGET.max_steps))
        if not snapshot.values:
            raise RunError(404, "no such run")
        return snapshot

    def gate(self, snapshot) -> str | None:
        return snapshot.interrupts[0].value["gate"] if snapshot.interrupts else None

    def state_name(self, thread_id: str, snapshot, state: ReelState) -> str:
        if thread_id in self.active:
            return "running"
        if gate := self.gate(snapshot):
            return f"waiting_{gate}"
        if thread_id in self.errors:
            return "failed"
        if state.status in ("done", "stopped", "failed"):
            return state.status
        return "paused" if snapshot.next else "failed"

    def video_path(self, thread_id: str) -> Path | None:
        state = ReelState.model_validate(self._snapshot(thread_id).values)
        raw = state.assets.get("video")
        if not raw:
            return None
        path, root = Path(raw).resolve(), self.settings.outputs_dir.resolve()
        return path if path.is_relative_to(root) and path.is_file() else None

    def view(self, thread_id: str) -> dict:
        snapshot = self._snapshot(thread_id)
        state = ReelState.model_validate(snapshot.values)
        name = self.state_name(thread_id, snapshot, state)
        video = self.video_path(thread_id)
        failure = state.failure or self.errors.get(thread_id, "")
        credits = [i["credit"] for i in state.assets.get("images", []) if i.get("credit")]
        return {
            "mode": state.mode,
            "scenes": scene_report(state),
            "thread_id": thread_id,
            "state": name,
            "status": state.status,
            "step": snapshot.next[0] if snapshot.next else "finished",
            "topic": state.topic,
            "script": state.script.model_dump() if state.script else None,
            "preview": f"/runs/{thread_id}/video" if video else None,
            "preview_path": str(video.relative_to(self.settings.outputs_dir.resolve()))
            if video
            else None,
            "video_file": str(video) if video else None,
            "qa_problems": state.assets.get("qa", {}).get("problems", []),
            "credits": credits,
            "summary": {
                "steps": state.steps,
                "retries": state.retries,
                "seconds": round(state.seconds, 1),
                "image_backend": state.image_backend,
                "gpu_seconds": gpu_seconds(state),
                "unchecked_images": state.assets.get("unchecked", 0),
                "max_steps": state.budget.max_steps,
                "max_retries": state.budget.max_retries,
                "max_seconds": state.budget.max_seconds,
            },
            "failure": failure,
            "log": state.run_log[-LOG_LINES:],
        }

    # Acting. Each action returns a job; run it in the background.

    def _job(self, thread_id: str, payload, max_steps: int) -> Callable[[], None]:
        def job() -> None:
            try:
                with self._one_run_at_a_time:
                    nodes = self.nodes_factory(self._backend_of(thread_id, payload), thread_id)
                    graph = build_agent(nodes, self.saver)
                    graph.invoke(payload, run_config(thread_id, max_steps))
            except Exception as exc:  # the run is reported as failed; the details stay in the log
                log.exception("run %s crashed", thread_id)
                self.errors[thread_id] = f"internal error ({type(exc).__name__})"
            finally:
                with self._mutex:
                    self.active.discard(thread_id)

        return job

    def _backend_of(self, thread_id: str, payload) -> str:
        if isinstance(payload, ReelState):
            return payload.image_backend
        return ReelState.model_validate(self._snapshot(thread_id).values).image_backend

    def _claim(self, thread_id: str) -> None:
        with self._mutex:
            if thread_id in self.active:
                raise RunError(409, "this run is busy")
            self.active.add(thread_id)
            self.errors.pop(thread_id, None)

    def start(
        self, topic: str, goal: str = "", mode: str = "demo"
    ) -> tuple[str, Callable[[], None]]:
        topic = topic.strip()
        if not topic:
            raise RunError(422, "the topic is empty")
        if len(topic) > self.settings.max_topic_chars:
            raise RunError(422, f"the topic is longer than {self.settings.max_topic_chars} characters")
        if mode not in ("demo", "full"):
            raise RunError(422, "mode must be demo or full")
        if self.settings.image_backend not in ("stock", "mock"):
            raise RunError(500, "the server's image backend setting is not valid")
        budget = FULL_BUDGET if mode == "full" else AGENT_BUDGET
        thread_id = uuid.uuid4().hex[:12]
        state = ReelState(
            topic=topic,
            goal=goal.strip(),
            budget=budget,
            run_id=thread_id,
            mode=mode,
            image_backend="kaggle" if mode == "full" else self.settings.image_backend,
        )
        self._claim(thread_id)
        return thread_id, self._job(thread_id, state, budget.max_steps)

    def _answer(self, thread_id: str, answer: dict, need_gate: bool = True):
        snapshot = self._snapshot(thread_id)
        if not self.gate(snapshot):
            raise RunError(409, "this run is not waiting for an answer")
        state = ReelState.model_validate(snapshot.values)
        self._claim(thread_id)
        return self._job(thread_id, Command(resume=answer), state.budget.max_steps)

    def approve(self, thread_id: str) -> Callable[[], None]:
        return self._answer(thread_id, {"approve": True})

    def reject(self, thread_id: str, feedback: str, target: str | None = None):
        snapshot = self._snapshot(thread_id)
        answer = {"approve": False, "feedback": feedback.strip()}
        if self.gate(snapshot) == "preview":
            answer["target"] = target or "images"
            if answer["target"] not in REVISE_TARGETS:
                raise RunError(422, f"target must be one of {', '.join(REVISE_TARGETS)}")
        return self._answer(thread_id, answer)

    def resume(self, thread_id: str) -> Callable[[], None]:
        snapshot = self._snapshot(thread_id)
        state = ReelState.model_validate(snapshot.values)
        if self.state_name(thread_id, snapshot, state) != "paused":
            raise RunError(409, "only a paused run can be resumed")
        self._claim(thread_id)
        return self._job(thread_id, None, state.budget.max_steps)

    @staticmethod
    def launch(job: Callable[[], None]) -> None:
        """Run a job in its own thread (the UI has no FastAPI background tasks)."""
        threading.Thread(target=job, daemon=True).start()
