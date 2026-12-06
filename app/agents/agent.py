"""The agent: the pipeline nodes with two approval gates and run budgets."""

import time
from collections.abc import Callable
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.captions import make_captions
from app.agents.editor import make_editor
from app.agents.final_qa import make_final_qa
from app.agents.graph import VideoTools
from app.agents.idea import make_idea
from app.agents.images import make_images, reel_dir
from app.agents.scriptwriter import make_scriptwriter
from app.agents.shots import make_clips, make_shot_planner
from app.agents.visual_critic import make_visual_critic
from app.agents.voice import make_voice
from app.core.llm import LLMClient
from app.core.state import Budget, ReelState
from app.tools.clips import ClipBackend
from app.tools.images import ImageBackend

# Dropped when the script is sent back: all of it belongs to the old script.
SCRIPT_ASSETS = (
    "images", "unchecked", "clips", "audio", "captions", "video", "qa", "gain_db",
    "image_feedback",
)  # fmt: skip
REVISE_TARGETS = ("script", "images")
AGENT_BUDGET = Budget(max_steps=40, max_retries=3, max_seconds=900)
# Full mode: three clips can wait 10 minutes each on the GPU worker.
FULL_BUDGET = Budget(max_steps=40, max_retries=3, max_seconds=3600)


def budget_for(mode: str) -> Budget:
    return FULL_BUDGET if mode == "full" else AGENT_BUDGET


def guard(node: Callable[[ReelState], dict], clock: Callable[[], float]):
    """Enforce the step and time budgets around one node.

    A gate pauses by raising inside the node, so time spent waiting for a person is never counted.
    """

    def run(state: ReelState) -> dict:
        budget = state.budget
        remaining = budget.max_seconds - state.seconds
        reason = None
        if state.steps >= budget.max_steps:
            reason = f"step budget of {budget.max_steps} used up"
        elif remaining <= 0:
            reason = f"time budget of {budget.max_seconds:g} s used up"
        if reason:
            return stopped(state.run_log, reason)

        left = budget.model_copy(update={"max_seconds": remaining})
        started = clock()
        update = node(state.model_copy(update={"budget": left}))
        spent = state.seconds + clock() - started
        update.update(steps=state.steps + 1, seconds=spent)
        log = update.get("run_log", state.run_log)
        status = update.get("status", state.status)
        if status == "failed":
            update["failure"] = log[-1] if log else "a node failed"
        elif status not in ("stopped", "done") and spent > budget.max_seconds:
            update.update(stopped(log, f"time budget of {budget.max_seconds:g} s used up"))
        return update

    return run


def stopped(log: list[str], reason: str) -> dict:
    return {"status": "stopped", "failure": reason, "run_log": [*log, f"agent: stopped: {reason}"]}


def rejected(state: ReelState, status: str, entry: str, **extra) -> dict:
    """Count a gate rejection against the retry budget."""
    log = [*state.run_log, entry]
    if state.retries >= state.budget.max_retries:
        return stopped(log, f"retry budget of {state.budget.max_retries} used up")
    return {"status": status, "retries": state.retries + 1, "run_log": log, **extra}


def without_script_assets(assets: dict) -> dict:
    kept = {key: value for key, value in assets.items() if key not in SCRIPT_ASSETS}
    kept["revision"] = assets.get("revision", 0) + 1
    return kept


def approve_script(state: ReelState) -> dict:
    answer = interrupt({"gate": "script", "script": state.script.model_dump()})
    if answer.get("approve"):
        return {"status": "script_approved", "feedback": "",
                "run_log": [*state.run_log, "gate 1: script approved"]}  # fmt: skip
    feedback = str(answer.get("feedback", "")).strip()
    return rejected(
        state,
        "revise_script",
        f"gate 1: script rejected: {feedback}",
        feedback=feedback,
        assets=without_script_assets(state.assets),
    )


def approve_preview(state: ReelState) -> dict:
    answer = interrupt(
        {
            "gate": "preview",
            "video": state.assets.get("video"),
            "problems": state.assets.get("qa", {}).get("problems", []),
        }
    )
    if answer.get("approve"):
        return {"status": "approved", "run_log": [*state.run_log, "gate 2: preview approved"]}
    feedback = str(answer.get("feedback", "")).strip()
    target = answer.get("target")
    if target not in REVISE_TARGETS:
        raise ValueError(f"target must be one of {REVISE_TARGETS}, not {target!r}")
    entry = f"gate 2: {target} rejected: {feedback}"
    if target == "script":
        return rejected(
            state,
            "revise_script",
            entry,
            feedback=feedback,
            assets=without_script_assets(state.assets),
        )
    revision = state.assets.get("revision", 0) + 1
    assets = {**state.assets, "image_feedback": feedback, "revision": revision}
    return rejected(state, "revise_images", entry, assets=assets)


def scene_report(state: ReelState) -> list[dict]:
    """Per scene: which backend made the picture and the motion, and why not the first choice."""
    clips = state.assets.get("clips", {})
    rows = []
    for item in state.assets.get("images", []):
        clip = clips.get(str(item["scene"]), {})
        rows.append(
            {
                "scene": item["scene"],
                "image_source": item.get("source") or state.image_backend,
                "image_note": item.get("fallback_reason", ""),
                "motion": clip.get("source", "pan_zoom"),
                "motion_note": clip.get("reason", ""),
            }
        )
    return rows


def gpu_seconds(state: ReelState) -> float:
    images = sum(i.get("gpu_seconds") or 0.0 for i in state.assets.get("images", []))
    clips = sum(c.get("gpu_seconds") or 0.0 for c in state.assets.get("clips", {}).values())
    return round(images + clips, 1)


def make_finish(out_dir: Path):
    def finish(state: ReelState) -> dict:
        script = state.script
        lines = [script.caption, "", " ".join(script.hashtags)]
        credits = [i["credit"] for i in state.assets.get("images", []) if i.get("credit")]
        if credits:
            lines += ["", "Photos:"]
            lines += [f"{c['author']} ({c['source']}): {c['page_url']}" for c in credits]
        path = reel_dir(out_dir, state) / "post.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {
            "assets": {**state.assets, "post": str(path)},
            "status": "done",
            "run_log": [*state.run_log, f"finish: wrote {path}"],
        }

    return finish


def agent_nodes(
    llm: LLMClient,
    images: ImageBackend,
    video: VideoTools,
    out_dir: Path,
    clip_backend: ClipBackend | None = None,
) -> dict[str, Callable]:
    return {
        "idea": make_idea(llm),
        "scriptwriter": make_scriptwriter(llm),
        "approve_script": approve_script,
        "images": make_images(images, out_dir),
        "visual_critic": make_visual_critic(llm, images, out_dir),
        "shot_planner": make_shot_planner(),
        "clips": make_clips(clip_backend, out_dir) if clip_backend else (lambda state: {}),
        "voice": make_voice(video.tts, out_dir),
        "captions": make_captions(video.transcriber, out_dir),
        "editor": make_editor(out_dir),
        "final_qa": make_final_qa(),
        "approve_preview": approve_preview,
        "finish": make_finish(out_dir),
    }


NODE_NAMES = (
    "idea", "scriptwriter", "approve_script", "images", "visual_critic", "shot_planner", "clips",
    "voice", "captions", "editor", "final_qa", "approve_preview", "finish",
)  # fmt: skip


def route(choose: Callable[[ReelState], str]):
    """Every edge ends the run once a node failed or a budget ran out."""
    return lambda state: END if state.status in ("failed", "stopped") else choose(state)


def build_agent(nodes: dict[str, Callable], checkpointer, clock=time.monotonic):
    graph = StateGraph(ReelState)
    for name, node in nodes.items():
        graph.add_node(name, guard(node, clock))
    graph.add_edge(START, "idea")

    def link(source: str, choose: Callable[[ReelState], str], targets: list[str]) -> None:
        graph.add_conditional_edges(source, route(choose), [*targets, END])

    def then(source: str, target: str) -> None:
        link(source, lambda s: target, [target])

    then("idea", "scriptwriter")
    then("scriptwriter", "approve_script")
    link(
        "approve_script",
        lambda s: "images" if s.status == "script_approved" else "scriptwriter",
        ["images", "scriptwriter"],
    )
    then("images", "visual_critic")
    # After an image-only redo the voice and captions are still good.
    def after_pictures(s: ReelState) -> str:
        return "editor" if "audio" in s.assets else "voice"

    if "shot_planner" in nodes:  # Full mode adds the clip steps; Demo goes straight on
        link(
            "visual_critic",
            lambda s: "shot_planner" if s.mode == "full" else after_pictures(s),
            ["shot_planner", "editor", "voice"],
        )
        then("shot_planner", "clips")
        link("clips", after_pictures, ["editor", "voice"])
    else:
        link("visual_critic", after_pictures, ["editor", "voice"])
    then("voice", "captions")
    then("captions", "editor")
    then("editor", "final_qa")
    link(
        "final_qa",
        lambda s: "editor" if s.status == "qa_retry" else "approve_preview",
        ["editor", "approve_preview"],
    )
    link(
        "approve_preview",
        lambda s: {"approved": "finish", "revise_script": "scriptwriter"}.get(s.status, "images"),
        ["finish", "scriptwriter", "images"],
    )
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


def run_config(thread_id: str, max_steps: int) -> dict:
    # The guard stops first; LangGraph's own limit is only a backstop.
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": max_steps + 10}
