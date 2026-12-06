"""The Gradio UI. It talks to the same RunManager as the REST API."""

import re
from collections.abc import Callable

import gradio as gr

from app.api.runs import RunError, RunManager

PIXABAY = "https://pixabay.com/"
MARKDOWN_CHARS = re.compile(r"([\\`*_{}\[\]()#+!|<>~-])")

STATE_TEXT = {
    "running": "Running. The step in progress: **{step}**.",
    "waiting_script": "Waiting for you: review the script below (gate 1).",
    "waiting_preview": "Waiting for you: watch the preview below (gate 2).",
    "done": "Done. Your reel is ready.",
    "paused": "This run was interrupted (for example by a restart). Press Resume.",
}


def escape(text: str) -> str:
    return MARKDOWN_CHARS.sub(r"\\\1", text)


def status_text(view: dict) -> str:
    state = view["state"]
    if state == "stopped":
        return (
            f"**Stopped: a limit was reached.** {escape(view['failure'])}. "
            "What was made so far is shown below."
        )
    if state == "failed":
        return f"**The run failed.** {escape(view['failure'] or 'Unknown error')}"
    return STATE_TEXT[state].format(step=view["step"])


def script_text(script: dict | None) -> str:
    if not script:
        return ""
    lines = [f"**Hook:** {escape(script['hook'])}", ""]
    for number, scene in enumerate(script["scenes"], 1):
        lines += [f"{number}. {escape(scene['narration'])}"]
    lines += ["", f"**Call to action:** {escape(script['cta'])}"]
    lines += [f"**Caption:** {escape(script['caption'])}", " ".join(map(escape, script["hashtags"]))]
    return "\n".join(lines)


def summary_text(view: dict) -> str:
    s = view["summary"]
    lines = [
        f"- Steps: {s['steps']} of {s['max_steps']}",
        f"- Retries (rejections): {s['retries']} of {s['max_retries']}",
        f"- Seconds working: {s['seconds']} of {s['max_seconds']:g}",
        f"- Images from: {s['image_backend'] or 'not chosen yet'}",
    ]
    if view.get("mode") == "full":
        lines.append(f"- GPU seconds used: {s['gpu_seconds']}")
        for row in view["scenes"]:
            note = escape("; ".join(n for n in (row["image_note"], row["motion_note"]) if n))
            lines.append(
                f"  - Scene {row['scene']}: image from {row['image_source']}, "
                f"motion {row['motion']}" + (f" ({note})" if note else "")
            )
    if s["unchecked_images"]:
        lines.append(f"- Images not checked by the critic: {s['unchecked_images']}")
    if view["qa_problems"]:
        lines.append(f"- Final check found: {escape('; '.join(view['qa_problems']))}")
    pixabay = [c for c in view["credits"] if c["source"] == "Pixabay"]
    if pixabay:
        lines += ["", "**Photos from Pixabay**"]
        for credit in pixabay:
            author = escape(credit["author"])
            url = credit["page_url"]
            # Only a link to Pixabay itself is shown as a link.
            lines.append(f"- [{author}]({url})" if url.startswith(PIXABAY) else f"- {author}")
    return "\n".join(lines)


def render(view: dict | None, message: str = "") -> dict:
    """What every panel should show for a run (None: no run yet)."""
    if view is None:
        return {"status": message, "script": "", "script_open": False, "video": None,
                "preview_open": False, "summary": "", "run_id": "", "resume_open": False}  # fmt: skip
    return {
        "status": message or status_text(view),
        "script": script_text(view["script"]),
        "script_open": view["state"] == "waiting_script",
        "video": view["video_file"],
        "preview_open": view["state"] == "waiting_preview",
        "summary": summary_text(view),
        "run_id": view["thread_id"],
        "resume_open": view["state"] == "paused",
    }


def build_ui(get_manager: Callable[[], RunManager]) -> gr.Blocks:
    def watch(thread_id: str, last_video: str | None):
        """Refresh every panel. The video is only reset when it changes, so it keeps playing."""
        try:
            view = get_manager().view(thread_id) if thread_id else None
            shown = render(view)
        except RunError as exc:
            shown = render(None, exc.message)
        video = shown["video"] if shown["video"] != last_video else gr.skip()
        return (
            shown["status"], shown["run_id"], gr.update(visible=shown["script_open"]),
            shown["script"], gr.update(visible=shown["preview_open"]), video,
            shown["summary"], gr.update(visible=shown["resume_open"]), shown["video"],
        )  # fmt: skip

    def act(thread_id: str, last_video: str | None, make_job):
        try:
            RunManager.launch(make_job(get_manager()))
        except RunError as exc:
            result = list(watch(thread_id, last_video))
            result[0] = exc.message
            return tuple(result)
        return watch(thread_id, last_video)

    def start(topic: str, goal: str, mode: str, last_video):
        try:
            thread_id, job = get_manager().start(topic, goal, "full" if mode == "Full" else "demo")
        except RunError as exc:
            return render_error(exc.message)
        RunManager.launch(job)
        return watch(thread_id, None)

    def render_error(message: str):
        return (message, "", gr.update(visible=False), "", gr.update(visible=False), None, "",
                gr.update(visible=False), None)  # fmt: skip

    with gr.Blocks(title="ReelRoom") as ui:
        gr.Markdown("# ReelRoom\nA topic in, a vertical reel out. Demo: stock photos, no GPU. "
            "Full: AI images and up to 3 AI clips when the GPU worker is on, stock and pan/zoom otherwise.")
        with gr.Row():
            topic = gr.Textbox(label="Topic", placeholder="3 desk stretches for programmers")
            goal = gr.Textbox(label="Goal (optional)", placeholder="grow an audience")
        mode = gr.Radio(["Demo", "Full"], value="Demo", label="Mode")
        with gr.Row():
            start_button = gr.Button("Start", variant="primary")
            run_id = gr.Textbox(label="Run ID (paste one to reopen a run)", interactive=True)
            load_button = gr.Button("Open run")
        status = gr.Markdown()
        resume_button = gr.Button("Resume", visible=False)

        with gr.Group(visible=False) as script_panel:
            gr.Markdown("### Gate 1: review the script")
            script = gr.Markdown()
            script_feedback = gr.Textbox(label="What should change? (for Reject)")
            with gr.Row():
                approve_script = gr.Button("Approve", variant="primary")
                reject_script = gr.Button("Reject with feedback")

        with gr.Group(visible=False) as preview_panel:
            gr.Markdown("### Gate 2: watch the preview")
            video = gr.Video(label="Preview")
            target = gr.Radio(["images", "script"], value="images", label="If rejecting, redo")
            preview_feedback = gr.Textbox(
                label="What should change?",
                info='To redo one picture, start with its number: "scene 2: person typing"',
            )
            with gr.Row():
                approve_preview = gr.Button("Approve", variant="primary")
                reject_preview = gr.Button("Reject with feedback")

        gr.Markdown("### Run summary")
        summary = gr.Markdown()
        last_video = gr.State(None)
        timer = gr.Timer(3)

        panels = [status, run_id, script_panel, script, preview_panel, video, summary,
                  resume_button, last_video]  # fmt: skip
        watch_inputs = [run_id, last_video]

        start_button.click(start, [topic, goal, mode, last_video], panels)
        load_button.click(watch, watch_inputs, panels)
        timer.tick(watch, watch_inputs, panels)
        resume_button.click(
            lambda tid, lv: act(tid, lv, lambda m: m.resume(tid)), watch_inputs, panels
        )
        approve_script.click(
            lambda tid, lv: act(tid, lv, lambda m: m.approve(tid)), watch_inputs, panels
        )
        approve_preview.click(
            lambda tid, lv: act(tid, lv, lambda m: m.approve(tid)), watch_inputs, panels
        )
        reject_script.click(
            lambda tid, lv, fb: act(tid, lv, lambda m: m.reject(tid, fb or "no reason given")),
            [*watch_inputs, script_feedback],
            panels,
        )
        reject_preview.click(
            lambda tid, lv, fb, tg: act(
                tid, lv, lambda m: m.reject(tid, fb or "no reason given", tg)
            ),
            [*watch_inputs, preview_feedback, target],
            panels,
        )
    return ui
