"""The LangGraph pipeline."""

from dataclasses import dataclass
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from app.agents.captions import make_captions
from app.agents.editor import make_editor
from app.agents.final_qa import make_final_qa
from app.agents.images import make_images
from app.agents.scriptwriter import make_scriptwriter
from app.agents.visual_critic import make_visual_critic
from app.agents.voice import make_voice
from app.core.llm import LLMClient
from app.core.state import ReelState
from app.tools.images import ImageBackend
from app.tools.transcribe import WhisperTranscriber
from app.tools.tts import KokoroTTS


@dataclass
class VideoTools:
    """The speech models, passed in so tests can fake them."""

    tts: KokoroTTS
    transcriber: WhisperTranscriber


def build_graph(
    llm: LLMClient,
    images: ImageBackend | None = None,
    out_dir: Path | None = None,
    video: VideoTools | None = None,
):
    if video and not images:
        raise ValueError("making a video needs an image backend")
    graph = StateGraph(ReelState)
    graph.add_node("scriptwriter", make_scriptwriter(llm))
    graph.add_edge(START, "scriptwriter")
    if images is None:
        graph.add_edge("scriptwriter", END)
        return graph.compile()
    out_dir = out_dir or Path("outputs")
    graph.add_node("images", make_images(images, out_dir))
    graph.add_node("visual_critic", make_visual_critic(llm, images, out_dir))
    graph.add_conditional_edges("scriptwriter", lambda s: "images" if s.script else END)
    graph.add_edge("images", "visual_critic")
    if video is None:
        graph.add_edge("visual_critic", END)
        return graph.compile()
    graph.add_node("voice", make_voice(video.tts, out_dir))
    graph.add_node("captions", make_captions(video.transcriber, out_dir))
    graph.add_node("editor", make_editor(out_dir))
    graph.add_node("final_qa", make_final_qa())
    graph.add_edge("visual_critic", "voice")
    graph.add_conditional_edges("voice", lambda s: END if s.status == "failed" else "captions")
    graph.add_edge("captions", "editor")
    graph.add_conditional_edges("editor", lambda s: END if s.status == "failed" else "final_qa")
    graph.add_conditional_edges("final_qa", lambda s: "editor" if s.status == "qa_retry" else END)
    return graph.compile()


def run_pipeline(
    state: ReelState,
    llm: LLMClient,
    images: ImageBackend | None = None,
    out_dir: Path | None = None,
    video: VideoTools | None = None,
) -> ReelState:
    config = {"recursion_limit": state.budget.max_steps}
    graph = build_graph(llm, images, out_dir, video)
    return ReelState.model_validate(graph.invoke(state, config))
