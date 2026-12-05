"""The LangGraph pipeline."""

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from app.agents.images import make_images
from app.agents.scriptwriter import make_scriptwriter
from app.agents.visual_critic import make_visual_critic
from app.core.llm import LLMClient
from app.core.state import ReelState
from app.tools.images import ImageBackend


def build_graph(llm: LLMClient, images: ImageBackend | None = None, out_dir: Path | None = None):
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
    graph.add_edge("visual_critic", END)
    return graph.compile()


def run_pipeline(
    state: ReelState,
    llm: LLMClient,
    images: ImageBackend | None = None,
    out_dir: Path | None = None,
) -> ReelState:
    config = {"recursion_limit": state.budget.max_steps}
    graph = build_graph(llm, images, out_dir)
    return ReelState.model_validate(graph.invoke(state, config))
