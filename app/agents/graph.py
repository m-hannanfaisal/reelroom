"""The LangGraph pipeline."""

from langgraph.graph import END, START, StateGraph

from app.agents.scriptwriter import make_scriptwriter
from app.core.llm import LLMClient
from app.core.state import ReelState


def build_graph(llm: LLMClient):
    graph = StateGraph(ReelState)
    graph.add_node("scriptwriter", make_scriptwriter(llm))
    graph.add_edge(START, "scriptwriter")
    graph.add_edge("scriptwriter", END)
    return graph.compile()


def run_pipeline(state: ReelState, llm: LLMClient) -> ReelState:
    config = {"recursion_limit": state.budget.max_steps}
    return ReelState.model_validate(build_graph(llm).invoke(state, config))
