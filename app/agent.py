"""CLI: python -m app.agent --topic "..." --mode demo, or --resume THREAD_ID"""

import argparse
import json
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from app.agents.agent import (
    agent_nodes,
    budget_for,
    build_agent,
    gpu_seconds,
    run_config,
    scene_report,
)
from app.agents.graph import VideoTools
from app.core.checkpoint import CheckpointError, open_checkpointer
from app.core.llm import LLMClient, LLMError
from app.core.state import Budget, ReelState
from app.tools.clips import make_nodes_backends
from app.tools.images import ImageError
from app.tools.transcribe import WhisperTranscriber
from app.tools.tts import KokoroTTS


def ask(prompt: str, choices: tuple[str, ...] | None = None) -> str:
    while True:
        answer = input(prompt).strip()
        if choices is None:
            if answer:
                return answer
        else:
            matches = [c for c in choices if answer and c.startswith(answer.lower())]
            if len(matches) == 1:
                return matches[0]
            print(f"please type one of: {', '.join(choices)}")


def ask_gate(payload: dict) -> dict:
    if payload["gate"] == "script":
        print("\n=== Gate 1: script ===")
        print(json.dumps(payload["script"], indent=2, ensure_ascii=False))
    else:
        print("\n=== Gate 2: preview ===")
        print(f"video: {payload['video']}")
        print(f"QA problems: {'; '.join(payload['problems']) or 'none'}")
    if ask("approve or reject? ", ("approve", "reject")) == "approve":
        return {"approve": True}
    answer = {"approve": False}
    if payload["gate"] == "preview":
        answer["target"] = ask("redo the script or the images? ", ("script", "images"))
        if answer["target"] == "images":
            print('tip: "scene 2: person stretching wrists" redoes one scene only')
    answer["feedback"] = ask("what should change? ")
    return answer


def report(state: ReelState, llm: LLMClient) -> None:
    for line in state.run_log:
        print(line, file=sys.stderr)
    for key in ("video", "post"):
        if state.assets.get(key):
            print(f"{key}: {state.assets[key]}", file=sys.stderr)
    if state.mode == "full":
        for row in scene_report(state):
            note = "; ".join(n for n in (row["image_note"], row["motion_note"]) if n)
            print(
                f"scene {row['scene']}: image {row['image_source']}, motion {row['motion']}"
                + (f" ({note})" if note else ""),
                file=sys.stderr,
            )
        print(f"gpu seconds: {gpu_seconds(state)}", file=sys.stderr)
    if state.failure:
        print(f"reason: {state.failure}", file=sys.stderr)
    usage = llm.usage
    print(
        f"status={state.status} steps={state.steps} retries={state.retries} "
        f"seconds={state.seconds:.1f} unchecked_images={state.assets.get('unchecked', 0)} "
        f"api_calls={usage.api_calls} tokens_in={usage.input_tokens} "
        f"tokens_out={usage.output_tokens}",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None, make_nodes=agent_nodes) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.agent")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--topic")
    start.add_argument("--resume", metavar="THREAD_ID")
    parser.add_argument("--goal", default="")
    parser.add_argument("--mode", choices=["demo", "full"], default="demo")
    parser.add_argument("--images", choices=["stock", "mock"], default="stock")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)  # full mode: 3600, demo: 900
    args = parser.parse_args(argv)
    if args.topic is not None and not args.topic.strip():
        parser.error("--topic must not be empty")

    load_dotenv(".env")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    thread_id = args.resume or uuid.uuid4().hex[:12]
    try:
        with open_checkpointer() as saver:
            saved = saver.get_tuple({"configurable": {"thread_id": thread_id}})
            if args.resume:
                if saved is None:
                    print(f"no saved run with thread id {thread_id}", file=sys.stderr)
                    return 1
                values = saved.checkpoint["channel_values"]
                # A run killed before its first node holds only the raw input.
                first = values.get("__start__", values)
                if not isinstance(first, ReelState):
                    first = ReelState.model_validate(first)
                budget, backend = first.budget, first.image_backend
                payload = None
            else:
                base = budget_for(args.mode)
                budget = Budget(
                    max_steps=args.max_steps or base.max_steps,
                    max_retries=base.max_retries if args.max_retries is None else args.max_retries,
                    max_seconds=args.max_seconds or base.max_seconds,
                )
                backend = "kaggle" if args.mode == "full" else args.images
                payload = ReelState(
                    topic=args.topic.strip(),
                    goal=args.goal,
                    budget=budget,
                    run_id=thread_id,
                    mode=args.mode,
                    image_backend=backend,
                )
            llm = LLMClient()
            video = VideoTools(KokoroTTS(), WhisperTranscriber())
            images, clips = make_nodes_backends(backend, thread_id)
            nodes = make_nodes(llm, images, video, Path("outputs"), clips)
            graph = build_agent(nodes, saver)
            config = run_config(thread_id, budget.max_steps)
            print(f"thread id: {thread_id}", file=sys.stderr)
            return drive(graph, config, payload, llm, thread_id)
    except (CheckpointError, LLMError, ImageError) as exc:
        print(exc, file=sys.stderr)
        return 1


def drive(graph, config: dict, payload, llm: LLMClient, thread_id: str) -> int:
    resume_hint = f"saved. Continue with: python -m app.agent --resume {thread_id}"
    try:
        snapshot = graph.get_state(config)
        # Run unless the saved run is already waiting at a gate or finished.
        if payload is not None or (snapshot.next and not snapshot.interrupts):
            graph.invoke(payload, config)
            snapshot = graph.get_state(config)
        while snapshot.interrupts:
            answer = ask_gate(snapshot.interrupts[0].value)
            graph.invoke(Command(resume=answer), config)
            snapshot = graph.get_state(config)
    except (KeyboardInterrupt, EOFError):
        print(f"\n{resume_hint}", file=sys.stderr)
        return 130
    state = ReelState.model_validate(snapshot.values)
    report(state, llm)
    return 0 if state.status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
