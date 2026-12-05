"""CLI: python -m app.run --topic "..." --mode demo"""

import argparse
import sys
import time

from dotenv import load_dotenv

from app.agents.graph import VideoTools, run_pipeline
from app.core.llm import LLMClient, LLMError
from app.core.state import Budget, ReelState
from app.tools.images import BACKENDS, ImageError
from app.tools.transcribe import WhisperTranscriber
from app.tools.tts import KokoroTTS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.run")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--goal", default="")
    # kaggle is a stub, so it is not offered here yet
    parser.add_argument("--images", choices=["none", "stock", "mock"])
    # full mode arrives with the GPU worker (Part 6)
    parser.add_argument("--mode", choices=["demo"], help="make the whole video")
    args = parser.parse_args(argv)
    if not args.topic.strip():
        parser.error("--topic must not be empty")

    load_dotenv(".env")
    sys.stdout.reconfigure(encoding="utf-8")
    budget = Budget()
    try:
        llm = LLMClient(max_retries=budget.max_retries)
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1

    started = time.monotonic()
    name = args.images or ("stock" if args.mode else "none")
    if args.mode and name == "none":
        parser.error("--mode needs images")
    try:
        images = None if name == "none" else BACKENDS[name]()
    except ImageError as exc:  # a bad STOCK_PROVIDER
        print(exc, file=sys.stderr)
        return 1
    video = VideoTools(KokoroTTS(), WhisperTranscriber()) if args.mode else None
    state = ReelState(topic=args.topic.strip(), goal=args.goal, budget=budget)
    state = run_pipeline(state, llm, images, video=video)
    if state.script:
        print(state.script.model_dump_json(indent=2))
    for line in state.run_log:
        print(line, file=sys.stderr)
    for item in state.assets.get("images", []):
        print(f"scene {item['scene']}: {item['path']} score={item['score']}", file=sys.stderr)
        if credit := item.get("credit"):
            print(f"  photo by {credit['author']}: {credit['page_url']}", file=sys.stderr)
    if state.assets.get("video"):
        print(f"video: {state.assets['video']}", file=sys.stderr)
    usage = llm.usage
    unchecked = state.assets.get("unchecked", 0)
    print(
        f"status={state.status} unchecked_images={unchecked} api_calls={usage.api_calls} cache_hits={usage.cache_hits} "
        f"tokens_in={usage.input_tokens} tokens_out={usage.output_tokens} "
        f"seconds={time.monotonic() - started:.1f}",
        file=sys.stderr,
    )
    return 0 if state.status in ("scripted", "illustrated", "done") else 1


if __name__ == "__main__":
    sys.exit(main())
