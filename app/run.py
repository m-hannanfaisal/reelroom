"""CLI: python -m app.run --topic "..." """

import argparse
import sys
import time

from dotenv import load_dotenv

from app.agents.graph import run_pipeline
from app.core.llm import LLMClient, LLMError
from app.core.state import Budget, ReelState


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.run")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--goal", default="")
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
    state = run_pipeline(ReelState(topic=args.topic.strip(), goal=args.goal, budget=budget), llm)
    if state.script:
        print(state.script.model_dump_json(indent=2))
    for line in state.run_log:
        print(line, file=sys.stderr)
    usage = llm.usage
    print(
        f"status={state.status} api_calls={usage.api_calls} cache_hits={usage.cache_hits} "
        f"tokens_in={usage.input_tokens} tokens_out={usage.output_tokens} "
        f"seconds={time.monotonic() - started:.1f}",
        file=sys.stderr,
    )
    return 0 if state.status == "scripted" else 1


if __name__ == "__main__":
    sys.exit(main())
