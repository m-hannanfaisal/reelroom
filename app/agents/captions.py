"""Captions node: word timestamps from the narration to an ASS file."""

from pathlib import Path

from app.agents.images import reel_dir
from app.core.state import ReelState
from app.tools.captions import events, to_ass
from app.tools.transcribe import TranscribeError


def make_captions(transcriber, out_dir: Path):
    def captions(state: ReelState) -> dict:
        audio = state.assets["audio"]
        try:
            words = transcriber.words(Path(audio["narration"]))
            entry = f"captions: {len(words)} words"
        except TranscribeError as exc:
            # A reel without captions beats no reel; final_qa reports it.
            words, entry = [], f"captions: {exc}"
        rows = events(words, sum(audio["slots"]))
        path = reel_dir(out_dir, state) / "captions.ass"
        path.write_text(to_ass(rows), encoding="utf-8")
        # Plain floats only: the checkpoint cannot store numpy numbers.
        times = [[float(start), float(end)] for start, end, _ in rows]
        result = {"path": str(path), "times": times}
        return {
            "assets": {**state.assets, "captions": result},
            "status": "captioned",
            "run_log": [*state.run_log, entry],
        }

    return captions
