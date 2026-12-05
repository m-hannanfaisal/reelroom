"""Final QA node (no LLM): length, black frames, caption sync and loudness."""

from pathlib import Path

from app.core.state import MAX_SECONDS, MIN_SECONDS, ReelState
from app.tools import ffmpeg

LOUDNESS_TOLERANCE = 2.0


def check_length(info: dict, low: float, high: float) -> list[str]:
    problems = []
    if not low <= info["seconds"] <= high:
        problems.append(f"length {info['seconds']:.1f} s is outside {low}-{high} s")
    if info["size"] != (ffmpeg.WIDTH, ffmpeg.HEIGHT):
        problems.append(f"size is {info['size'][0]}x{info['size'][1]}")
    if not info["audio"]:
        problems.append("no audio stream")
    return problems


def check_black(spans: list[tuple[float, float]]) -> list[str]:
    return [f"black frames from {start} to {end} s" for start, end in spans]


def check_captions(times: list, audio_seconds: float, video_seconds: float) -> list[str]:
    problems = []
    if not times:
        problems.append("no captions")
    previous = 0.0
    for start, end in times:
        if start < previous - 0.01 or end <= start or end > audio_seconds + 0.05:
            problems.append(f"caption at {start}-{end} s is out of sync")
            break
        previous = end
    if abs(video_seconds - audio_seconds) > 0.25:
        problems.append(f"video is {video_seconds:.1f} s but the voice is {audio_seconds:.1f} s")
    return problems


def check_loudness(lufs: float | None) -> list[str]:
    if lufs is None:
        return ["loudness could not be measured"]
    if abs(lufs - ffmpeg.LOUDNESS) > LOUDNESS_TOLERANCE:
        return [f"loudness {lufs} LUFS, wanted about {ffmpeg.LOUDNESS}"]
    return []


def inspect_video(
    path: Path,
    times: list,
    audio_seconds: float,
    low: float = MIN_SECONDS,
    high: float = MAX_SECONDS,
    timeout: float = 600,
) -> dict:
    info = ffmpeg.parse_probe(ffmpeg.run(ffmpeg.probe_cmd(path), timeout=timeout))
    black = ffmpeg.parse_black(ffmpeg.run(ffmpeg.blackdetect_cmd(path), timeout=timeout))
    lufs = ffmpeg.parse_loudness(ffmpeg.run(ffmpeg.ebur128_cmd(path), timeout=timeout))
    loudness = check_loudness(lufs)
    other = [
        *check_length(info, low, high),
        *check_black(black),
        *check_captions(times, audio_seconds, info["seconds"]),
    ]
    return {
        "seconds": info["seconds"],
        "lufs": lufs,
        "problems": other + loudness,
        # Only loudness is something another edit can change.
        "fixable": bool(loudness) and lufs is not None,
    }


def make_final_qa(low: float = MIN_SECONDS, high: float = MAX_SECONDS):
    def final_qa(state: ReelState) -> dict:
        try:
            report = inspect_video(
                Path(state.assets["video"]),
                state.assets["captions"]["times"],
                sum(state.assets["audio"]["slots"]),
                low,
                high,
                timeout=state.budget.max_seconds,
            )
        except ffmpeg.FFmpegError as exc:
            return {"status": "qa_failed", "run_log": [*state.run_log, f"final_qa: {exc}"]}
        assets = {**state.assets, "qa": report}
        summary = "; ".join(report["problems"]) or "passed"
        entry = f"final_qa: {report['seconds']:.1f} s, {report['lufs']} LUFS: {summary}"
        log = [*state.run_log, entry]
        if report["fixable"] and not state.assets.get("qa_retried"):  # one send-back per run
            assets["gain_db"] = ffmpeg.LOUDNESS - report["lufs"]
            assets["qa_retried"] = True
            return {"assets": assets, "status": "qa_retry", "run_log": log}
        status = "qa_failed" if report["problems"] else "done"
        return {"assets": assets, "status": status, "run_log": log}

    return final_qa
