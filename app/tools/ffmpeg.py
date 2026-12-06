"""FFmpeg commands. Each filter is a small function that returns its text or the command."""

import re
import subprocess
from collections import deque
from pathlib import Path

import imageio_ffmpeg

WIDTH, HEIGHT, FPS = 1080, 1920, 30
FADE = 0.4  # cross-fade seconds
LOUDNESS = -14.0  # LUFS, the usual level for short video
TAIL_LINES = 100


class FFmpegError(Exception):
    pass


def run(args: list[str], cwd: Path | None = None, timeout: float = 600) -> str:
    """Run FFmpeg and return only the last 100 lines of its output."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostats", "-y", *args]
    try:
        done = subprocess.run(
            command,
            check=False,
            cwd=cwd,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"ffmpeg timed out after {timeout:.0f} s") from exc
    tail = "\n".join(deque(done.stdout.splitlines(), maxlen=TAIL_LINES))
    if done.returncode != 0:
        raise FFmpegError(f"ffmpeg exited with {done.returncode}:\n{tail}")
    return tail


# Filters


def ken_burns_filter(seconds: float, zoom_in: bool = True) -> str:
    """Slow zoom on a still. Works at 2x size so the motion does not jitter."""
    frames = round(seconds * FPS)
    step = f"0.12*on/{max(frames - 1, 1)}"
    zoom = f"1+{step}" if zoom_in else f"1.12-{step}"
    big = f"{WIDTH * 2}:{HEIGHT * 2}"
    return (
        f"scale={big}:force_original_aspect_ratio=increase,crop={big},"
        f"zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
        f"d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1,format=yuv420p"
    )


def clip_scene_filter(seconds: float) -> str:
    """Play the clip, then hold its last frame until the scene is `seconds` long."""
    return (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},fps={FPS},"
        f"tpad=stop_mode=clone:stop_duration={seconds:.3f},trim=duration={seconds:.3f},"
        "setpts=PTS-STARTPTS,setsar=1,format=yuv420p"
    )


def xfade_filter(slots: list[float], fade: float = FADE) -> str:
    """Join inputs 0..n-1 into [joined]. Each clip but the last is its slot plus the fade."""
    if len(slots) == 1:
        return "[0:v]null[joined]"
    parts, previous, offset = [], "[0:v]", 0.0
    for index in range(1, len(slots)):
        offset += slots[index - 1]
        label = "[joined]" if index == len(slots) - 1 else f"[x{index}]"
        parts.append(
            f"{previous}[{index}:v]xfade=transition=fade:duration={fade}:"
            f"offset={offset:.3f}{label}"
        )
        previous = label
    return ";".join(parts)


def captions_filter(ass_name: str) -> str:
    """Burn in an ASS file. Takes a bare name (run in its folder): no path escaping."""
    return f"[joined]ass={ass_name}[video]"


def ducked_music_filter(voice: int, music: int) -> str:
    """Lower the music while the voice speaks, then mix the two into [mix]."""
    return (
        f"[{voice}:a]aresample=48000,asplit=2[say][key];"
        f"[{music}:a]aresample=48000,volume=0.25[bed];"
        "[bed][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[ducked];"
        "[say][ducked]amix=inputs=2:duration=first:normalize=0[mix]"
    )


def loudness_filter(source: str, gain_db: float = 0.0) -> str:
    chain = f"{source}loudnorm=I={LOUDNESS}:TP=-1.5:LRA=11"
    if gain_db:
        chain += f",volume={gain_db:.2f}dB,alimiter=limit=0.84:level=false"
    return f"{chain},aresample=48000[audio]"


# Commands


def ken_burns_cmd(image: Path, out: Path, seconds: float, zoom_in: bool = True) -> list[str]:
    return [
        "-i", str(image), "-vf", ken_burns_filter(seconds, zoom_in),
        "-frames:v", str(round(seconds * FPS)),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(out),
    ]  # fmt: skip


def clip_scene_cmd(clip: Path, out: Path, seconds: float) -> list[str]:
    return [
        "-i", str(clip), "-vf", clip_scene_filter(seconds),
        "-frames:v", str(round(seconds * FPS)), "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(out),
    ]  # fmt: skip


def compose_cmd(
    clips: list[Path],
    slots: list[float],
    voice: Path,
    ass_name: str,
    out: Path,
    music: Path | None = None,
    gain_db: float = 0.0,
) -> list[str]:
    inputs = [arg for clip in clips for arg in ("-i", str(clip))]
    inputs += ["-i", str(voice)]
    filters = [xfade_filter(slots), captions_filter(ass_name)]
    voice_index = len(clips)
    source = f"[{voice_index}:a]"
    if music:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        filters.append(ducked_music_filter(voice_index, voice_index + 1))
        source = "[mix]"
    filters.append(loudness_filter(source, gain_db))
    return [
        *inputs, "-filter_complex", ";".join(filters),
        "-map", "[video]", "-map", "[audio]", "-t", f"{sum(slots):.3f}",
        "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", str(out),
    ]  # fmt: skip


def probe_cmd(path: Path) -> list[str]:
    # Copying to the null muxer prints the stream info; imageio-ffmpeg has no ffprobe.
    return ["-i", str(path), "-c", "copy", "-f", "null", "-"]


def blackdetect_cmd(path: Path) -> list[str]:
    return ["-i", str(path), "-vf", "blackdetect=d=0.1:pix_th=0.10", "-an", "-f", "null", "-"]


def ebur128_cmd(path: Path) -> list[str]:
    return ["-i", str(path), "-af", "ebur128=framelog=verbose", "-vn", "-f", "null", "-"]


# Output parsing


def parse_probe(output: str) -> dict:
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", output)
    video = re.search(r"Video: (\w+).*?, (\d{2,5})x(\d{2,5})", output)
    audio = re.search(r"Audio: (\w+)", output)
    if not (length and video):
        raise FFmpegError("could not read the video's length or size")
    hours, minutes, seconds = length.groups()
    return {
        "seconds": int(hours) * 3600 + int(minutes) * 60 + float(seconds),
        "video": video[1],
        "size": (int(video[2]), int(video[3])),
        "audio": audio[1] if audio else None,
    }


def parse_black(output: str) -> list[tuple[float, float]]:
    found = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", output)
    return [(float(start), float(end)) for start, end in found]


def parse_loudness(output: str) -> float | None:
    found = re.findall(r"^\s*I:\s+(-?[\d.]+) LUFS", output, re.MULTILINE)
    return float(found[-1]) if found else None
