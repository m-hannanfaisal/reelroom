"""Video tests. They render real FFmpeg output from a 3-second fixture; speech models are faked."""

import numpy as np
import pytest
from PIL import Image

from app.agents.captions import make_captions
from app.agents.editor import licensed_tracks, make_editor
from app.agents.final_qa import (
    check_black,
    check_captions,
    check_loudness,
    inspect_video,
    make_final_qa,
)
from app.agents.voice import make_voice, scene_texts
from app.core.state import ReelState, Script
from app.tools import ffmpeg
from app.tools.captions import events, timestamp, to_ass
from app.tools.transcribe import TranscribeError, Word, read_wav
from app.tools.tts import write_wav

RATE = 24000
SCRIPT = Script.model_validate(
    {
        "hook": "Hook.",
        "scenes": [
            {"narration": f"n{i}", "on_screen_text": "t", "visual_prompt": "v", "duration_s": 9}
            for i in range(4)
        ],
        "cta": "Bye.",
        "caption": "c",
        "hashtags": ["#a"],
    }
)


class FakeTTS:
    def speak(self, text):
        t = np.arange(int(RATE * 0.45)) / RATE
        return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), RATE


class FakeWhisper:
    def words(self, path):
        return [Word(f"w{i}", i * 0.4, i * 0.4 + 0.3) for i in range(7)]


@pytest.fixture(scope="module")
def reel(tmp_path_factory):
    """A 3-second reel: four 0.75 s scenes, one of them without an image."""
    out = tmp_path_factory.mktemp("reel")
    Image.new("RGB", (800, 1200), (200, 120, 60)).save(out / "a.png")
    images = [{"scene": n, "path": str(out / "a.png") if n < 4 else None} for n in range(1, 5)]
    state = ReelState(topic="t", script=SCRIPT, assets={"images": images})
    for node in (make_voice(FakeTTS(), out), make_captions(FakeWhisper(), out), make_editor(out)):
        state = state.model_copy(update=node(state))
        assert state.status != "failed", state.run_log[-1]
    return state


def test_three_second_reel_passes_qa(reel):
    assert sum(reel.assets["audio"]["slots"]) == pytest.approx(3.07, abs=0.01)
    result = make_final_qa(low=3, high=4)(reel)
    assert result["status"] == "done", result["run_log"][-1]
    assert any("scene 4 has no image" in line for line in reel.run_log)


def test_qa_reports_wrong_length(reel):
    report = inspect_video(
        reel.assets["video"], reel.assets["captions"]["times"], sum(reel.assets["audio"]["slots"])
    )
    assert any("length" in problem for problem in report["problems"])


def test_loudness_is_sent_back_only_once(reel, monkeypatch):
    report = {"seconds": 3.0, "lufs": -20.0, "problems": ["loudness"], "fixable": True}
    monkeypatch.setattr("app.agents.final_qa.inspect_video", lambda *a, **k: dict(report))
    first = make_final_qa()(reel)
    assert first["status"] == "qa_retry" and first["assets"]["gain_db"] == 6.0
    again = make_final_qa()(reel.model_copy(update=first))
    assert again["status"] == "qa_failed"


def test_black_video_is_detected(tmp_path):
    out = tmp_path / "black.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "color=black:s=108x192:d=1", str(out)])
    assert check_black(ffmpeg.parse_black(ffmpeg.run(ffmpeg.blackdetect_cmd(out))))


def test_output_is_cut_to_100_lines(tmp_path):
    with pytest.raises(ffmpeg.FFmpegError) as error:
        ffmpeg.run(["-v", "debug", "-i", str(tmp_path / "missing.png")])
    assert len(str(error.value).splitlines()) <= 101


def test_filters():
    assert "d=90:s=1080x1920" in ffmpeg.ken_burns_filter(3)
    assert "z='1.12-" in ffmpeg.ken_burns_filter(3, zoom_in=False)
    chain = ffmpeg.xfade_filter([2, 3, 4])
    assert "offset=2.000[x1]" in chain and "offset=5.000[joined]" in chain
    assert ffmpeg.xfade_filter([2]) == "[0:v]null[joined]"
    assert ffmpeg.captions_filter("c.ass") == "[joined]ass=c.ass[video]"
    assert "sidechaincompress" in ffmpeg.ducked_music_filter(1, 2)
    assert "volume=3.00dB" in ffmpeg.loudness_filter("[mix]", 3)
    assert "volume" not in ffmpeg.loudness_filter("[mix]")


def test_compose_without_music(tmp_path):
    command = ffmpeg.compose_cmd([tmp_path], [1], tmp_path, "c.ass", tmp_path)
    assert "-stream_loop" not in command


def test_captions_highlight_and_stay_in_range():
    rows = events([Word("a", 0, 0.5), Word("{b}", 0.6, 1.0), Word("c", 1.0, 9.0)], limit=2)
    assert [(s, e) for s, e, _ in rows] == [(0, 0.6), (0.6, 1.0), (1.0, 2)]
    assert "(b)" in rows[0][2] and "{\\c&H00FFFF&}a" in rows[0][2]
    assert "0:00:01.00,0:00:02.00" in to_ass(rows)
    assert timestamp(3661.5) == "1:01:01.50"


def test_qa_checks():
    assert not check_captions([[0, 1], [1, 2]], 3, 3)
    assert check_captions([[0, 4]], 3, 3)
    assert check_captions([[0, 1]], 3, 5)
    assert check_captions([], 3, 3)
    assert not check_loudness(-14.5) and check_loudness(-25) and check_loudness(None)


def test_hook_and_cta_are_spoken():
    texts = scene_texts(SCRIPT)
    assert texts[0] == "Hook. n0" and texts[-1] == "n3 Bye."


def test_transcriber_failure_still_writes_captions_file(tmp_path):
    class Broken:
        def words(self, path):
            raise TranscribeError("no model")

    state = ReelState(topic="t", script=SCRIPT)
    state = state.model_copy(update=make_voice(FakeTTS(), tmp_path)(state))
    result = make_captions(Broken(), tmp_path)(state)
    assert result["assets"]["captions"]["times"] == []


def test_only_listed_music_is_used(tmp_path):
    for name in ("ok.wav", "unlisted.wav"):
        (tmp_path / name).touch()
    (tmp_path / "LICENSES.md").write_text("| ok.wav | me | CC0 |")
    assert [p.name for p in licensed_tracks(tmp_path)] == ["ok.wav"]
    assert [p.name for p in licensed_tracks()] == ["soft_loop.wav"]


def test_wav_is_resampled_for_whisper(tmp_path):
    write_wav(tmp_path / "a.wav", np.full(RATE, 0.5, dtype=np.float32), RATE)
    samples = read_wav(tmp_path / "a.wav")
    assert len(samples) == 16000 and samples[100] == pytest.approx(0.5, abs=0.001)
