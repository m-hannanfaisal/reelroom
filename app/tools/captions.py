"""ASS captions: a few words at a time, the spoken one highlighted."""

from app.tools.transcribe import Word

GROUP = 3
HIGHLIGHT = r"{\c&H00FFFF&}"  # yellow (ASS colors are BGR)
PLAIN = r"{\c&HFFFFFF&}"
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, \
BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,Arial,90,&H00FFFFFF,&H00000000,&H80000000,-1,1,6,2,2,80,80,520,1

[Events]
Format: Layer, Start, End, Style, Text
"""


def timestamp(seconds: float) -> str:
    total = round(max(seconds, 0) * 100)
    hours, rest = divmod(total, 360000)
    minutes, rest = divmod(rest, 6000)
    return f"{hours}:{minutes:02}:{rest // 100:02}.{rest % 100:02}"


def clean(text: str) -> str:
    """Braces and backslashes would be read as ASS override tags."""
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def events(words: list[Word], limit: float) -> list[tuple[float, float, str]]:
    """One (start, end, text) per word, never overlapping and never past the limit."""
    result = []
    for number, word in enumerate(words):
        first = number - number % GROUP
        group = words[first : first + GROUP]
        following = words[number + 1] if number + 1 < len(words) else None
        # Inside a group the highlight holds until the next word; no flicker.
        same_group = following is not None and number + 1 < first + GROUP
        end = following.start if same_group else word.end
        if following is not None:
            end = min(end, following.start)
        start, end = max(word.start, 0), min(end, limit)
        if end <= start:
            continue
        text = " ".join(
            f"{HIGHLIGHT}{clean(w.text)}{PLAIN}" if first + i == number else clean(w.text)
            for i, w in enumerate(group)
        )
        result.append((round(start, 2), round(end, 2), text))
    return result


def to_ass(rows: list[tuple[float, float, str]]) -> str:
    lines = [f"Dialogue: 0,{timestamp(s)},{timestamp(e)},Word,{text}" for s, e, text in rows]
    return HEADER + "\n".join(lines) + "\n"
