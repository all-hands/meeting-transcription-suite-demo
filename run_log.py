import json
import math


_ESTIMATE_MARKER = "[estimate] Estimated total:"
_ESTIMATE_EVENT = "estimate"


def _finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"not a number: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"not finite: {value!r}")
    return float(value)


def _estimate_display(event: dict) -> str:
    total = _finite_number(event["total_seconds"])
    text = f"Estimated total: {total:.0f} s ({total / 60:.1f} min)"
    if "audio_minutes" in event:
        text += f" for {_finite_number(event['audio_minutes']):.1f} min of audio"
    bits = []
    if "asr_seconds" in event:
        bits.append(f"ASR ~{_finite_number(event['asr_seconds']):.0f} s")
    if "diarization_seconds" in event:
        bits.append(f"diarization ~{_finite_number(event['diarization_seconds']):.0f} s")
    if bits:
        text += f" ({', '.join(bits)})"
    return text


def _json_event(line: str) -> dict | None:
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, dict) and isinstance(obj.get("event"), str):
        return obj
    return None


def estimate_from_log(full_log: str) -> str | None:
    for raw in full_log.splitlines():
        obj = _json_event(raw)
        if obj is not None and obj["event"] == _ESTIMATE_EVENT:
            try:
                return _estimate_display(obj)
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
    for raw in full_log.splitlines():
        line = raw.strip()
        if line.startswith(_ESTIMATE_MARKER):
            return line.removeprefix("[estimate] ")
    return None


class VisibleLog:
    def __init__(self, lines):
        self._lines = lines
        self.kept: list[str] = []

    def __iter__(self):
        for line in self._lines:
            self.kept.append(line)
            if _json_event(line) is None:
                yield line

    @property
    def text(self) -> str:
        return "".join(self.kept)


def stream_cli(lines, box, tail: int = 80) -> str:
    full_log = ""
    for line in lines:
        full_log += line
        box.code("\n".join(full_log.splitlines()[-tail:]), language="text")
    return full_log
