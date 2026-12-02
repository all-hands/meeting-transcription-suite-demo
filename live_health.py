from __future__ import annotations

from live_asr import (ATTR_ACTUAL_DEVICE_ID, ATTR_CLIP_COUNT, ATTR_ERROR_COUNT,
                      ATTR_FELLBACK, ATTR_LAST_ERROR, ATTR_OVERFLOW_COUNT,
                      ATTR_PAUSED, ATTR_STREAM, ATTR_UNDERFLOW_COUNT)
from live_backends import LIVE_BACKEND_FW, LIVE_BACKEND_MOONSHINE, LIVE_BACKEND_NEMO
from model_catalog import CANARY_FLASH_SHORT, MOONSHINE_TINY_LABEL


def oom_advice(model: str, msg: str) -> str:
    return (
        f"❌ GPU ran out of memory loading **{model}**.\n\n"
        "Things to try:\n"
        "1. Restart the streamlit process (the cleanest reset — "
        "another Python process on this GPU may also be holding memory).\n"
        f"2. Pick a smaller model (e.g. `{LIVE_BACKEND_FW} · tiny/base`, "
        f"`{LIVE_BACKEND_MOONSHINE} · {MOONSHINE_TINY_LABEL}`, or `{LIVE_BACKEND_NEMO} · {CANARY_FLASH_SHORT}`).\n"
        "3. Disable post-hoc speaker diarization while testing — "
        "pyannote also needs GPU memory.\n\n"
        f"Underlying error: `{msg.splitlines()[0]}`"
    )


def _stream_active(stream) -> bool:
    try:
        return bool(stream.active)
    except Exception:
        return False


def health_notes(transcriber) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []

    stream = getattr(transcriber, ATTR_STREAM, None)
    if (stream is not None
            and not getattr(transcriber, ATTR_PAUSED, False)
            and not _stream_active(stream)):
        notes.append((
            "error",
            "🛑 Capture stopped — device gone? Click **Stop** to keep what was captured.",
        ))

    if getattr(transcriber, ATTR_FELLBACK, False):
        notes.append((
            "info",
            f"ℹ️ Selected device was unavailable — recording on shared fallback "
            f"(device id {getattr(transcriber, ATTR_ACTUAL_DEVICE_ID)}) instead.",
        ))

    overflows = getattr(transcriber, ATTR_OVERFLOW_COUNT, 0)
    underflows = getattr(transcriber, ATTR_UNDERFLOW_COUNT, 0)
    if overflows or underflows:
        notes.append((
            "warning",
            f"⚠️ Audio thread is dropping samples — **{overflows} overflows**, "
            f"**{underflows} underflows**. Playback will sound choppy. "
            f"The model + GUI are competing with the audio callback for the GIL. "
            f"Try: bigger chunk duration, smaller ASR model, or close other CPU-heavy apps.",
        ))

    clips = getattr(transcriber, ATTR_CLIP_COUNT, 0)
    if clips:
        notes.append((
            "warning",
            f"⚠️ **{clips} audio block{'s' if clips != 1 else ''}** hit full scale after gain — "
            f"the waveform is clipping and words at those peaks can be lost. "
            f"Reduce microphone gain or use soft clip.",
        ))

    errors = getattr(transcriber, ATTR_ERROR_COUNT, 0)
    last_error = getattr(transcriber, ATTR_LAST_ERROR, None)
    if errors:
        notes.append((
            "error",
            f"🚫 Transcription failed on **{errors} chunk{'s' if errors != 1 else ''}** "
            f"(last: `{last_error}`). Recording continues, but segments during "
            f"those chunks are missing — check the model/GPU state.",
        ))
    return notes
