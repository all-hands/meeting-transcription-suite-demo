from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

__all__ = [
    "BANNER_ICON", "BANNER_TEXT", "DEMO_AUDIO", "DEMO_CLIP_S", "DEMO_N_CLIPS", "DEMO_DIARIZED", "DEMO_DIR", "DEMO_FW_MODEL",
    "DEMO_TRANSCRIPT", "ENV_DEMO", "MARKER_FILE",
    "DEMO_OLLAMA_MODELS", "FIX_KEY_COMPARE", "FIX_KEY_ELAPSED", "FIX_KEY_MADE_WITH",
    "FIX_KEY_MODEL", "FIX_KEY_PROVIDER", "FIX_KEY_RESULTS", "FIX_KEY_SEGMENTS",
    "FIX_KEY_SETTINGS", "FIX_KEY_SINGLE", "FIX_KEY_SLOTS", "FIX_KEY_SOURCE",
    "FIX_KEY_SOURCE_SHA256", "FIX_KEY_TEXT", "OFF_PAGES",
    "PRECOMPUTED_DIR", "PRECOMPUTED_PAGES", "ROOT_DIR", "UPLOAD_LIMIT_MB",
    "condense_key", "demo_mode", "off_page_reason",
    "precomputed", "precomputed_for", "precomputed_note", "safe_upload_name",
    "workspace", "TRANSCRIBE_FIXTURE", "FIX_KEY_RUNS", "FIX_KEY_BACKEND",
    "FIX_KEY_DIARIZED", "FIX_KEY_LOG", "FIX_KEY_DATE", "transcribe_key",
    "transcribe_runs", "is_demo_audio", "window_text", "REPLAY_NOTE",
]

ROOT_DIR = Path(__file__).resolve().parent

ENV_DEMO = "MEETING_SUITE_DEMO"
MARKER_FILE = "DEMO_MODE"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

DEMO_DIR = ROOT_DIR / "demo" / "sample"
DEMO_AUDIO = DEMO_DIR / "fictional_meeting.wav"
DEMO_TRANSCRIPT = DEMO_DIR / "fictional_meeting_transcript.json"
DEMO_DIARIZED = DEMO_DIR / "fictional_meeting_diarized.json"

DEMO_FW_MODEL = "base"

DEMO_CLIP_S = 10
DEMO_N_CLIPS = 4

UPLOAD_LIMIT_MB = 10

OFF_PAGES = {
    "Live Transcription": "it records from a microphone, and the demo server has none",
}

PRECOMPUTED_DIR = ROOT_DIR / "demo" / "precomputed"
PRECOMPUTED_PAGES = {
    "Polish": "polish",
    "Condense": "condense",
    "Transcript Summary": "summary",
}
FIX_KEY_SOURCE = "source"
FIX_KEY_SOURCE_SHA256 = "source_sha256"
FIX_KEY_MADE_WITH = "made_with"
FIX_KEY_SINGLE = "single"
FIX_KEY_COMPARE = "compare"
FIX_KEY_SLOTS = "slots"
FIX_KEY_SETTINGS = "settings"
FIX_KEY_PROVIDER = "provider"
FIX_KEY_MODEL = "model"
FIX_KEY_ELAPSED = "elapsed"
FIX_KEY_SEGMENTS = "segments"
FIX_KEY_TEXT = "text"
FIX_KEY_RESULTS = "results"
FIX_KEY_RUNS = "runs"
FIX_KEY_BACKEND = "backend"
FIX_KEY_DIARIZED = "diarized"
FIX_KEY_LOG = "log"
FIX_KEY_DATE = "date"

TRANSCRIBE_FIXTURE = "transcribe"
REPLAY_NOTE = ("The demo server runs no model: this is a real run of the same "
               "command, made once for the fictional meeting and replayed here. "
               "Install the app to transcribe your own recordings.")

ILLUSTRATIVE_TIME = " (illustrative; no model was run)"


def transcribe_key(backend: str, model: str | None, diarized: bool) -> str:
    return f"{backend}|{model or '-'}|{'diarized' if diarized else 'asr-only'}"


def transcribe_runs() -> dict[str, dict]:
    path = PRECOMPUTED_DIR / f"{TRANSCRIBE_FIXTURE}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(FIX_KEY_RUNS, {})


def window_text(audio_path: str | Path, model: str, start: float, end: float) -> str | None:
    run = transcribe_runs().get(transcribe_key("faster_whisper", model, False))
    if run is None or not is_demo_audio(audio_path):
        return None
    return " ".join(seg["text"].strip() for seg in run[FIX_KEY_SEGMENTS]
                    if start <= (seg["start"] + seg["end"]) / 2 < end).strip()


def is_demo_audio(path: str | Path) -> bool:
    try:
        return Path(path).read_bytes() == DEMO_AUDIO.read_bytes()
    except OSError:
        return False


def condense_key(mode: str, aggressiveness: str, include_timestamps: bool) -> str:
    return f"{mode}|{aggressiveness}|{'ts' if include_timestamps else 'no-ts'}"


DEMO_OLLAMA_MODELS = ("llama3.2:latest", "qwen2.5:7b-instruct",
                      "mistral-nemo:12b", "gemma2:9b")

BANNER_ICON = "🎈"
BANNER_TEXT = "Demo mode — the meeting, its speakers and every name in it are fictional"

_WORKSPACE_ROOT = "meeting-suite-demo"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_NOT_HEX = re.compile(r"[^A-Za-z0-9]+")


def demo_mode() -> bool:
    raw = os.environ.get(ENV_DEMO, "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return (ROOT_DIR / MARKER_FILE).is_file()


def off_page_reason(title: str) -> str | None:
    return OFF_PAGES.get(title) if demo_mode() else None


def precomputed(name: str) -> dict:
    path = PRECOMPUTED_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def precomputed_for(name: str, src: str | Path) -> dict | None:
    fixture = precomputed(name)
    try:
        digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    except OSError:
        return None
    return fixture if digest == fixture[FIX_KEY_SOURCE_SHA256] else None


def precomputed_note(title: str) -> str | None:
    name = PRECOMPUTED_PAGES.get(title)
    if name is None or not demo_mode():
        return None
    fixture = precomputed(name)
    return (f"Precomputed: the results on this page were made once for the "
            f"fictional meeting's diarized transcript ({fixture[FIX_KEY_SOURCE]}, "
            f"{fixture[FIX_KEY_MADE_WITH]}) and are replayed here. The live version "
            "sends the transcript to an LLM (a local Ollama or a provider's "
            "API with your key).")


def workspace(token: str) -> dict[str, Path]:
    token = _NOT_HEX.sub("", token)[:64] or "session"
    folder = Path(tempfile.gettempdir()) / _WORKSPACE_ROOT / token
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"dir": folder}
    for key, src in (("audio", DEMO_AUDIO), ("transcript", DEMO_TRANSCRIPT),
                     ("diarized", DEMO_DIARIZED)):
        dst = folder / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)
        paths[key] = dst
    return paths


def safe_upload_name(name: str) -> str:
    stem = _SAFE_NAME.sub("_", Path(name).name).strip("._") or "upload"
    return stem[:80]
