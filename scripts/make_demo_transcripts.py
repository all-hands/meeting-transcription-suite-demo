"""Precompute page 3's transcription runs of the fictional meeting for the
demo (demo/precomputed/transcribe.json).

The hosted demo runs no model: page 3 replays these runs instead. Each one
is a real run of the transcription CLI, made with the same command page 3
builds (processing.TranscribeSpec) and the default preprocessing, once
without and once with diarization (pyannote community-1). Run it on a
machine with a GPU and the backends installed:

    python scripts/make_demo_transcripts.py                 # every run missing
    python scripts/make_demo_transcripts.py --only parakeet # one backend
    python scripts/make_demo_transcripts.py --python /path/to/other/venv/bin/python --only canary

Runs already in the file are kept; ``--force`` makes them again. A run
that fails is reported and left out, so the demo does not offer it.
Diarization reads HF_TOKEN (or uses the cached pyannote model offline).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import demo  # noqa: E402
from format_converter import JSON_FORMAT, dumps, loads  # noqa: E402
from model_catalog import (CLI_BACKENDS, DIAR_BACKEND_PYANNOTE,  # noqa: E402
                           DIAR_MODEL_DEFAULTS)
from pipeline_settings import DEFAULT_PRESET, PRESETS  # noqa: E402
from processing import TranscribeSpec, run_cli, run_accepted  # noqa: E402


def models_of(backend: str) -> list[str | None]:
    from asr_catalog import model_picker_spec
    picker = model_picker_spec(backend)
    if picker is None:
        return [None]
    return list(dict.fromkeys([picker["default"], *picker["alternates"]]))


ABS_PATH = re.compile(r"(^|[\s'\"(])/[\w.-]+/")


CLI_TAG = re.compile(r"\[([a-z][a-z0-9_-]*)\] ")
CLI_TAGS = frozenset({"preprocess", "trim", "video", "output", "estimate", "diarization",
                      "whisperx", "faster-whisper", "whisper", "parakeet", "canary",
                      "canary-qwen", "granite", "moonshine", "voxtral"})
MACHINE_DETAIL = re.compile(r"\d\d:\d\d:\d\d|GeForce|RTX|Quadro|Tesla|cuda:\d")


def _clean_log(text: str, folder: Path) -> str:
    text = text.replace(str(folder) + os.sep, "").replace(str(folder), ".")
    keep = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            keep.append("")
            continue
        if s.startswith("["):
            tag = CLI_TAG.match(s)
            if tag is None or tag.group(1) not in CLI_TAGS:
                continue
        elif s and not s.startswith(("=", "✅", "❌", "Steps:", "ASR Backend", "Audio:",
                                     "Diarization", "Speakers", "Results", "Preprocessing")):
            continue
        if (str(ROOT) in ln or str(Path.home()) in ln or ABS_PATH.search(ln) or "~/" in ln
                or MACHINE_DETAIL.search(ln)):
            continue
        keep.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", default=None, help="backends to run")
    ap.add_argument("--models", nargs="*", default=None, help="model ids to run")
    ap.add_argument("--diarize", choices=("both", "yes", "no"), default="both")
    ap.add_argument("--force", action="store_true", help="make existing runs again")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter that runs the CLI (another venv for NeMo)")
    ap.add_argument("--reclean", action="store_true",
                    help="apply the current log filter to the stored runs and stop")
    ap.add_argument("--device-note", default="an NVIDIA GPU with 16 GB",
                    help="what the runs were made on, as the demo shows it")
    args = ap.parse_args()

    out = demo.PRECOMPUTED_DIR / f"{demo.TRANSCRIBE_FIXTURE}.json"
    audio_bytes = demo.DEMO_AUDIO.read_bytes()
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data.update({
        demo.FIX_KEY_SOURCE: f"demo/sample/{demo.DEMO_AUDIO.name}",
        demo.FIX_KEY_SOURCE_SHA256: hashlib.sha256(audio_bytes).hexdigest(),
        demo.FIX_KEY_MADE_WITH: ("real runs of the transcription CLI on "
                                 f"{args.device_note}, default preprocessing"),
    })
    runs = data.setdefault(demo.FIX_KEY_RUNS, {})
    if args.reclean:
        for run in runs.values():
            run[demo.FIX_KEY_LOG] = _clean_log(run[demo.FIX_KEY_LOG], ROOT)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"re-cleaned {len(runs)} logs in {out}")
        return 0
    steps = list(PRESETS[DEFAULT_PRESET])
    token = os.environ.get("HF_TOKEN", "") or "cached-model"
    diarize_opts = {"both": (False, True), "yes": (True,), "no": (False,)}[args.diarize]
    failed: list[str] = []

    for backend in args.only or CLI_BACKENDS:
        for model in models_of(backend):
            if args.models and model not in args.models:
                continue
            for diarize in diarize_opts:
                key = demo.transcribe_key(backend, model, diarize)
                if key in runs and not args.force:
                    continue
                with tempfile.TemporaryDirectory(prefix="demo-run-") as tmp:
                    folder = Path(tmp)
                    wav = folder / demo.DEMO_AUDIO.name
                    shutil.copyfile(demo.DEMO_AUDIO, wav)
                    spec = TranscribeSpec(
                        audio_path=wav.name, steps=steps, backend=backend,
                        backend_model=model, no_diarize=not diarize,
                        hf_token=token if diarize else "",
                        diar_backend=DIAR_BACKEND_PYANNOTE,
                        diar_model=DIAR_MODEL_DEFAULTS[DIAR_BACKEND_PYANNOTE],
                        output_path="out.json")
                    argv = [args.python, *spec.to_argv()[1:]]
                    env = {**spec.child_env(), "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0")}
                    if args.python != sys.executable:
                        env["PYTHONPATH"] = ""
                    status: dict = {}
                    t0 = time.monotonic()
                    cwd = os.getcwd()
                    os.chdir(folder)
                    try:
                        log = "".join(run_cli(argv, env, status=status))
                    finally:
                        os.chdir(cwd)
                    elapsed = time.monotonic() - t0
                    result = folder / "out.json"
                    print(f"{key}: exit {status.get('returncode')} in {elapsed:.0f}s", flush=True)
                    if not run_accepted(status, str(result)):
                        failed.append(key)
                        print(log[-1500:], flush=True)
                        continue
                    segments = loads(result.read_text(encoding="utf-8"), JSON_FORMAT)
                    if diarize and not any(s.speaker for s in segments):
                        failed.append(key)
                        print(f"{key}: no speaker labels; left out", flush=True)
                        continue
                    runs[key] = {
                        demo.FIX_KEY_BACKEND: backend,
                        demo.FIX_KEY_MODEL: model,
                        demo.FIX_KEY_DIARIZED: diarize,
                        demo.FIX_KEY_ELAPSED: round(elapsed, 1),
                        demo.FIX_KEY_SEGMENTS: json.loads(dumps(
                            [replace(s, words=[]) for s in segments], JSON_FORMAT)),
                        demo.FIX_KEY_LOG: _clean_log(log, folder),
                        demo.FIX_KEY_DATE: datetime.date.today().isoformat(),
                    }
                    data[demo.FIX_KEY_RUNS] = dict(sorted(runs.items()))
                    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8")

    print(f"{len(runs)} runs in {out}; failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
