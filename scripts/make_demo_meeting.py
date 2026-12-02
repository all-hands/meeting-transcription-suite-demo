from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "demo" / "sample"
AUDIO = OUT_DIR / "fictional_meeting.wav"
TRANSCRIPT = OUT_DIR / "fictional_meeting_transcript.json"
DIARIZED = OUT_DIR / "fictional_meeting_diarized.json"

SEED = 20261123
SR = 16_000
LEAD_S = 0.8
GAP_S = 0.7
TAIL_S = 1.5
NOISE_DBFS = -52.0
SPEECH_PEAK_DBFS = -6.0

VOICES = {
    "SPEAKER_00": "slt",
    "SPEAKER_01": "awb",
    "SPEAKER_02": "rms",
    "SPEAKER_03": "kal16",
}

LINES = [
    ("SPEAKER_00", "Good morning, everyone, and welcome to the weekly sync of the "
                   "Lantern and Kettle Imaginary Bakery Guild."),
    ("SPEAKER_01", "Morning. Captain Marmalade here. The moon oven reached "
                   "four hundred degrees on Tuesday, a new record."),
    ("SPEAKER_00", "Wonderful. Professor Quibble, how are the cloud croissants coming along?"),
    ("SPEAKER_02", "Slowly. They keep floating off the cooling rack, so we tied "
                   "each one down with liquorice string."),
    ("SPEAKER_03", "Dot Wobbleworth speaking. Could we order more liquorice? "
                   "We have only seven metres left."),
    ("SPEAKER_00", "Agreed. Dot, please order forty metres before Friday."),
    ("SPEAKER_01", "One more thing. The pretend inspectors from Puddleford visit next "
                   "Thursday, so the counters must sparkle."),
    ("SPEAKER_02", "I will polish the counters on Wednesday evening."),
    ("SPEAKER_00", "Then the decisions are: forty metres of liquorice, clean counters "
                   "by Wednesday, and croissants stay tied down. Thank you all."),
]


def _flite(voice: str, text: str) -> np.ndarray:
    proc = subprocess.run(["flite", "-voice", voice, "-t", text, "-o", "/dev/stdout"],
                          check=True, capture_output=True)
    audio, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
    if sr != SR:
        raise SystemExit(f"flite voice {voice} gave {sr} Hz, expected {SR}")
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def _segment(start: float, end: float, speaker: str, text: str) -> dict:
    return {"start": round(start, 3), "end": round(end, 3), "speaker": speaker, "text": text}


def build() -> tuple[np.ndarray, list[dict], list[dict]]:
    peak = 10 ** (SPEECH_PEAK_DBFS / 20)
    parts = [np.zeros(int(LEAD_S * SR), dtype=np.float32)]
    truth = []
    t = LEAD_S
    for speaker, text in LINES:
        voice = _flite(VOICES[speaker], text)
        voice = voice / max(float(np.abs(voice).max()), 1e-9) * peak
        truth.append(_segment(t, t + len(voice) / SR, speaker, text))
        parts += [voice.astype(np.float32), np.zeros(int(GAP_S * SR), dtype=np.float32)]
        t += len(voice) / SR + GAP_S
    parts.append(np.zeros(int(TAIL_S * SR), dtype=np.float32))
    audio = np.concatenate(parts)
    rng = np.random.default_rng(SEED)
    audio = audio + rng.normal(0.0, 10 ** (NOISE_DBFS / 20), len(audio)).astype(np.float32)
    pcm = np.clip(np.round(audio * 32767), -32768, 32767).astype(np.int16)

    diarized = [dict(s) for s in truth]
    first = diarized[1]
    words = first["text"].split(". ", 1)
    mid = round(first["start"] + (first["end"] - first["start"]) * 0.3, 3)
    diarized[1:2] = [
        _segment(first["start"], mid, first["speaker"], words[0] + "."),
        _segment(mid + 0.05, first["end"], first["speaker"], words[1]),
    ]
    dot = next(i for i, s in enumerate(diarized) if s["text"].startswith("Dot"))
    seg = diarized[dot]
    cut = round(seg["start"] + 0.4, 3)
    diarized[dot:dot + 1] = [
        _segment(seg["start"], cut, "SPEAKER_02", "Dot"),
        _segment(cut, seg["end"], seg["speaker"], seg["text"].removeprefix("Dot ")),
    ]
    end = diarized[-1]["end"]
    diarized.append(_segment(end + 0.2, end + 1.2, "SPEAKER_01", "you you you you you you"))
    return pcm, truth, diarized


def main() -> int:
    if shutil.which("flite") is None:
        print("flite is not installed (it speaks the fictional lines)", file=sys.stderr)
        return 1
    pcm, truth, diarized = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(AUDIO, pcm, SR, subtype="PCM_16", format="WAV")
    for path, segs in ((TRANSCRIPT, truth), (DIARIZED, diarized)):
        path.write_text(json.dumps(segs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {AUDIO.relative_to(ROOT)} ({len(pcm) / SR:.1f} s), "
          f"{TRANSCRIPT.relative_to(ROOT)}, {DIARIZED.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
