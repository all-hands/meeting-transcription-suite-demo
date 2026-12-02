from __future__ import annotations

import io
import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from format_converter import Segment

REVIEW_SUFFIX = ".review.json"
CORRECTED_SUFFIX = ".corrected.json"
REVIEW_KEY_TRANSCRIPT = "transcript"
REVIEW_KEY_SEGMENTS = "segments"
REVIEW_KEY_ITEMS = "items"
ITEM_KEY_TEXT = "text"
ITEM_KEY_SPEAKER = "speaker"

FILLERS = frozenset({"uh", "um", "uhm", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"})
_NON_WORD = re.compile(r"[^\w']+")


class ReviewMismatch(ValueError): ...


def review_path(transcript_path: Path | str) -> Path:
    p = Path(transcript_path)
    return p.with_name(p.stem + REVIEW_SUFFIX)


def corrected_path(transcript_path: Path | str) -> Path:
    p = Path(transcript_path)
    return p.with_name(p.stem + CORRECTED_SUFFIX)


def load_review(path: Path | str, n_segments: int) -> dict[int, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get(REVIEW_KEY_SEGMENTS) != n_segments:
        raise ReviewMismatch(
            f"{p.name} was made for a transcript with "
            f"{data.get(REVIEW_KEY_SEGMENTS)} segments; this one has {n_segments}.")
    return {int(k): v for k, v in data.get(REVIEW_KEY_ITEMS, {}).items()}


def save_review(path: Path | str, transcript_name: str, n_segments: int,
                items: dict[int, dict]) -> None:
    p = Path(path)
    data = {REVIEW_KEY_TRANSCRIPT: transcript_name, REVIEW_KEY_SEGMENTS: n_segments,
            REVIEW_KEY_ITEMS: {str(k): items[k] for k in sorted(items)}}
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def apply_review(segments: list[Segment], items: dict[int, dict]) -> list[Segment]:
    out = []
    for i, seg in enumerate(segments):
        item = items.get(i)
        if item is None:
            out.append(seg)
        else:
            out.append(replace(seg, text=item[ITEM_KEY_TEXT],
                               speaker=item.get(ITEM_KEY_SPEAKER) or seg.speaker,
                               words=[]))
    return out


def next_unreviewed(n_segments: int, items: dict[int, dict], after: int) -> int | None:
    for k in range(1, n_segments + 1):
        i = (after + k) % n_segments
        if i not in items:
            return i
    return None


def normalize_words(text: str) -> str:
    words = _NON_WORD.sub(" ", text.lower()).split()
    return " ".join(w for w in words if w not in FILLERS)


def review_error_rate(segments: list[Segment], items: dict[int, dict]) -> tuple[float, int, int] | None:
    pairs = [(normalize_words(segments[i].text), normalize_words(item[ITEM_KEY_TEXT]))
             for i, item in items.items() if 0 <= i < len(segments)]
    pairs = [(hyp, ref) for hyp, ref in pairs if ref]
    if not pairs:
        return None
    from torchmetrics.functional.text import word_error_rate
    hyps, refs = zip(*pairs)
    rate = float(word_error_rate(list(hyps), list(refs)))
    return rate, sum(len(r.split()) for r in refs), len(pairs)


def text_in_span(segments: list[Segment], start: float, end: float) -> str:
    return " ".join(s.text for s in segments
                    if start <= (s.start + s.end) / 2 < end).strip()


def other_error_rate(base: list[Segment], items: dict[int, dict],
                     other: list[Segment]) -> tuple[float, int, int] | None:
    spans = [Segment(base[i].start, base[i].end, text_in_span(other, base[i].start, base[i].end))
             for i in range(len(base))]
    return review_error_rate(spans, items)


def clip_wav(audio_path: Path | str, start: float, end: float, pad: float = 0.0) -> bytes:
    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        a = max(0, int((start - pad) * sr))
        b = min(f.frames, int((end + pad) * sr))
        f.seek(a)
        data = f.read(max(0, b - a), dtype="float32", always_2d=True)
        subtype = "PCM_16"
    buf = io.BytesIO()
    sf.write(buf, np.asarray(data), sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def overlapping_text(segments: list[Segment], start: float, end: float) -> str:
    return " ".join(s.text for s in segments if s.end > start and s.start < end).strip()
