from __future__ import annotations

import io
import os
import queue
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from display_formats import exc_str
from format_converter import Segment as LiveSegment
from live_backends import adapter_for, reports_word_timestamps
from processing import resample_audio


DEFAULT_CHUNK_OVERLAP_S = 1.0
OVERLAP_FRACTION = 0.3
DEDUP_TOLERANCE_S = 0.2


ATTR_OVERFLOW_COUNT   = "_overflow_count"
ATTR_UNDERFLOW_COUNT  = "_underflow_count"
ATTR_CLIP_COUNT       = "_clip_count"
ATTR_ERROR_COUNT      = "error_count"
ATTR_LAST_ERROR       = "last_error"
ATTR_STREAM           = "stream"
ATTR_PAUSED           = "is_paused"
ATTR_ACTUAL_DEVICE_ID = "actual_device_id"
ATTR_FELLBACK         = "fellback_to_shared"


def _tail_by_samples(chunks: list[np.ndarray], samples: int) -> list[np.ndarray]:
    kept: list[np.ndarray] = []
    remaining = samples
    for chunk in reversed(chunks):
        if remaining <= 0:
            break
        take = chunk[-remaining:] if len(chunk) > remaining else chunk
        kept.append(take)
        remaining -= len(take)
    kept.reverse()
    return kept


def overlap_cap_s(chunk_duration: float, word_times: bool) -> float:
    if not word_times:
        return 0.0
    return min(DEFAULT_CHUNK_OVERLAP_S, OVERLAP_FRACTION * chunk_duration)


def _norm_word(w: str) -> str:
    return "".join(ch for ch in w.lower() if ch.isalnum() or ch == "'")


def commit_words(
    words: list[tuple[float, float, str]],
    committed_until: Optional[float],
    last_word: Optional[str],
    commit_limit: Optional[float],
    carry_floor: Optional[float] = None,
) -> list[tuple[float, float, str]]:
    kept: list[tuple[float, float, str]] = []
    for ws, we, wt in words:
        if committed_until is not None:
            if we <= committed_until + DEDUP_TOLERANCE_S:
                continue
            if (not kept and last_word is not None
                    and _norm_word(wt) == last_word
                    and ws <= committed_until + DEDUP_TOLERANCE_S):
                continue
        if (commit_limit is not None and we > commit_limit
                and (carry_floor is None or ws >= carry_floor)):
            break
        kept.append((ws, we, wt))
    return kept


def next_window_start(
    words: list[tuple[float, float, str]],
    kept: list[tuple[float, float, str]],
    committed_until: Optional[float],
    buffer_start_time: float,
    buffer_end_time: float,
    limit: Optional[float],
    cap: float,
) -> float:
    if kept:
        boundary = max(buffer_start_time, kept[-1][1] - DEDUP_TOLERANCE_S)
    else:
        held = [a for a, b, _ in words
                if committed_until is None or b > committed_until + DEDUP_TOLERANCE_S]
        boundary = buffer_end_time if limit is None else min([limit, *held])
    return min(buffer_end_time, max(boundary, buffer_end_time - cap))


def _write_chunk_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                 0o666)
    with os.fdopen(fd, "wb") as f:
        f.write(buf.getvalue())


def process_buffer(ctx, buffer: list[np.ndarray], buffer_start_time: float,
                   committed_until: Optional[float] = None,
                   final: bool = True) -> Optional[tuple[float, Optional[float]]]:
    audio_capture = np.concatenate(buffer)
    audio_16k = resample_audio(audio_capture, ctx.capture_sample_rate, ctx.TARGET_SAMPLE_RATE)
    buffer_end_time = buffer_start_time + len(audio_capture) / ctx.capture_sample_rate

    if ctx.save_chunks_dir:
        try:
            Path(ctx.save_chunks_dir).mkdir(parents=True, exist_ok=True)
            path = Path(ctx.save_chunks_dir) / f"chunk_{ctx._chunk_index:04d}.wav"
            _write_chunk_wav(path, audio_16k, ctx.TARGET_SAMPLE_RATE)
            print(f"[live] Saved chunk → {path}")
        except Exception as e:
            print(f"[live] Failed to save chunk: {e}")
        ctx._chunk_index += 1

    next_start: Optional[float] = None
    cap = overlap_cap_s(ctx.chunk_duration,
                        reports_word_timestamps(adapter_for(ctx.backend)))
    if cap > 0:
        holdback = cap / 2
        limit = None if final else buffer_end_time - holdback
        words = [(buffer_start_time + a, buffer_start_time + b, t)
                 for a, b, t in transcribe_chunk_words(ctx, audio_16k)]
        kept = commit_words(words, committed_until, ctx._last_word, limit,
                            carry_floor=buffer_end_time - cap)
        if kept:
            ctx._last_word = _norm_word(kept[-1][2])
            committed_end = kept[-1][1]
        else:
            committed_end = committed_until
        next_start = next_window_start(words, kept, committed_until, buffer_start_time,
                                       buffer_end_time, limit, cap)
        text = " ".join(t for _, _, t in kept).strip()
        floor = committed_until if committed_until is not None else buffer_start_time
        seg_start = max(floor, kept[0][0]) if kept else floor
        seg_end = max(seg_start, kept[-1][1]) if kept else seg_start
    else:
        text = transcribe_chunk(ctx, audio_16k)
        seg_start, seg_end = buffer_start_time, buffer_end_time
    if text:
        segment = LiveSegment(
            text=text,
            start=seg_start,
            end=seg_end,
            speaker=None,
        )
        ctx.all_segments.append(segment)
        ctx.result_queue.put(segment)
    if next_start is None:
        return None
    return next_start, committed_end

def transcribe_loop(ctx):
    sr = ctx.capture_sample_rate
    buffer: list[np.ndarray] = []
    buffer_samples = 0
    carried_samples = 0
    samples_consumed = 0
    committed_until: Optional[float] = None
    ctx._last_word = None
    chunk_samples = int(round(ctx.chunk_duration * sr))

    def run_window(final: bool):
        nonlocal buffer, buffer_samples, carried_samples, samples_consumed, committed_until
        start_t = samples_consumed / sr
        end_samples = samples_consumed + buffer_samples
        try:
            result = process_buffer(ctx, buffer, start_t, committed_until, final=final)
        except Exception as e:
            setattr(ctx, ATTR_ERROR_COUNT, getattr(ctx, ATTR_ERROR_COUNT) + 1)
            setattr(ctx, ATTR_LAST_ERROR, exc_str(e))
            result = None
        if result is None:
            keep = 0
        else:
            next_start, committed_until = result
            keep = max(0, min(buffer_samples, end_samples - int(round(next_start * sr))))
        buffer = _tail_by_samples(buffer, keep)
        samples_consumed = end_samples - keep
        buffer_samples = keep
        carried_samples = keep

    while ctx.is_running or not ctx.audio_queue.empty():
        try:
            audio_chunk = ctx.audio_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        buffer.append(audio_chunk)
        buffer_samples += len(audio_chunk)
        if buffer_samples - carried_samples >= chunk_samples:
            run_window(final=False)

    if buffer_samples:
        run_window(final=True)


def transcribe_chunk(ctx, audio_16k: np.ndarray) -> str:
    return adapter_for(ctx.backend).transcribe(ctx, audio_16k)


def transcribe_chunk_words(ctx, audio_16k: np.ndarray) -> list[tuple[float, float, str]]:
    return adapter_for(ctx.backend).transcribe_words(ctx, audio_16k)
