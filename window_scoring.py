from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from audio_quality import compute_metrics
from display_formats import exc_str
from processing import apply_chain_with_noise_prefix

WIN_KEY_PROCESSED = "processed"
WIN_KEY_METRICS = "metrics"
WIN_KEY_RAW_METRICS = "raw_metrics"
WIN_KEY_TS = "ts"
WIN_KEY_CHAIN_ERROR = "chain_error"
WIN_KEY_WHISPER_ERROR = "whisper_error"

ScoreFn = Callable[..., tuple[Optional[dict], Optional[str]]]


def evaluate_window(
    raw: np.ndarray,
    *,
    noise_prefix: np.ndarray | None,
    sr: int,
    steps: list[str],
    params: dict,
    score: ScoreFn | None = None,
    language: str | None = None,
    model_name: str | None = None,
    compute_raw_metrics: bool = False,
    score_fallback: bool = False,
) -> dict:
    chain_error: str | None = None
    try:
        processed = apply_chain_with_noise_prefix(raw, noise_prefix, sr, steps, params)
    except Exception as exc:
        chain_error = exc_str(exc)
        processed = raw.copy()

    metrics = compute_metrics(processed, sr)
    raw_metrics = compute_metrics(raw, sr) if compute_raw_metrics else None

    ts: dict | None = None
    whisper_error: str | None = None
    if score is not None and (chain_error is None or score_fallback):
        ts, whisper_error = score(processed, sr, language=language, model_name=model_name)

    return {
        WIN_KEY_PROCESSED: processed,
        WIN_KEY_METRICS: metrics,
        WIN_KEY_RAW_METRICS: raw_metrics,
        WIN_KEY_TS: ts,
        WIN_KEY_CHAIN_ERROR: chain_error,
        WIN_KEY_WHISPER_ERROR: whisper_error,
    }
