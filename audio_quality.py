from __future__ import annotations

import importlib.util
import math

import numpy as np

from display_formats import (PEAK_GOOD, exc_str, fmt_db, fmt_dbfs, fmt_hz,
                             fmt_pct)
from processing import (AXIS_TARGET_DB, DB_EPS, PRESETS, STEP_DEFAULTS,
                        STEP_HP, STEP_NORM, STEP_NR, apply_chain_with_noise_prefix,
                        db_to_linear, linear_to_db, preset_for_steps)

PEAK_QUIET = -24.0
SNR_GOOD = 30.0
SNR_OK = 20.0
SNR_MODERATE_DB = 28.0
SNR_PLOT_MAX = 65.0
NEAR_SILENCE_DB = -45.0
EMPTY_AUDIO_PENALTY = -500.0
CLIP_SAMPLE_THRESHOLD = 0.999
TS_EXCELLENT = 10.0
TS_ACCEPTABLE = 3.0
SPEECH_FRAME_SHARE = 0.30
SPEECH_SPARSE = 0.15
SPEECH_FLOOR_HEADROOM_DB = 10.0
NOISE_PROFILE_SPEECH_SHARE = 0.10
PEAK_IDEAL_DB = PEAK_GOOD[0]

METRIC_PEAK_DB          = "peak_db"
METRIC_RMS_DB           = "rms_db"
METRIC_LUFS             = "lufs"
METRIC_CLIPPING_SAMPLES = "clipping_samples"
METRIC_SNR_DB           = "snr_db"
METRIC_NEAR_SILENCE     = "near_silence"
METRIC_ERROR            = "error"
METRIC_NOISE_FLOOR_DB    = "noise_floor_db"
METRIC_SPEECH_RATIO      = "speech_ratio"
METRIC_HAS_HUM           = "has_hum"
METRIC_HUM_HZ            = "hum_hz"
METRIC_ISSUES            = "issues"
METRIC_GOOD              = "good"
METRIC_AUTO_GATE_THRESHOLD = "auto_gate_threshold"
METRIC_RECOMMENDED_PRESET  = "recommended_preset"
METRIC_RECOMMENDED_REASON  = "recommended_reason"

VERDICT_EXCELLENT = "excellent"
VERDICT_ACCEPTABLE = "acceptable"
VERDICT_POOR      = "poor"
VERDICT_CLIPPING  = "clipping"
VERDICT_ICON = {
    VERDICT_EXCELLENT: "🟢", VERDICT_ACCEPTABLE: "🟡", VERDICT_POOR: "🔴", VERDICT_CLIPPING: "🔴",
}

VERDICT_COLOR = {
    VERDICT_EXCELLENT: "#2ecc71", VERDICT_ACCEPTABLE: "#f39c12",
    VERDICT_POOR: "#e74c3c", VERDICT_CLIPPING: "#8e44ad",
}


def verdict(metrics: dict, ts_score: float | None = None) -> str:
    if metrics.get(METRIC_CLIPPING_SAMPLES, 0) > 0:
        return VERDICT_CLIPPING
    if metrics.get(METRIC_NEAR_SILENCE, False):
        return VERDICT_POOR
    if ts_score is not None:
        if ts_score > TS_EXCELLENT:
            return VERDICT_EXCELLENT
        if ts_score > TS_ACCEPTABLE:
            return VERDICT_ACCEPTABLE
        return VERDICT_POOR
    lo, hi = PEAK_GOOD
    if lo <= metrics[METRIC_PEAK_DB] <= hi and metrics[METRIC_SNR_DB] >= SNR_GOOD:
        return VERDICT_EXCELLENT
    if metrics[METRIC_SNR_DB] >= SNR_OK:
        return VERDICT_ACCEPTABLE
    return VERDICT_POOR

def band_note(metrics: dict) -> tuple[str, str]:
    if metrics.get(METRIC_CLIPPING_SAMPLES, 0) > 0:
        return "error", "⚠ Clipping — avoid this preset."
    v = verdict(metrics)
    snr = metrics[METRIC_SNR_DB]
    if v == VERDICT_EXCELLENT:
        return "success", f"SNR {fmt_db(snr)} — excellent for transcription"
    if v == VERDICT_ACCEPTABLE:
        return "warning", f"SNR {fmt_db(snr)} — acceptable"
    return "error", f"SNR {fmt_db(snr)} — poor for transcription"


MARK_OK   = "✓"
MARK_OKISH = "~"
MARK_BAD  = "✗"
def peak_mark(peak_db: float) -> str:
    return MARK_OK if PEAK_GOOD[0] <= peak_db <= PEAK_GOOD[1] else MARK_BAD


def snr_mark(snr_db: float) -> str:
    if snr_db >= SNR_GOOD:
        return MARK_OK
    return MARK_OKISH if snr_db >= SNR_OK else MARK_BAD


def clip_mark(clipping_samples: int) -> str:
    return MARK_OK if clipping_samples == 0 else MARK_BAD

def metrics_cells(m: dict, *, marks: bool = True) -> tuple[str, str, str]:
    peak, snr, clip = m[METRIC_PEAK_DB], m[METRIC_SNR_DB], m[METRIC_CLIPPING_SAMPLES]
    peak_s, snr_s, clip_s = fmt_dbfs(peak), fmt_db(snr), str(clip)
    if marks:
        peak_s = f"{peak_mark(peak)} {peak_s}"
        snr_s = f"{snr_mark(snr)} {snr_s}"
        clip_s = f"{clip_mark(clip)}{'' if clip == 0 else f' {clip}'}"
    return peak_s, snr_s, clip_s


def _basic_levels(audio: np.ndarray) -> tuple[float, float, float, int]:
    peak = float(np.max(np.abs(audio)))
    peak_db = float(linear_to_db(peak + DB_EPS))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = float(linear_to_db(rms + DB_EPS))
    clipping = int(np.sum(np.abs(audio) > CLIP_SAMPLE_THRESHOLD))
    return peak_db, rms, rms_db, clipping

def _frame_rms(audio: np.ndarray, sr: int) -> np.ndarray:
    frame_s = max(1, int(sr * 0.020))
    n_frames = len(audio) // frame_s
    if n_frames < 2:
        return np.array([float(np.sqrt(np.mean(audio ** 2)))])
    return np.array([
        float(np.sqrt(np.mean(audio[i * frame_s:(i + 1) * frame_s] ** 2) + 1e-12))
        for i in range(n_frames)
    ])


def _noise_floor(frames_rms: np.ndarray) -> float:
    frames_sorted = np.sort(frames_rms)
    n_noise = max(1, len(frames_sorted) // 10)
    return float(np.mean(frames_sorted[:n_noise]))


def _snr_db(speech_rms: float, noise_rms: float) -> float:
    return float(linear_to_db(speech_rms / (noise_rms + DB_EPS)))


LUFS_HELP = ("ITU-R BS.1770 integrated loudness. "
             "Needs the optional pyloudnorm package.")


def fmt_lufs(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f} LUFS"


def _integrated_lufs(audio: np.ndarray, sr: int) -> float | None:
    if importlib.util.find_spec("pyloudnorm") is None:
        return None
    try:
        import pyloudnorm as pyln
        lufs = float(pyln.Meter(sr).integrated_loudness(audio))
    except Exception:
        return None
    return lufs if math.isfinite(lufs) else None


def noise_profile_has_speech(
    noise_prefix: np.ndarray, sr: int, noise_floor_db: float | None = None,
) -> bool:
    if len(noise_prefix) == 0:
        return False
    frames = _frame_rms(noise_prefix, sr)
    floor = (db_to_linear(noise_floor_db) if noise_floor_db is not None
             else _noise_floor(frames))
    speech = frames > floor * db_to_linear(SPEECH_FLOOR_HEADROOM_DB)
    return bool(np.mean(speech) > NOISE_PROFILE_SPEECH_SHARE)


def compute_metrics(audio: np.ndarray, sr: int, *, with_lufs: bool = False) -> dict:
    peak_db, rms, rms_db, clipping = _basic_levels(audio)
    lufs = _integrated_lufs(audio, sr) if with_lufs else None

    frames_rms = _frame_rms(audio, sr)
    if len(frames_rms) >= 8:
        frames_sorted = np.sort(frames_rms)
        n_speech = max(1, int(len(frames_rms) * SPEECH_FRAME_SHARE))
        noise_rms = _noise_floor(frames_rms)
        speech_rms = float(np.mean(frames_sorted[-n_speech:]))
        snr_db = _snr_db(speech_rms, noise_rms)
    else:
        snr_db = 0.0

    near_silence = rms_db < NEAR_SILENCE_DB

    return {
        METRIC_PEAK_DB:          round(peak_db, 1),
        METRIC_RMS_DB:           round(rms_db, 1),
        METRIC_LUFS:             None if lufs is None else round(lufs, 1),
        METRIC_CLIPPING_SAMPLES: clipping,
        METRIC_SNR_DB:           round(snr_db, 1),
        METRIC_NEAR_SILENCE:     near_silence,
    }


SNR_SCORE_MAX = 50.0
PEAK_SCORE_MAX = 30.0
CLIP_PENALTY = -1000.0
AUTO_GATE_HEADROOM_DB = 12.0

NORM_TARGET_DB = STEP_DEFAULTS[STEP_NORM][AXIS_TARGET_DB]


def analyze_audio(audio: np.ndarray, sr: int) -> dict:
    peak_db, rms, rms_db, clipping = _basic_levels(audio)
    lufs = _integrated_lufs(audio, sr)
    frames_rms = _frame_rms(audio, sr)
    noise_floor_rms = _noise_floor(frames_rms)
    noise_floor_db = float(linear_to_db(noise_floor_rms + DB_EPS))

    speech_thresh = noise_floor_rms * db_to_linear(SPEECH_FLOOR_HEADROOM_DB)
    speech_ratio = float(np.mean(frames_rms > speech_thresh))

    speech_mask = frames_rms > speech_thresh
    speech_rms = float(np.sqrt(np.mean(frames_rms[speech_mask] ** 2))) if speech_mask.any() else rms
    snr_db = _snr_db(speech_rms, noise_floor_rms)

    has_hum = False
    hum_hz: int | None = None
    try:
        from scipy.signal import welch as _welch
        n_seg = min(sr, len(audio) // 4)
        if n_seg >= 64:
            chunk = audio[:min(len(audio), sr * 10)]
            freqs, psd = _welch(chunk, sr, nperseg=n_seg)
            for target in [50, 60]:
                idx = int(np.argmin(np.abs(freqs - target)))
                surround = np.concatenate([
                    psd[max(0, idx - 12):max(0, idx - 2)],
                    psd[idx + 3:idx + 13],
                ])
                if len(surround) > 0 and psd[idx] > np.mean(surround) * 3.0:
                    has_hum = True
                    hum_hz = target
                    break
    except Exception:
        pass

    issues: list[str] = []
    good: list[str] = []

    if clipping > 0:
        issues.append(f"⚠ **Clipping**: {clipping} samples — lower the input gain on your audio interface")
    else:
        good.append("✓ No clipping")

    if peak_db < PEAK_QUIET:
        gain_needed = NORM_TARGET_DB - peak_db
        issues.append(
            f"⚠ **Very quiet recording**: peak {fmt_dbfs(peak_db)} — "
            f"normalization will apply +{fmt_db(gain_needed)} gain (normal for a dynamic microphone)"
        )
    elif PEAK_GOOD[0] <= peak_db <= PEAK_GOOD[1]:
        good.append(f"✓ Peak level good: {fmt_dbfs(peak_db)}")

    if snr_db >= SNR_GOOD:
        good.append(f"✓ SNR: {fmt_db(snr_db)} — excellent for transcription")
    elif snr_db >= SNR_OK:
        issues.append(
            f"⚠ **Moderate noise**: SNR {fmt_db(snr_db)} — "
            "noise reduction will help; expect minor transcription errors"
        )
    else:
        issues.append(
            f"⚠ **High background noise**: SNR {fmt_db(snr_db)} — "
            "noise reduction strongly recommended; transcription accuracy limited"
        )

    if has_hum:
        issues.append(
            f"⚠ **Low-frequency hum at ~{fmt_hz(hum_hz)}** detected "
            "(likely USB power or HVAC) — high-pass filter will remove it"
        )

    if speech_ratio < SPEECH_SPARSE:
        issues.append(
            f"⚠ **Very little speech** in this sample ({fmt_pct(speech_ratio)} of frames) — "
            "consider moving the sample window to a section with more speech"
        )
    elif speech_ratio >= SPEECH_FRAME_SHARE:
        good.append(f"✓ Speech detected: {fmt_pct(speech_ratio)} of sample")

    gain_from_normalize = NORM_TARGET_DB - peak_db
    noise_floor_after_norm = noise_floor_db + gain_from_normalize
    auto_gate_threshold = float(np.clip(noise_floor_after_norm + AUTO_GATE_HEADROOM_DB, -60.0, -15.0))

    if clipping > 0:
        recommended_preset = preset_for_steps([])
        recommended_reason = "Fix clipping first by lowering the input gain"
    elif snr_db < SNR_OK or has_hum:
        recommended_preset = preset_for_steps([STEP_HP, STEP_NORM, STEP_NR])
        recommended_reason = (
            f"SNR {fmt_db(snr_db)} is below threshold — "
            "high-pass + normalize + noise reduction gives the best improvement"
        )
    else:
        recommended_preset = preset_for_steps([STEP_HP, STEP_NORM])
        if snr_db < SNR_MODERATE_DB:
            recommended_reason = (
                f"Moderate noise (SNR {fmt_db(snr_db)}) — "
                "HP + normalize is sufficient; noise reduction optional"
            )
        else:
            recommended_reason = (
                f"Good SNR ({fmt_db(snr_db)}) — "
                "high-pass + normalize is all you need"
            )

    return {
        METRIC_PEAK_DB: round(peak_db, 1),
        METRIC_RMS_DB: round(rms_db, 1),
        METRIC_LUFS: None if lufs is None else round(lufs, 1),
        METRIC_CLIPPING_SAMPLES: clipping,
        METRIC_NOISE_FLOOR_DB: round(noise_floor_db, 1),
        METRIC_SNR_DB: round(snr_db, 1),
        METRIC_SPEECH_RATIO: round(speech_ratio, 2),
        METRIC_HAS_HUM: has_hum,
        METRIC_HUM_HZ: hum_hz,
        METRIC_ISSUES: issues,
        METRIC_GOOD: good,
        METRIC_AUTO_GATE_THRESHOLD: round(auto_gate_threshold, 1),
        METRIC_RECOMMENDED_PRESET: recommended_preset,
        METRIC_RECOMMENDED_REASON: recommended_reason,
    }


def best_speech_window(times: np.ndarray, rms: np.ndarray, window_s: float) -> float:
    times = np.asarray(times, dtype=float)
    rms = np.asarray(rms, dtype=float)
    if len(rms) == 0:
        return 0.0
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    if dt <= 0.0:
        return float(times[0])
    n = max(1, min(int(round(window_s / dt)), len(rms)))
    speech = rms > _noise_floor(rms) * db_to_linear(SPEECH_FLOOR_HEADROOM_DB)
    counts = np.concatenate(([0], np.cumsum(speech.astype(np.int64))))
    energy = np.concatenate(([0.0], np.cumsum(rms)))
    counts_w = counts[n:] - counts[:-n]
    energy_w = energy[n:] - energy[:-n]
    best = int(np.argmax(counts_w))
    max_count = int(counts_w[best])
    if max_count > 0:
        tied = np.flatnonzero(counts_w == max_count)
        best = int(tied[np.argmax(energy_w[tied])])
    else:
        best = int(np.argmax(energy_w))
    return float(times[best])


def score_preset(metrics: dict) -> float:
    """
    Score processed audio on a 0–{SCORE_TOTAL:.0f} scale. Higher is better.
    Hard disqualifiers: clipping or near-silence (gate killed the speech).
    Main criteria: frame-based SNR and peak level.
    """
    if metrics[METRIC_CLIPPING_SAMPLES] > 0:
        return CLIP_PENALTY

    if metrics.get(METRIC_NEAR_SILENCE, False):
        return EMPTY_AUDIO_PENALTY

    if metrics.get(METRIC_RMS_DB, 0.0) < NEAR_SILENCE_DB:
        return EMPTY_AUDIO_PENALTY

    snr = metrics[METRIC_SNR_DB]
    snr_score = min(SNR_SCORE_MAX, max(0.0, (snr - 5.0) / 35.0 * SNR_SCORE_MAX))

    peak = metrics[METRIC_PEAK_DB]
    lo, hi = PEAK_GOOD
    if lo <= peak <= hi:
        peak_score = PEAK_SCORE_MAX
    elif -12 <= peak < lo:
        peak_score = 18.0
    elif hi < peak <= 0:
        peak_score = 12.0
    else:
        peak_score = max(0.0, 10.0 - abs(peak - PEAK_IDEAL_DB) * 0.5)

    return snr_score + peak_score


def optimize_pipeline(
    audio_raw: np.ndarray,
    noise_prefix: np.ndarray,
    sr: int,
    params: dict,
) -> list[tuple]:
    results = []
    for name, steps in PRESETS.items():
        try:
            processed = apply_chain_with_noise_prefix(
                audio_raw.copy(), noise_prefix, sr, steps, params
            )
            m = compute_metrics(processed, sr)
            score = score_preset(m)
            results.append((name, score, m))
        except Exception as exc:
            results.append(
                (name, float("-inf"), {METRIC_ERROR: exc_str(exc)})
            )
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# WARNING: the score_preset docstring above has a {placeholder} that is filled
# in here. Keep that docstring: without it this line raises at import. (An
# f-string cannot be a docstring: CPython leaves it unevaluated, so __doc__ is
# None.)
score_preset.__doc__ = score_preset.__doc__.format(
    SCORE_TOTAL=SNR_SCORE_MAX + PEAK_SCORE_MAX)
