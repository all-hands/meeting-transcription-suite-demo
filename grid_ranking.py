from __future__ import annotations

import pandas as pd

from audio_quality import (METRIC_CLIPPING_SAMPLES, METRIC_ERROR,
                           METRIC_PEAK_DB, METRIC_SNR_DB, verdict)
from grid_search import (GS_AXIS_SEP, GS_KEY_COMBO_LABELS, GS_KEY_METRICS,
                         GS_KEY_PARAMS, GS_KEY_SCORE, is_axis_column,
                         split_axis)
from processing import STEP_LABEL
from transcription_scoring import (TS_AVG_CONFIDENCE, TS_SCORE,
                                   TS_WORD_COUNT)
from window_scoring import WIN_KEY_CHAIN_ERROR, WIN_KEY_TS, WIN_KEY_WHISPER_ERROR, evaluate_window

RERANK_TOP_N = 15

ROW_TS       = "ts"
ROW_TS_SCORE = "ts_score"
ROW_TS_ERROR = "ts_error"

COL_RANK        = "rank"
COL_SCORE       = "score"
COL_AUDIO_SCORE = "audio_score"
COL_CONFIDENCE  = "confidence"
COL_CLIPPING    = "clipping"
COL_VERDICT     = "verdict"

IMP_COL_PARAMETER   = "parameter"
IMP_COL_PARAM       = "param"
IMP_COL_CORRELATION = "correlation"
IMP_COL_AVG_ABS     = "avg_abs"


def rerank_by_transcription(
    results: list[dict],
    audio,
    noise_prefix,
    sr: int,
    steps: list[str],
    *,
    language: str | None,
    model: str,
    score,
    bar,
    label: str = "",
) -> bool:
    top_n = min(RERANK_TOP_N, len(results))
    installed = True
    for idx in range(top_n):
        if METRIC_ERROR in results[idx][GS_KEY_METRICS]:
            results[idx][ROW_TS_ERROR] = results[idx][GS_KEY_METRICS][METRIC_ERROR]
            continue
        bar.update(
            idx + 1, top_n,
            text=f"Transcribing {label}result {idx + 1}/{top_n}…",
        )
        win = evaluate_window(
            audio, noise_prefix=noise_prefix, sr=sr, steps=steps,
            params=results[idx][GS_KEY_PARAMS],
            score=score, language=language, model_name=model,
        )
        if win[WIN_KEY_CHAIN_ERROR] is not None:
            results[idx][ROW_TS_SCORE] = 0.0
            results[idx][ROW_TS_ERROR] = win[WIN_KEY_CHAIN_ERROR]
            continue
        if win[WIN_KEY_WHISPER_ERROR] is not None:
            results[idx][ROW_TS_SCORE] = 0.0
            results[idx][ROW_TS_ERROR] = win[WIN_KEY_WHISPER_ERROR]
            continue
        ts = win[WIN_KEY_TS]
        if ts is None:
            installed = False
            break
        results[idx][ROW_TS] = ts
        results[idx][ROW_TS_SCORE] = ts[TS_SCORE]
    if any(ROW_TS_SCORE in r for r in results):
        results.sort(key=lambda r: r.get(ROW_TS_SCORE, -999.0), reverse=True)
    return installed


SCORE_KIND_WHISPER = "whisper"
SCORE_KIND_AUDIO = "audio"


def best_score(results: list[dict]) -> tuple[float, str] | None:
    if not results or METRIC_ERROR in results[0][GS_KEY_METRICS]:
        return None
    top = results[0]
    kind = SCORE_KIND_WHISPER if ROW_TS_SCORE in top else SCORE_KIND_AUDIO
    score = top[ROW_TS_SCORE] if kind == SCORE_KIND_WHISPER else top[GS_KEY_SCORE]
    return None if score in (float("-inf"), float("inf")) else (score, kind)


def results_dataframe(results: list[dict]) -> pd.DataFrame:
    rows_df = []
    for i, res in enumerate(results):
        if METRIC_ERROR in res[GS_KEY_METRICS]:
            continue
        ts = res.get(ROW_TS)
        row = {
            COL_RANK:        i + 1,
            COL_SCORE:       res.get(ROW_TS_SCORE, res[GS_KEY_SCORE]) if ts else res[GS_KEY_SCORE],
            COL_AUDIO_SCORE: res[GS_KEY_SCORE],
            ROW_TS_SCORE:    ts[TS_SCORE]          if ts else None,
            TS_WORD_COUNT:   ts[TS_WORD_COUNT]     if ts else None,
            COL_CONFIDENCE:  ts[TS_AVG_CONFIDENCE] if ts else None,
            METRIC_SNR_DB:      res[GS_KEY_METRICS][METRIC_SNR_DB],
            METRIC_PEAK_DB:     res[GS_KEY_METRICS][METRIC_PEAK_DB],
            COL_CLIPPING:    res[GS_KEY_METRICS][METRIC_CLIPPING_SAMPLES],
        }
        for key, val in res[GS_KEY_COMBO_LABELS].items():
            row[key] = float(val)
        rows_df.append(row)
    df = pd.DataFrame(rows_df)

    df[COL_VERDICT] = df.apply(
        lambda r: verdict(
            {METRIC_PEAK_DB: r[METRIC_PEAK_DB], METRIC_SNR_DB: r[METRIC_SNR_DB],
             METRIC_CLIPPING_SAMPLES: r[COL_CLIPPING]},
            None if pd.isna(r[ROW_TS_SCORE]) else r[ROW_TS_SCORE],
        ),
        axis=1,
    )
    return df


def chart_score_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    if df[ROW_TS_SCORE].notna().any():
        return df.dropna(subset=[ROW_TS_SCORE]), ROW_TS_SCORE, "Whisper score"
    return df, COL_SCORE, "Score"


def importance_frame(df: pd.DataFrame) -> pd.DataFrame | None:
    param_cols = [c for c in df.columns if is_axis_column(c)]
    ts_col = ROW_TS_SCORE if df[ROW_TS_SCORE].notna().any() else None
    wc_col = TS_WORD_COUNT if TS_WORD_COUNT in df.columns and df[TS_WORD_COUNT].notna().any() else None
    audio_col = COL_AUDIO_SCORE if df[COL_AUDIO_SCORE].notna().any() else None
    snr_col = METRIC_SNR_DB if df[METRIC_SNR_DB].notna().any() else None
    if not param_cols or not (ts_col or wc_col or audio_col or snr_col):
        return None

    rows = []
    for pcol in param_cols:
        pvals = df[pcol].dropna()
        if pvals.nunique() < 2:
            continue
        step_name, p_name = split_axis(pcol)
        label = f"{STEP_LABEL.get(step_name, step_name)}{GS_AXIS_SEP}{p_name}"
        row = {IMP_COL_PARAMETER: label}
        for metric_col, metric_label in [
            (ts_col, "🎤 Whisper score"),
            (wc_col, "📝 Word count"),
            (audio_col, "🔊 Audio score"),
            (snr_col, "📶 SNR"),
        ]:
            if metric_col and metric_col in df.columns:
                shared = df[[pcol, metric_col]].dropna()
                if len(shared) >= 3 and shared[metric_col].std() > 0:
                    corr = shared[pcol].corr(shared[metric_col])
                    row[metric_label] = round(float(corr), 3)
        rows.append(row)

    if not rows:
        return None
    imp_df = pd.DataFrame(rows).set_index(IMP_COL_PARAMETER)
    if not list(imp_df.columns):
        return None
    imp_df[IMP_COL_AVG_ABS] = imp_df.abs().mean(axis=1)
    return imp_df
