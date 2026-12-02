import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from display_formats import exc_str
from processing import (
    load_sample,
    to_wav_bytes,
)
from audio_quality import (
    band_note,
    best_speech_window,
    compute_metrics,
    fmt_lufs,
    LUFS_HELP,
    METRIC_CLIPPING_SAMPLES,
    METRIC_LUFS,
    METRIC_PEAK_DB,
    PEAK_QUIET,
)
from display_formats import fmt_dbfs, fmt_duration, fmt_position
from transcription_scoring import (
    quick_transcribe,
    NO_SPEECH_MARKER,
    QUICK_PARAM_MODEL_NAME,
)
from model_catalog import FW_PIP_INSTALL, FW_PKG_NAME, OW_PIP_INSTALL, OW_PKG_NAME

from pipeline_settings import (
    SAMPLE_DEFAULT_DURATION_S,
    SAMPLE_DEFAULT_START_S,
    SAMPLE_DURATION_KEY,
    SAMPLE_MAX_S,
    SAMPLE_MIN_S,
    SAMPLE_START_KEY,
    SAMPLE_START_MAX_FALLBACK_S,
    SAMPLE_STEP_S,
)

import demo  # noqa: E402
from widgets import (
    suite_page_config,
    FILE_DURATION_KEY,
    LOAD_SAMPLE_SPINNER,
    audio_file_metrics,
    audio_file_picker,
    cached_envelope,
    dep_gate,
    guarded_run,
    RUN_FAILED,
    load_audio_or_stop,
    require_audio_file,
    signature_default,
    stash_result,
    stashed_result,
    suite_header,
)
from chart_kit import (
    HIGHLIGHT_ORANGE,
    interval_selection,
    interval_x_range,
    overlay_band,
    overlay_text,
    waveform_overview_chart,
)
from result_render import (
    CELL_KEY_HELP,
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    audio_preview,
    quality_cells,
)

_QUICK_MODEL = signature_default(quick_transcribe, QUICK_PARAM_MODEL_NAME)

SHOW_PREVIEW_KEY = "sample_show_preview"
PREVIEW_POS_KEY = "sample_preview_key"

SEEK_APPLIED_KEY = "sample_seek_applied"

ROUGH_TRANSCRIPT_KEY = "sample_rough_transcript"
ROUGH_TEXT = "text"


def _apply_wave_selection(x_range, *, duration_s: float, total_s: float) -> bool:
    if x_range is None:
        return False
    fingerprint = f"{x_range[0]:.6f}_{x_range[1]:.6f}_{duration_s:.1f}"
    if st.session_state.get(SEEK_APPLIED_KEY) == fingerprint:
        return False
    st.session_state[SEEK_APPLIED_KEY] = fingerprint
    st.session_state[SAMPLE_START_KEY] = min(
        max(x_range[0], 0.0), max(0.0, total_s - duration_s)
    )
    return True

suite_page_config("Sample Explorer", "🔍")

with st.sidebar:
    suite_header()

    audio_file_picker()

    st.divider()

    st.subheader("🪟 Sample window")
    sample_start = st.slider(
        "Start offset (s)",
        min_value=0.0,
        max_value=st.session_state.get(FILE_DURATION_KEY, SAMPLE_START_MAX_FALLBACK_S),
        value=float(st.session_state.get(SAMPLE_START_KEY, SAMPLE_DEFAULT_START_S)),
        help="Move to a section with speech. Watch the orange highlight on the waveform.",
    )
    sample_duration = st.slider(
        "Duration (s)",
        min_value=SAMPLE_MIN_S,
        max_value=SAMPLE_MAX_S,
        value=float(st.session_state.get(SAMPLE_DURATION_KEY, SAMPLE_DEFAULT_DURATION_S)),
        step=SAMPLE_STEP_S,
    )

    st.session_state[SAMPLE_START_KEY] = sample_start
    st.session_state[SAMPLE_DURATION_KEY] = sample_duration

    st.divider()
    st.caption("Settings carry over to **Preprocessing Lab** and **Transcribe** →")

st.title("🔍 Sample Explorer")
st.caption("Find a representative section · verify it has speech · confirm the speakers")

audio_path_val = require_audio_file()
path = Path(audio_path_val)
total_duration, _file_sr, _file_channels = audio_file_metrics(audio_path_val)

actual_start = min(sample_start, max(0.0, total_duration - SAMPLE_MIN_S))
actual_end   = min(actual_start + sample_duration, total_duration)
actual_dur   = actual_end - actual_start

st.divider()

head_col, jump_col = st.columns([4, 1])
with head_col:
    st.subheader("Full recording waveform")
with jump_col:
    jump_speech = st.button(
        "⤓ Jump to speech",
        width="stretch",
        help="Scans the waveform for the window (of the chosen duration) with the most speech — "
             "envelope points above the noise floor, the same rule the audio analysis applies — "
             "and moves the sample window there. The sidebar sliders still fine-tune.",
    )
st.caption(
    "Blue = amplitude over time. "
    "**Orange box = selected sample window.** "
    "High peaks = speech. Flat = silence or setup noise. "
    "Click or drag on the waveform to move the box there; "
    "drag *Start offset* in the sidebar to fine-tune."
)

try:
    times, rms, _, _ = cached_envelope(audio_path_val)

    if jump_speech:
        st.session_state[SAMPLE_START_KEY] = min(
            best_speech_window(times, rms, sample_duration),
            max(0.0, total_duration - sample_duration),
        )
        st.rerun()

    highlight = overlay_band(
        x=(float(actual_start), float(actual_end)),
        color=HIGHLIGHT_ORANGE, opacity=0.35,
    )
    WINDOW_KEY_X = "x"
    WINDOW_KEY_Y = "y"
    WINDOW_KEY_TEXT = "text"
    label = overlay_text(
        pd.DataFrame({
            WINDOW_KEY_X: [(actual_start + actual_end) / 2.0],
            WINDOW_KEY_Y: [float(rms.max()) * 1.08],
            WINDOW_KEY_TEXT: [f"▶ {fmt_position(actual_start, actual_end)} ({fmt_duration(actual_dur)})"],
        }),
        WINDOW_KEY_X, y=WINDOW_KEY_Y, text=f"{WINDOW_KEY_TEXT}:N", dy=0, size=12,
    )

    wave_event = st.altair_chart(
        waveform_overview_chart(
            times, rms,
            total=total_duration,
            y_domain=(0.0, float(rms.max()) * 1.2),
            y_labels=False,
            height=140,
            overlays=[highlight, label],
        ).add_params(interval_selection()),
        on_select="rerun",
        width="stretch",
    )

    if _apply_wave_selection(
        interval_x_range(wave_event.selection),
        duration_s=sample_duration, total_s=total_duration,
    ):
        st.rerun()

except Exception as exc:
    st.warning(f"Could not render waveform: {exc_str(exc)}")

st.divider()

st.subheader("Preview original sample")
st.caption(
    "Listen to the unprocessed clip to verify it contains clear speech "
    "from the right participants — before spending time on preprocessing comparisons."
)

col_prev, col_tran = st.columns(2)

@st.cache_data(show_spinner=LOAD_SAMPLE_SPINNER)
def _load_sample_cached(p: str, start: float, dur: float) -> tuple[np.ndarray, int]:
    return load_sample(p, start, dur)

with col_prev:
    if st.button("▶  Preview original sample", width="stretch", type="primary"):
        st.session_state[SHOW_PREVIEW_KEY] = True
        st.session_state[PREVIEW_POS_KEY] = f"{actual_start:.1f}_{actual_dur:.1f}"

with col_tran:
    run_transcript = st.button("📝  Rough transcript of this sample", width="stretch",
         help=f"Uses Whisper {_QUICK_MODEL} (small download). Shows you roughly what is being said — "
         "enough to confirm you have the right section. "
         f"Requires: {FW_PIP_INSTALL} (or {OW_PIP_INSTALL})",)

preview_key = f"{actual_start:.1f}_{actual_dur:.1f}"
if st.session_state.get(SHOW_PREVIEW_KEY) and st.session_state.get(PREVIEW_POS_KEY) == preview_key:
    preview_audio, preview_sr = load_audio_or_stop(
        lambda: _load_sample_cached(audio_path_val, actual_start, actual_dur),
        stop=False,
    )
    if preview_audio is not None:
        metrics_orig = compute_metrics(preview_audio, preview_sr, with_lufs=True)

        peak_c, snr_c, clip_c = quality_cells(metrics_orig)
        audio_preview([
            {CELL_KEY_LABEL: "Duration", CELL_KEY_VALUE: fmt_duration(len(preview_audio) / preview_sr)},
            peak_c, snr_c, clip_c,
            {CELL_KEY_LABEL: "Loudness", CELL_KEY_VALUE: fmt_lufs(metrics_orig[METRIC_LUFS]),
             CELL_KEY_HELP: LUFS_HELP},
        ], to_wav_bytes(preview_audio, preview_sr))

        if metrics_orig[METRIC_PEAK_DB] < PEAK_QUIET:
            st.warning(
                f"Very quiet: {fmt_dbfs(metrics_orig[METRIC_PEAK_DB])}. "
                "This is normal for a dynamic microphone — normalization will bring it up. "
                "Proceed to Preprocessing Lab."
            )
        elif metrics_orig[METRIC_CLIPPING_SAMPLES] > 0:
            st.error(
                f"⚠ {metrics_orig[METRIC_CLIPPING_SAMPLES]} clipped samples — "
                "lower the input gain and re-record if possible."
            )
        else:
            level, note = band_note(metrics_orig)
            getattr(st, level)(note)

_rough_src = f"{audio_path_val}|{preview_key}"
if run_transcript:
    audio_t, sr_t = load_audio_or_stop(
        lambda: _load_sample_cached(audio_path_val, actual_start, actual_dur),
        stop=False,
    )

    if demo.demo_mode():
        audio_t = None
        replay = demo.window_text(audio_path_val, _QUICK_MODEL,
                                  actual_start, actual_start + actual_dur)
        if replay is None:
            st.info("The demo server runs no model. A rough transcript of your own "
                    "recording works in a local install.")
        else:
            stash_result(ROUGH_TRANSCRIPT_KEY, _rough_src, {ROUGH_TEXT: replay})
            st.caption(f"🎈 {demo.REPLAY_NOTE}")
    if audio_t is not None:
        result = guarded_run(
            lambda: quick_transcribe(audio_t, sr_t),
            spinner=f"Running Whisper {_QUICK_MODEL} (30–60 s first run while model downloads)…",
            error="Transcription error",
        )
        if result is not RUN_FAILED:
            if result is None:
                dep_gate(
                    False,
                    message="No Whisper engine installed — rough transcript needs "
                            f"{FW_PKG_NAME} or {OW_PKG_NAME}.",
                    install=FW_PIP_INSTALL,
                )
            else:
                stash_result(ROUGH_TRANSCRIPT_KEY, _rough_src, {ROUGH_TEXT: result})

rough = stashed_result(ROUGH_TRANSCRIPT_KEY, _rough_src)
if rough is not None:
    st.subheader(f"Rough transcript (Whisper {_QUICK_MODEL})")
    st.markdown(
        "> " + rough[ROUGH_TEXT].replace("\n", "\n> ")
        if rough[ROUGH_TEXT] else f"> *{NO_SPEECH_MARKER.strip('[]')}*"
    )
    st.caption(
        f"Whisper {_QUICK_MODEL} has low accuracy — this is only for sanity-checking "
        "that the right section is selected. The actual transcription in step 3 "
        "uses a much better model."
    )

st.divider()

st.info(
    "When you've found a good sample → go to **2 · Preprocessing Lab** "
    "to compare all preprocessing combinations on this exact clip."
)
