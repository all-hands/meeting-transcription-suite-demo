import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
import demo
from display_formats import exc_str
from processing import (
    PRESETS,
    AXIS_NOISE_PROFILE_SEC,
    STEP_LABEL,
    STEP_NR,
    DB_EPS,
    linear_to_db,
    load_noise_prefix,
    load_sample,
    to_wav_bytes,
)
from audio_quality import (
    METRIC_CLIPPING_SAMPLES,
    METRIC_NEAR_SILENCE,
    METRIC_PEAK_DB,
    METRIC_SNR_DB,
    noise_profile_has_speech,
)
from display_formats import (
    PEAK_GOOD,
    PEAK_GOOD_LO,
    PEAK_GOOD_HI,
    fmt_duration,
    fmt_position,
    fmt_dbfs,
    fmt_db,
    fmt_pct,
    fmt_score,
)
from transcription_scoring import (
    release_fw_models,
    TS_AVG_CONFIDENCE,
    TS_NO_SPEECH_RATIO,
    TS_SCORE,
    TS_WORD_COUNT,
    TS_TEXT_FULL,
)
from window_scoring import (WIN_KEY_CHAIN_ERROR, WIN_KEY_METRICS,
                            WIN_KEY_PROCESSED, WIN_KEY_RAW_METRICS, WIN_KEY_TS,
                            WIN_KEY_WHISPER_ERROR, evaluate_window)

from pipeline_settings import (KEY_NR_PROFILE, SAMPLE_DEFAULT_DURATION_S,
                               SAMPLE_MAX_S, SAMPLE_MIN_S, SAMPLE_STEP_S,
                               PipelineSettings, scalar_slider)

from widgets import (
    suite_page_config,
    audio_file_picker,
    cached_envelope,
    progress_run,
    labeled_selectbox,
    preset_selectbox,
    require_audio_file,
    REQUIRE_LEVEL_INFO,
    stash_result,
    stashed_result,
    suite_header,
    score_or_error,
    whisper_language_input,
    whisper_model_select,
)
from chart_kit import (
    GOOD_GREEN,
    WARN_AMBER,
    MUTED_GREY,
    WORDS_BAR_VIOLET,
    CONF_LINE_VIOLET,
    SCORE_PINK,
    overlay_band,
    overlay_rule,
    overlay_text,
    waveform_overview_chart,
)
from result_render import (
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    audio_preview,
    diff_grid,
    ts_diff_entry,
    ts_stat_cells,
    quality_cells,
)

N_CLIPS_DEFAULT = 10

N_ANCHORS_DEFAULT = 10

RUN_STASH_KEY = "_cc_run"
ROW_TS = "ts"
ROW_CLIP         = "clip"
ROW_START        = "start"
ROW_END          = "end"
ROW_ERROR        = "error"
ROW_AUDIO        = "audio"
ROW_METRICS      = "metrics"
ROW_RAW_METRICS  = "raw_metrics"
ROW_PARAMS       = "params"
ROW_CHAIN_ERROR  = "chain_error"
ROW_WHISPER_ERROR = "whisper_error"
RUN_RESULTS_KEY  = "results"
RUN_PRESET_KEY   = "preset"
RUN_CLIP_DUR_KEY = "clip_dur"
RUN_NR_SPEECH_KEY = "nr_speech"

COL_CLIP       = "Clip"
COL_START_S    = "Start (s)"
COL_PEAK       = "Peak"
COL_SNR        = "SNR"
COL_CLIP_FLAG  = "Clip flag"
COL_NEAR_SIL   = "Near sil."
COL_RAW_SNR    = "Raw SNR"
COL_WORDS      = "Words"
COL_CONF       = "Conf"
COL_SCORE      = "🎤 Score"
COL_NO_SPEECH  = "No-speech"
COL_TYPE       = "type"
COL_DB         = "dB"
COL_CONF_PCT   = "Conf_pct"
STRIP_SCORE    = "score"
STRIP_LABEL    = "label"
ANCH_KEY_TIME_S = "time_s"
ANCH_KEY_LABEL  = "label"

suite_page_config("Consistency Check", "🔁")

st.title("🔁 Consistency Check")
st.caption(
    "Check that your tuned preprocessing settings work well across the full recording, "
    "not just the single sample you optimised on."
)

with st.sidebar:
    suite_header("🔁 Consistency Check",
                 "Do the tuned settings hold across the whole recording?")
    st.header("🎙 Recording")
    audio_path = audio_file_picker(label=None, input_key="cc_path",
                                   browse_key="cc_browse")

    st.divider()
    st.header("⚙ Clip settings")
    _clip_default, _n_default = ((demo.DEMO_CLIP_S, demo.DEMO_N_CLIPS) if demo.demo_mode()
                                 else (int(SAMPLE_DEFAULT_DURATION_S), N_CLIPS_DEFAULT))
    clip_duration = st.slider(
        "Clip duration (s)", int(SAMPLE_MIN_S), int(SAMPLE_MAX_S), _clip_default, int(SAMPLE_STEP_S),
        help=f"Length of each of the {N_CLIPS_DEFAULT} consecutive test clips.",
    )
    n_clips = st.slider(
        "Number of consecutive clips", 3, 20, _n_default,
        help="How many clips to test starting from the selected anchor.",
    )
    n_anchors = st.slider(
        "Random anchors shown on timeline", 3, 20, N_ANCHORS_DEFAULT,
        help="How many random start positions to mark on the waveform.",
    )
    anchor_seed = st.number_input(
        "Random seed", min_value=0, max_value=9999, value=42,
        help="Change to get a different set of random anchor positions.",
    )

    st.divider()
    st.header("🎤 Transcription")
    run_whisper = st.checkbox(
        "Transcribe each clip with Whisper", value=not demo.demo_mode(),
        disabled=demo.demo_mode(),
        help="The demo server runs no model; this works in a local install."
             if demo.demo_mode() else None)
    whisper_model = whisper_model_select(st, key="cc_whisper_model")
    whisper_lang = whisper_language_input(st, key="cc_whisper_language")

    st.divider()
    st.header("🔧 Preprocessing")
    _settings      = PipelineSettings.load()
    nr_profile_cc = scalar_slider(
        KEY_NR_PROFILE, "Noise profile (s)", use_session=False,
        help="First N seconds used as silence/noise profile for NR.",
    )
    chosen_preset = preset_selectbox("Preset", key="cc_preset")
    chosen_steps   = PRESETS[chosen_preset]
    merged = _settings.merged_params()
    params_cc: dict = {step: merged[step] for step in chosen_steps}
    if STEP_NR in params_cc:
        params_cc[STEP_NR][AXIS_NOISE_PROFILE_SEC] = nr_profile_cc

    st.caption(
        f"Preset: **{chosen_preset}**  \n"
        f"Steps: {' → '.join(STEP_LABEL.get(s, s) for s in chosen_steps) or 'none'}"
    )

audio_path = require_audio_file(level=REQUIRE_LEVEL_INFO)

times, rms_env, _sr_env, total_dur = cached_envelope(audio_path)
rms_db_env = linear_to_db(rms_env + DB_EPS)

max_anchor_start = max(0.0, total_dur - clip_duration * n_clips)
if max_anchor_start < clip_duration:
    st.warning(
        f"Recording is only {fmt_duration(total_dur)} long — "
        f"not enough room for {n_clips} × {fmt_duration(clip_duration)} clips "
        f"from a random anchor. Reduce n_clips or clip_duration."
    )
    st.stop()

rng = np.random.default_rng(int(anchor_seed))
anchors_sec = sorted(rng.uniform(0, max_anchor_start, n_anchors).tolist())

st.subheader("📻 Full recording waveform")
st.caption(
    f"Total duration: **{fmt_duration(total_dur)}** · "
    f"{n_anchors} random anchors marked. Click an anchor time below to start a run."
)

anc_df = pd.DataFrame({ANCH_KEY_TIME_S: anchors_sec,
                       ANCH_KEY_LABEL: [f"A{i+1}" for i in range(len(anchors_sec))]})
anchor_rules = overlay_rule(anc_df, ANCH_KEY_TIME_S,
                            tooltip=[f"{ANCH_KEY_LABEL}:N", f"{ANCH_KEY_TIME_S}:Q"])
anchor_text = overlay_text(anc_df, ANCH_KEY_TIME_S, text=f"{ANCH_KEY_LABEL}:N")

st.subheader("🎯 Select a start position")
cc1, cc2 = st.columns([2, 1])

anchor_items = list(enumerate(anchors_sec))
with cc1:
    sel_anchor = labeled_selectbox(
        "Random anchor",
        anchor_items,
        label_fn=lambda a: f"A{a[0]+1}  ({fmt_duration(a[1])})",
        key="cc_anchor_sel",
    )
custom_start = cc2.number_input(
    "Or type a start time (s)",
    min_value=0.0, max_value=float(max_anchor_start),
    value=float(sel_anchor[1]),
    step=1.0,
    key="cc_custom_start",
)
start_sec = custom_start

span_end = start_sec + clip_duration * n_clips
st.caption(
    f"Will process **{n_clips} clips** of **{fmt_duration(clip_duration)}** each · "
    f"span: {fmt_position(start_sec)} → {fmt_position(min(span_end, total_dur))} "
f"({fmt_duration(min(span_end, total_dur) - start_sec)} of audio)"
)

span_box = overlay_band(x=(start_sec, min(span_end, total_dur)))
clips_df = pd.DataFrame({
    ROW_START: [start_sec + i * clip_duration for i in range(n_clips)
                if start_sec + i * clip_duration < total_dur],
})
clips_df[ROW_END]         = (clips_df[ROW_START] + clip_duration).clip(upper=total_dur)
clips_df[ANCH_KEY_LABEL]  = [f"C{i+1}" for i in range(len(clips_df))]
clip_rules = overlay_rule(
    clips_df, ROW_START, color=GOOD_GREEN, width=1, dash=(2, 2),
    tooltip=[f"{ANCH_KEY_LABEL}:N", f"{ROW_START}:Q"],
)
clip_labels_chart = overlay_text(
    clips_df, ROW_START, text=f"{ANCH_KEY_LABEL}:N", color=GOOD_GREEN, dy=10, size=9, bold=False,
)
st.altair_chart(
    waveform_overview_chart(
        times, rms_db_env,
        y_domain=(-70, 0),
        y_title="RMS (dBFS)",
        height=160,
        overlays=[anchor_rules, anchor_text, span_box, clip_rules, clip_labels_chart],
    ),
    width="stretch",
)

if st.button(f"▶ Process {n_clips} clips from {fmt_position(start_sec)}",
type="primary", width="stretch", key="cc_run",):
    all_clip_results = []
    try:
        with progress_run("Processing clips") as prog:
            noise_prefix = load_noise_prefix(audio_path, nr_profile_cc)
            nr_profile_speech = noise_profile_has_speech(noise_prefix, _sr_env)

            for ci in range(n_clips):
                clip_start = start_sec + ci * clip_duration
                if clip_start >= total_dur:
                    break

                prog.update(
                    ci + 1, n_clips,
                    text=f"Clip {ci+1}/{n_clips}  ({fmt_position(clip_start, clip_start+clip_duration)})…",
                )

                try:
                    raw, sr_c = load_sample(audio_path, clip_start, clip_duration)
                except Exception as exc:
                    all_clip_results.append({
                        ROW_CLIP: ci + 1, ROW_START: clip_start, ROW_ERROR: exc_str(exc)
                    })
                    continue

                win = evaluate_window(
                    raw, noise_prefix=noise_prefix, sr=sr_c, steps=chosen_steps,
                    params=params_cc,
                    score=(score_or_error if run_whisper else None),
                    language=whisper_lang, model_name=whisper_model,
                    compute_raw_metrics=True,
                    score_fallback=True,
                )

                all_clip_results.append({
                    ROW_CLIP:     ci + 1,
                    ROW_START:    clip_start,
                    ROW_END:      min(clip_start + clip_duration, total_dur),
                    ROW_AUDIO:    to_wav_bytes(win[WIN_KEY_PROCESSED], sr_c),
                    ROW_METRICS:  win[WIN_KEY_METRICS],
                    ROW_RAW_METRICS: win[WIN_KEY_RAW_METRICS],
                    ROW_TS:       win[WIN_KEY_TS],
                    ROW_PARAMS:   params_cc,
                    ROW_CHAIN_ERROR: win[WIN_KEY_CHAIN_ERROR],
                    ROW_WHISPER_ERROR: win[WIN_KEY_WHISPER_ERROR],
                })
    finally:
        if run_whisper:
            release_fw_models()

    stash_result(RUN_STASH_KEY, audio_path, {
        RUN_RESULTS_KEY:  all_clip_results,
        RUN_PRESET_KEY:   chosen_preset,
        RUN_CLIP_DUR_KEY: clip_duration,
        RUN_NR_SPEECH_KEY: nr_profile_speech,
    })
    st.rerun()

cc_run = stashed_result(RUN_STASH_KEY, audio_path) or {}
cc_results  = cc_run.get(RUN_RESULTS_KEY, [])
cc_preset   = cc_run.get(RUN_PRESET_KEY, "")
cc_duration = cc_run.get(RUN_CLIP_DUR_KEY, clip_duration)

if not cc_results:
    st.info("Select an anchor and click **▶ Process** to run the consistency check.")
    st.stop()

valid = [r for r in cc_results if ROW_ERROR not in r]
_load_fails = [r for r in cc_results if ROW_ERROR in r]
if _load_fails:
    st.error(
        f"Could not load {len(_load_fails)} of {len(cc_results)} clips — "
        "they are excluded from the results below. "
        f"First error (clip C{_load_fails[0][ROW_CLIP]}): {_load_fails[0][ROW_ERROR]}"
    )
_chain_fails = [r for r in valid if r.get(ROW_CHAIN_ERROR)]
if _chain_fails:
    _names = ", ".join(f"C{r[ROW_CLIP]}" for r in _chain_fails)
    st.error(
        f"Preprocessing chain failed for {_names} — those clips show RAW "
        f"audio. First error: {_chain_fails[0][ROW_CHAIN_ERROR]}"
    )
_whisper_fails = [r for r in valid if r.get(ROW_WHISPER_ERROR)]
if _whisper_fails and not any(r.get(ROW_TS) for r in valid):
    st.warning(
        "Whisper failed on every clip "
        f"(first error: {_whisper_fails[0][ROW_WHISPER_ERROR]}) — "
        "charts below describe audio only."
    )
if cc_run.get(RUN_NR_SPEECH_KEY):
    st.warning(
        f"🔊 **Noise profile contains speech** — the first {fmt_duration(nr_profile_cc)} "
        "of the file (the NR noise profile) is not silence, so NR profiled that "
        "speech as noise. Lower **Noise profile (s)** in the sidebar or pick a "
        "preset without NR."
    )
if not valid:
    st.error("All clips failed to process — check the file path and settings.")
    st.stop()

st.divider()
st.subheader(f"📊 Results — {len(valid)} clips · preset «{cc_preset}»")

rows = []
for r in valid:
    m  = r[ROW_METRICS]
    rm = r[ROW_RAW_METRICS]
    ts = r.get(ROW_TS) or {}
    rows.append({
        COL_CLIP:      r[ROW_CLIP],
        COL_START_S:   r[ROW_START],
        COL_PEAK:      m[METRIC_PEAK_DB],
        COL_SNR:       m[METRIC_SNR_DB],
        COL_CLIP_FLAG: m[METRIC_CLIPPING_SAMPLES],
        COL_NEAR_SIL:  m.get(METRIC_NEAR_SILENCE, False),
        COL_RAW_SNR:   rm[METRIC_SNR_DB],
        COL_WORDS:     ts.get(TS_WORD_COUNT),
        COL_CONF:      ts.get(TS_AVG_CONFIDENCE),
        COL_SCORE:     ts.get(TS_SCORE),
        COL_NO_SPEECH: ts.get(TS_NO_SPEECH_RATIO),
    })
sum_df = pd.DataFrame(rows)

chart_row1_c1, chart_row1_c2 = st.columns(2)

with chart_row1_c1:
    peak_df = sum_df[[COL_CLIP, COL_PEAK]].copy()
    peak_chart = (
        alt.Chart(peak_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(f"{COL_CLIP}:O", title="Clip #"),
            y=alt.Y(f"{COL_PEAK}:Q", title="Peak (dBFS)", scale=alt.Scale(domain=[-20, 0])),
            color=alt.condition(
                f"(datum.{COL_PEAK} >= {PEAK_GOOD_LO}) && (datum.{COL_PEAK} <= {PEAK_GOOD_HI})",
                alt.value(GOOD_GREEN), alt.value(WARN_AMBER),
            ),
            tooltip=[f"{COL_CLIP}:O", f"{COL_PEAK}:Q"],
        )
        .properties(title="Peak level per clip", height=200)
    )
    band = overlay_band(y=PEAK_GOOD)
    st.altair_chart(band + peak_chart, width="stretch")

with chart_row1_c2:
    snr_df = sum_df[[COL_CLIP, COL_SNR, COL_RAW_SNR]].melt(COL_CLIP, var_name=COL_TYPE, value_name=COL_DB)
    snr_chart = (
        alt.Chart(snr_df).mark_line(point=True)
        .encode(
            x=alt.X(f"{COL_CLIP}:O", title="Clip #"),
            y=alt.Y(f"{COL_DB}:Q", title="SNR (dB)"),
            color=alt.Color(f"{COL_TYPE}:N", scale=alt.Scale(
                domain=[COL_SNR, COL_RAW_SNR], range=[GOOD_GREEN, MUTED_GREY]
            )),
            tooltip=[f"{COL_CLIP}:O", f"{COL_TYPE}:N", f"{COL_DB}:Q"],
        )
        .properties(title="SNR: processed (green) vs raw (grey)", height=200)
    )
    st.altair_chart(snr_chart, width="stretch")

if any(r.get(ROW_TS) for r in valid):
    st.markdown("---")
    chart_row2_c1, chart_row2_c2, chart_row2_c3 = st.columns(3)

    with chart_row2_c1:
        wc_df = sum_df[[COL_CLIP, COL_WORDS]].dropna()
        wc_chart = (
            alt.Chart(wc_df).mark_bar(color=WORDS_BAR_VIOLET, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(f"{COL_CLIP}:O", title="Clip #"),
                y=alt.Y(f"{COL_WORDS}:Q", title="Words recognised"),
                tooltip=[f"{COL_CLIP}:O", f"{COL_WORDS}:Q"],
            )
            .properties(title="Word count per clip", height=200)
        )
        avg_wc = wc_df[COL_WORDS].mean()
        AVG_KEY_Y = "y"
        avg_rule = overlay_rule(pd.DataFrame({AVG_KEY_Y: [avg_wc]}), AVG_KEY_Y, axis="y")
        st.altair_chart(wc_chart + avg_rule, width="stretch")

    with chart_row2_c2:
        conf_df = sum_df[[COL_CLIP, COL_CONF]].dropna()
        conf_df[COL_CONF_PCT] = conf_df[COL_CONF] * 100
        conf_chart = (
            alt.Chart(conf_df).mark_line(point=True, color=CONF_LINE_VIOLET)
            .encode(
                x=alt.X(f"{COL_CLIP}:O", title="Clip #"),
                y=alt.Y(f"{COL_CONF_PCT}:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=[f"{COL_CLIP}:O", f"{COL_CONF_PCT}:Q"],
            )
            .properties(title="Whisper confidence per clip", height=200)
        )
        st.altair_chart(conf_chart, width="stretch")

    with chart_row2_c3:
        score_df = sum_df[[COL_CLIP, COL_SCORE]].dropna()
        score_chart = (
            alt.Chart(score_df).mark_area(opacity=0.5, color=SCORE_PINK,
                                          line={"color": SCORE_PINK, "strokeWidth": 2})
            .encode(
                x=alt.X(f"{COL_CLIP}:O", title="Clip #"),
                y=alt.Y(f"{COL_SCORE}:Q", title="Whisper score"),
                tooltip=[f"{COL_CLIP}:O", f"{COL_SCORE}:Q"],
            )
            .properties(title="Whisper score per clip (words × conf)", height=200)
        )
        st.altair_chart(score_chart, width="stretch")

    st.markdown("**Score colour-strip along recording timeline:**")
    strip_df = pd.DataFrame({
        ROW_START: [r[ROW_START] for r in valid if r.get(ROW_TS)],
        ROW_END:   [r[ROW_END]   for r in valid if r.get(ROW_TS)],
        STRIP_SCORE: [r[ROW_TS][TS_SCORE] for r in valid if r.get(ROW_TS)],
        STRIP_LABEL: [f"C{r[ROW_CLIP]}" for r in valid if r.get(ROW_TS)],
    })
    if not strip_df.empty:
        strip_chart = (
            alt.Chart(strip_df)
            .mark_rect(height=40)
            .encode(
                x=alt.X(f"{ROW_START}:Q", title="Time (s)"),
                x2=f"{ROW_END}:Q",
                color=alt.Color(f"{STRIP_SCORE}:Q", scale=alt.Scale(scheme="redyellowgreen"),
                                legend=alt.Legend(title="Score")),
                tooltip=[f"{STRIP_LABEL}:N", f"{ROW_START}:Q", f"{ROW_END}:Q", f"{STRIP_SCORE}:Q"],
            )
            .properties(height=60)
        )
        st.altair_chart(strip_chart, width="stretch")

with st.expander("📋 Full metrics table", expanded=False):
    _table = sum_df.dropna(axis="columns", how="all")
    st.dataframe(_table.style.format(
        {c: f for c, f in {COL_PEAK: fmt_dbfs, COL_SNR: fmt_db, COL_RAW_SNR: fmt_db,
                           COL_CONF: fmt_pct, COL_SCORE: fmt_score}.items()
         if c in _table.columns},
        na_rep="—",
    ))

st.divider()
st.markdown("#### 🎧 Listen to any clip")
if valid:
    play_idx = st.slider("Clip to preview", 1, len(valid), 1, key="cc_play_idx")
    r_play = valid[play_idx - 1]
    p_m = r_play[ROW_METRICS]
    p_ts = r_play.get(ROW_TS) or {}
    peak_c, _, _ = quality_cells(p_m)
    audio_preview([
        {CELL_KEY_LABEL: "Clip", CELL_KEY_VALUE: f"C{r_play[ROW_CLIP]}"},
        {CELL_KEY_LABEL: "Start", CELL_KEY_VALUE: fmt_position(r_play[ROW_START])},
        peak_c,
        *ts_stat_cells(p_ts),
    ], r_play[ROW_AUDIO], transcript=p_ts.get(TS_TEXT_FULL) or None)

clips_with_text = [r for r in valid if (r.get(ROW_TS) or {}).get(TS_TEXT_FULL)]
if len(clips_with_text) >= 2:
    st.divider()
    st.markdown("#### 📄 Transcription diff across clips")
    diff_grid(
        [
            ts_diff_entry(
                f"C{r[ROW_CLIP]} ({fmt_duration(r[ROW_START])}–{fmt_duration(r[ROW_END])})", r[ROW_TS],
                score=r[ROW_TS][TS_SCORE],
                ref_label=f"C{r[ROW_CLIP]}  {fmt_duration(r[ROW_START])}",
            )
            for r in clips_with_text
        ],
        key="cc_diff_ref",
        select_label="Reference clip",
    )
