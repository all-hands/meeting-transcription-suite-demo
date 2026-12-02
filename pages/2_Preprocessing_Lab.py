import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from processing import (
    PRESET_COUNT,
    PRESETS,
    apply_chain_with_noise_prefix,
    TranscribeSpec,
    STEP_GATE,
    STEP_LABEL,
    STEP_NORM,
    STEP_NR,
    to_wav_bytes,
    load_bench_sample,
    load_noise_prefix,
    load_sample,
)
from audio_quality import (
    AUTO_GATE_HEADROOM_DB,
    CLIP_PENALTY,
    PEAK_SCORE_MAX,
    SNR_SCORE_MAX,
    METRIC_CLIPPING_SAMPLES,
    METRIC_LUFS,
    METRIC_NEAR_SILENCE,
    METRIC_NOISE_FLOOR_DB,
    METRIC_SPEECH_RATIO,
    METRIC_HAS_HUM,
    METRIC_HUM_HZ,
    METRIC_ISSUES,
    METRIC_GOOD,
    METRIC_AUTO_GATE_THRESHOLD,
    METRIC_RECOMMENDED_PRESET,
    METRIC_RECOMMENDED_REASON,
    METRIC_PEAK_DB,
    METRIC_SNR_DB,
    METRIC_ERROR,
    LUFS_HELP,
    clip_mark,
    fmt_lufs,
    peak_mark,
    snr_mark,
    analyze_audio,
    compute_metrics,
    noise_profile_has_speech,
    metrics_cells,
    optimize_pipeline,
    VERDICT_ICON,
    MARK_OK,
    MARK_OKISH,
    band_note,
    verdict,
)
from display_formats import (
    fmt_db,
    fmt_dbfs,
    fmt_duration,
    fmt_hz,
    fmt_pct,
    fmt_position,
)
from format_converter import WAV_MIME
from result_render import chain_failed_warning
from result_render import (
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    download_one,
    download_row,
)
from grid_search_lab import render_grid_section
from pipeline_settings import (KEY_COMP_ATTACK, KEY_COMP_RATIO,
                               KEY_COMP_RELEASE, KEY_COMP_THRESHOLD,
                               KEY_GATE_HOLD, KEY_GATE_THRESHOLD,
                               KEY_HP_CUTOFF, KEY_NORM_TARGET_DB,
                               KEY_NR_PROFILE, KEY_NR_STRENGTH,
                               SAMPLE_DEFAULT_DURATION_S, SAMPLE_DEFAULT_START_S,
                               SAMPLE_DURATION_KEY, SAMPLE_START_KEY,
                               SCALARS, PipelineSettings,
                               scalar_default, scalar_slider)

from widgets import (
    suite_page_config,
    audio_file_picker,
    guarded_run,
    RUN_FAILED,
    load_audio_or_stop,
    preset_selectbox,
    require_audio_file,
    suite_header,
    stash_result,
    stashed_result,
)
from result_render import (
    CELL_KEY_HELP,
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    audio_preview,
    metric_row,
    quality_cells,
)

suite_page_config("Preprocessing Lab", "🧪")

def _apply_best_params(best_p: dict, preset_name: str) -> None:
    best = PipelineSettings(params=best_p).with_preset(preset_name)
    best.save()
    best.apply_scalars_to_session()
    st.session_state[CHOSEN_PRESET_KEY] = preset_name

_KEY_ANALYSIS = "_analysis"
_ANALYSIS_PAYLOAD = "analysis"
_ANALYSIS_NR_SPEECH = "nr_speech"
CHOSEN_PRESET_KEY = "chosen_preset"
_KEY_OPT_RUN = "_opt_run"
_OPT_RUN_RANKING = "ranking"
_KEY_EXPORT_WAV = "_export_wav"
_EXPORT_WAV_AUDIO = "wav"
_EXPORT_WAV_PRESET = "preset"

def _wav_file_name(audio_path: str, preset_name: str) -> str:
    return f"{Path(audio_path).stem}_{preset_name.replace(' ', '-')}.wav"

def _presets_normalizing_before(step: str) -> list[str]:
    return [
        name for name, steps in PRESETS.items()
        if step in steps and STEP_NORM in steps[:steps.index(step)]
    ]

def _standalone_preset(step: str) -> str:
    return next(name for name, steps in PRESETS.items() if steps == [step])

with st.sidebar:
    suite_header()

    audio_file_picker()

    st.divider()
    st.subheader("⚙ Processing parameters")
    st.caption(
        "**Tip:** click *Auto-analyze* first — it calibrates these to your recording."
    )

    slid: dict[str, float] = {}

    with st.expander("🔵 High-pass filter"):
        hp_cutoff = slid[KEY_HP_CUTOFF] = scalar_slider(
            KEY_HP_CUTOFF, "Cutoff (Hz)", cast=int,
            help=f"{fmt_hz(scalar_default(KEY_HP_CUTOFF))} removes rumble and close-mic proximity effect without touching speech.",
        )

    with st.expander("🟢 Normalization"):
        norm_target_db = slid[KEY_NORM_TARGET_DB] = scalar_slider(
            KEY_NORM_TARGET_DB, "Target peak (dBFS)")

    with st.expander("🟡 Dynamic compression"):
        comp_threshold = slid[KEY_COMP_THRESHOLD] = scalar_slider(
            KEY_COMP_THRESHOLD, "Threshold (dBFS)", cast=int)
        comp_ratio = slid[KEY_COMP_RATIO] = scalar_slider(
            KEY_COMP_RATIO, "Ratio")
        comp_attack = slid[KEY_COMP_ATTACK] = scalar_slider(
            KEY_COMP_ATTACK, "Attack (ms)", cast=int)
        comp_release = slid[KEY_COMP_RELEASE] = scalar_slider(
            KEY_COMP_RELEASE, "Release (ms)", cast=int)

    with st.expander("🔇 Noise gate"):
        gate_threshold = slid[KEY_GATE_THRESHOLD] = scalar_slider(
            KEY_GATE_THRESHOLD, "Gate threshold (dBFS)", cast=int,
            help=(
                "**Important:** in multi-step chains "
                f"({' '.join(n.split()[0] for n in _presets_normalizing_before(STEP_GATE))}) "
                "normalize runs FIRST, "
                f"so this threshold acts on the normalized signal (~{fmt_dbfs(scalar_default(KEY_NORM_TARGET_DB))} peak). "
                f"For standalone {_standalone_preset(STEP_GATE)} it acts on the raw quiet signal — "
                "if your recording peaks below this value, you will hear silence. "
                "Click *Auto-analyze* to calibrate automatically."
            ),
        )
        gate_hold = slid[KEY_GATE_HOLD] = scalar_slider(
            KEY_GATE_HOLD, "Hold (ms)", cast=int)

    with st.expander("🎛 Noise reduction"):
        nr_strength = slid[KEY_NR_STRENGTH] = scalar_slider(
            KEY_NR_STRENGTH, "Suppression strength")
        nr_profile = slid[KEY_NR_PROFILE] = scalar_slider(
            KEY_NR_PROFILE, "Noise profile duration (s)",
            help="Seconds from the file start used as noise floor reference. Must be silence.",
        )

    for k, v in slid.items():
        st.session_state[k] = v

_ps = PipelineSettings.load()
_params = _ps.merged_params()
for _key, (_step, _axis) in SCALARS.items():
    _params[_step][_axis] = slid[_key]
_ps.with_params(_params).save()

st.title("🧪 Preprocessing Lab")
st.caption(
    "Auto-analyze → auto-calibrate → compare all presets → pick the best → "
    "everything green"
)

audio_path_val = require_audio_file()

sample_start    = float(st.session_state.get(SAMPLE_START_KEY, SAMPLE_DEFAULT_START_S))
sample_duration = float(st.session_state.get(SAMPLE_DURATION_KEY, SAMPLE_DEFAULT_DURATION_S))

def _load_bench():
    return load_audio_or_stop(
        lambda: load_bench_sample(
            audio_path_val, sample_start, sample_duration, nr_profile)
    )

st.info(
    f"Sample: **{fmt_position(sample_start)} → {fmt_position(sample_start + sample_duration)}** "
    f"({fmt_duration(sample_duration)}) — set in Sample Explorer"
)
st.divider()

st.subheader("Step 1 · Auto-analyze your recording")
st.caption(
    "Diagnoses exactly what's wrong with the raw signal and calibrates all "
    "thresholds to your actual recording level — essential for quiet dynamic-mic recordings."
)

if st.button("🔍 Auto-analyze sample", width="stretch"):
    audio_raw, sr = load_audio_or_stop(
        lambda: load_sample(audio_path_val, sample_start, sample_duration),
        spinner="Analyzing…",
    )

    analysis = analyze_audio(audio_raw, sr)
    nr_speech = noise_profile_has_speech(
        load_noise_prefix(audio_path_val, nr_profile), sr,
        analysis[METRIC_NOISE_FLOOR_DB],
    )
    stash_result(_KEY_ANALYSIS, audio_path_val, {
        _ANALYSIS_PAYLOAD: analysis,
        _ANALYSIS_NR_SPEECH: nr_speech,
    })

    st.session_state[KEY_GATE_THRESHOLD] = int(analysis[METRIC_AUTO_GATE_THRESHOLD])

    st.session_state[CHOSEN_PRESET_KEY] = analysis[METRIC_RECOMMENDED_PRESET]

    st.rerun()

analysis_run = stashed_result(_KEY_ANALYSIS, audio_path_val) or {}
analysis = analysis_run.get(_ANALYSIS_PAYLOAD)
if analysis:
    col_diag, col_rec = st.columns([3, 2])

    with col_diag:
        st.markdown("**Diagnosis**")
        for issue in analysis[METRIC_ISSUES]:
            st.markdown(issue)
        for ok in analysis[METRIC_GOOD]:
            st.markdown(ok)

        peak_c, snr_c, clip_c = quality_cells(analysis)
        metric_row([
            peak_c,
            {CELL_KEY_LABEL: "Noise floor", CELL_KEY_VALUE: fmt_dbfs(analysis[METRIC_NOISE_FLOOR_DB])},
            snr_c,
            {CELL_KEY_LABEL: "Speech", CELL_KEY_VALUE: fmt_pct(analysis[METRIC_SPEECH_RATIO])},
            clip_c,
            {CELL_KEY_LABEL: "Loudness", CELL_KEY_VALUE: fmt_lufs(analysis[METRIC_LUFS]),
             CELL_KEY_HELP: LUFS_HELP},
        ])

    with col_rec:
        st.markdown("**Recommendation**")
        st.success(
            f"**{analysis[METRIC_RECOMMENDED_PRESET]}**\n\n"
            f"{analysis[METRIC_RECOMMENDED_REASON]}"
        )
        st.markdown(
            f"Gate threshold auto-calibrated to "
            f"**{fmt_dbfs(analysis[METRIC_AUTO_GATE_THRESHOLD])}** "
            f"(noise floor {fmt_dbfs(analysis[METRIC_NOISE_FLOOR_DB])} + {fmt_db(AUTO_GATE_HEADROOM_DB)} headroom). "
            "Sidebar slider updated."
        )
        if analysis[METRIC_HAS_HUM]:
            st.warning(
                f"~{fmt_hz(analysis[METRIC_HUM_HZ])} hum detected — "
                "high-pass filter will remove it"
            )

    if analysis_run.get(_ANALYSIS_NR_SPEECH):
        st.warning(
            f"🔊 **Noise profile contains speech** — the first {fmt_duration(nr_profile)} "
            "of the file (the NR noise-profile window) is not silence. NR presets "
            "profile that speech as noise and mangle the audio — lower "
            "**Noise profile duration** in the sidebar, or use a preset without NR."
        )

st.divider()

st.subheader(f"Step 2 · Auto-optimize: run all {PRESET_COUNT} presets, ranked by quality")
st.caption(
    "Runs every preset, scores each by SNR + peak level, and shows them ranked "
    "best-first. Green = good for transcription. The top result is pre-selected."
)

if st.button(f"⚡ Auto-optimize (run + rank all {PRESET_COUNT})", type="primary", width="stretch"):
    audio_raw, noise_prefix, sr = _load_bench()

    ranking = guarded_run(
        lambda: optimize_pipeline(audio_raw, noise_prefix, sr, _params),
        spinner=f"Running all {PRESET_COUNT} presets and ranking…",
        error="Auto-optimize failed",
        stop=True,
    )

    stash_result(_KEY_OPT_RUN, audio_path_val, {_OPT_RUN_RANKING: ranking})

    if ranking:
        best_name, best_score, best_m = ranking[0]

        PipelineSettings.load().with_preset(best_name).save()
        st.session_state[CHOSEN_PRESET_KEY] = best_name

    st.rerun()

opt_run = stashed_result(_KEY_OPT_RUN, audio_path_val) or {}
ranking = opt_run.get(_OPT_RUN_RANKING)
if ranking:
    st.markdown("**Ranked results** (best → worst):")

    n_chain_failed = 0
    for rank, (name, score, m) in enumerate(ranking, 1):
        col_rank, col_name, col_peak, col_snr, col_clip, col_score = st.columns([0.3, 3, 1, 1, 1, 1])
        col_rank.markdown(f"**{rank}**")
        if METRIC_ERROR in m:
            n_chain_failed += 1
            col_name.markdown(f"💥 {name}")
            col_peak.markdown("`chain failed`")
            col_snr.markdown(f"<small>{m[METRIC_ERROR]}</small>", unsafe_allow_html=True)
            col_clip.markdown("—")
            col_score.markdown("`—`")
            continue
        peak_cell, snr_cell, clip_cell = metrics_cells(m)
        row_icon = VERDICT_ICON[verdict(m)]

        col_name.markdown(f"{row_icon} {name}")
        col_peak.markdown(peak_cell)
        col_snr.markdown(snr_cell)
        col_clip.markdown(clip_cell)
        col_score.markdown(f"`{score:.0f} pts`")

    if n_chain_failed:
        chain_failed_warning(n_chain_failed, "preset")

    st.caption(
        f"Score = SNR (0–{SNR_SCORE_MAX:.0f} pts) + peak quality (0–{PEAK_SCORE_MAX:.0f} pts). "
        f"Clipping = automatic disqualification ({CLIP_PENALTY:.0f})."
    )

    best_name, _best_score, _best_m = ranking[0]
    st.success(f"Best preset: **{best_name}** — pre-selected below")
    st.divider()

with st.expander(f"🔊 Side-by-side audio comparison (all {PRESET_COUNT} presets with players)"):
    st.caption(
        "Listen to each variant. Useful to catch cases where metrics look good "
        "but the audio sounds unnatural (e.g., noise-reduction artifacts)."
    )

    if st.button(f"▶ Load all {PRESET_COUNT} audio players", key="load_all_players"):
        audio_raw2, np2, sr2 = _load_bench()

        preset_names = list(PRESETS.keys())
        for i in range(0, len(preset_names), 2):
            cols = st.columns(2, gap="large")
            for j, col in enumerate(cols):
                idx = i + j
                if idx >= len(preset_names):
                    break
                name  = preset_names[idx]
                steps = PRESETS[name]

                with col:
                    processed = guarded_run(
                        lambda name=name, steps=steps: apply_chain_with_noise_prefix(
                            audio_raw2, np2, sr2, steps, _params
                        ),
                        spinner=name,
                        error=name,
                    )
                    if processed is RUN_FAILED:
                        continue

                    m = compute_metrics(processed, sr2)
                    wav_bytes = to_wav_bytes(processed, sr2)
                    peak, snr, clip = m[METRIC_PEAK_DB], m[METRIC_SNR_DB], m[METRIC_CLIPPING_SAMPLES]

                    is_silent = m.get(METRIC_NEAR_SILENCE, False)
                    gate_without_norm = STEP_GATE in steps and STEP_NORM not in steps
                    nr_without_norm   = STEP_NR in steps and STEP_NORM not in steps

                    icon = VERDICT_ICON[verdict(m)]

                    st.markdown(f"{icon} **{name}**")
                    chain_str = " → ".join(STEP_LABEL[s] for s in steps) if steps else "*(none)*"
                    peak_c, snr_c, clip_c = quality_cells(m)
                    peak_c.update(delta=peak_mark(peak),
                                  delta_color="normal" if peak_mark(peak) == MARK_OK else "inverse")
                    snr_c.update(delta=snr_mark(snr),
                                 delta_color="normal" if snr_mark(snr) == MARK_OK else ("off" if snr_mark(snr) == MARK_OKISH else "inverse"))
                    clip_c.update(delta=clip_mark(clip),
                                  delta_color="normal" if clip_mark(clip) == MARK_OK else "inverse")
                    audio_preview([peak_c, snr_c, clip_c], wav_bytes,
                                  caption=f"`{chain_str}`")

                    download_one({
                        DL_KEY_LABEL: "WAV",
                        DL_KEY_DATA: wav_bytes,
                        DL_KEY_FILE_NAME: _wav_file_name(audio_path_val, name),
                        DL_KEY_MIME: WAV_MIME,
                        DL_KEY_KEY: f"dl_card_{idx}",
                    })

                    if is_silent and gate_without_norm:
                        st.error(
                            "🔇 **Silence** — gate threshold is above your signal's peak. "
                            f"Your raw recording peaks at ~{fmt_dbfs(peak)}, "
                            f"but the gate closes at {fmt_dbfs(gate_threshold)}. "
                            f"**Fix:** use preset {' or '.join(_presets_normalizing_before(STEP_GATE))} — normalize runs first, then gate. "
                            "Or run *Auto-analyze* to calibrate the threshold."
                        )
                    elif is_silent and nr_without_norm:
                        st.error(
                            "🔇 **Near-silence** — noise reduction on a very quiet raw signal "
                            "removed almost all content. "
                            f"**Fix:** use preset {' or '.join(_presets_normalizing_before(STEP_NR))} — normalize runs first, then denoise."
                        )
                    else:
                        level, note = band_note(m)
                        getattr(st, level)(note)

            st.divider()

st.divider()

render_grid_section(analysis, load_bench=_load_bench, on_apply=_apply_best_params)

st.divider()

st.subheader("Step 3 · Export")

chosen = preset_selectbox(
    "Chosen preset",
    key=CHOSEN_PRESET_KEY,
    help="Auto-selected to the top-scoring preset if you ran auto-optimize.",
)
chosen_steps = PRESETS[chosen]

PipelineSettings.load().with_preset(chosen).save()

cmd = TranscribeSpec(
    audio_path=audio_path_val,
    steps=chosen_steps,
    params=_params,
).to_display()
st.code(cmd, language="bash")
st.caption(
    "Go to **3 · Transcribe** to configure speaker count and run this with live output. "
    "Or copy the command and run it in a terminal."
)

if st.button("🎛 Process chosen preset for download", width="stretch"):
    audio_raw3, np3, sr3 = _load_bench()

    processed_chosen = guarded_run(
        lambda: apply_chain_with_noise_prefix(audio_raw3, np3, sr3, chosen_steps, _params),
        spinner=f"Processing {chosen}…",
        error="Processing failed",
        stop=True,
    )

    stash_result(_KEY_EXPORT_WAV, audio_path_val, {
        _EXPORT_WAV_AUDIO: to_wav_bytes(processed_chosen, sr3),
        _EXPORT_WAV_PRESET: chosen,
    })
    st.rerun()

export_wav_run = stashed_result(_KEY_EXPORT_WAV, audio_path_val) or {}
download_row([{
    DL_KEY_LABEL: "WAV",
    DL_KEY_DATA: export_wav_run.get(_EXPORT_WAV_AUDIO),
    DL_KEY_FILE_NAME: _wav_file_name(
        audio_path_val, export_wav_run.get(_EXPORT_WAV_PRESET, chosen)),
    DL_KEY_MIME: WAV_MIME,
    DL_KEY_KEY: "dl_export_wav",
}])
if export_wav_run.get(_EXPORT_WAV_AUDIO) is not None:
    st.caption(
        f"Serves **{export_wav_run[_EXPORT_WAV_PRESET]}** on the current sample — "
        "process again after changing the preset, sliders or sample window."
    )
