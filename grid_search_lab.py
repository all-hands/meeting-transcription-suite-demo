from __future__ import annotations

import time

import streamlit as st

from audio_quality import METRIC_SNR_DB
from display_formats import fmt_db
from display_formats import fmt_duration
from grid_charts import render_charts, render_importance
from grid_ranking import (RERANK_TOP_N, ROW_TS_SCORE,
                          rerank_by_transcription, results_dataframe)
from grid_search import (GS_KEY_METRICS, GS_KEY_SCORE,
                         REFINE_PARAM_N_NEIGHBORS, estimate_grid_size,
                         get_param_grids, grid_search_preset, refine_param_grids)
from model_catalog import FW_PKG_NAME, OW_PKG_NAME
from processing import PRESETS, STEP_LABEL, STEP_NR
from transcription_scoring import release_fw_models
import demo
from widgets import (
    DEFAULT_TS_MODEL,
    dep_gate,
    preset_selectbox,
    progress_run,
    score_or_error,
    signature_default,
    whisper_language_input,
    whisper_model_select,
)
from result_render import CELL_KEY_LABEL, CELL_KEY_VALUE, metric_row
from grid_results_view import (KEY_GS_ORIG_TS, WAV_KEY_PREFIX, fmt_pts,
                               render_search_results)


REFINE_N_NEIGHBORS_DEFAULT = signature_default(refine_param_grids, REFINE_PARAM_N_NEIGHBORS)

RR_KEY_LANGUAGE = "language"
RR_KEY_MODEL = "model"
RR_KEY_BASELINE = "baseline"
RR_KEY_WHISPER_LABEL = "whisper_label"

NR_SECS_PER_COMBO = 4.0
NR_GRID_CAP = 80
GRID_CAP_DEFAULT = 200
SECS_PER_COMBO_DEFAULT = 0.15
REFINE_GRID_CAP_DEFAULT = 300

KEY_GS_RESULTS = "_gs_results"
KEY_GS_STEPS = "_gs_steps"
KEY_GS_PRESET = "_gs_preset_name"
KEY_GS_AUDIO_RAW = "_gs_audio_raw"
KEY_GS_AUDIO_SR = "_gs_audio_sr"
KEY_GS_NOISE_PREFIX = "_gs_noise_prefix"
KEY_REF_RESULTS = "_gs_refined_results"
KEY_REF_STEPS = "_gs_refined_steps"
KEY_REF_PRESET = "_gs_refined_preset"
KEY_GS_TS_USE = "gs_use_transcription_score"
KEY_GS_TS_LANG = "gs_ts_language"
KEY_GS_TS_MODEL = "gs_ts_whisper_model"
BEST_KIND_SNR = "snr"
BEST_KIND_SCORE = "score"

SEED_KEY_USE = "use"
SEED_KEY_LANG = "lang"
SEED_KEY_MODEL = "model"


def whisper_rerank_inputs(col_use, col_lang, col_model, *,
                          use_key: str, lang_key: str, model_key: str,
                          label: str, use_help: str,
                          seed: dict | None = None) -> tuple[bool, str, str]:
    seed = seed or {}
    if demo.demo_mode():
        col_use.checkbox(label, key=use_key, value=False, disabled=True,
                         help="The demo server runs no model; Whisper re-ranking "
                              "works in a local install.")
        return False, None, DEFAULT_TS_MODEL
    use = col_use.checkbox(label, key=use_key,
                           value=seed.get(SEED_KEY_USE, False), help=use_help)
    if seed:
        language = whisper_language_input(col_lang, key=lang_key,
                                          seed=seed.get(SEED_KEY_LANG, ""))
        model = whisper_model_select(col_model, key=model_key,
                                     seed=seed.get(SEED_KEY_MODEL, DEFAULT_TS_MODEL))
    elif use:
        language = whisper_language_input(col_lang, key=lang_key)
        model = whisper_model_select(col_model, key=model_key)
    else:
        language, model = None, DEFAULT_TS_MODEL
    return use, language, model


def run_grid_flow(
    audio,
    noise_prefix,
    sr: int,
    steps: list[str],
    grids: dict,
    *,
    results_key: str,
    steps_key: str,
    preset_key: str,
    label: str,
    max_combinations: int,
    preset_name: str,
    seed: int | None = None,
    best_kind: str = BEST_KIND_SNR,
    rerank_ts: dict | None = None,
    stash: dict | None = None,
    pop_keys: tuple = (),
    wav_cache_prefix: str = WAV_KEY_PREFIX.format("gs"),
) -> None:
    stash = stash or {}
    status = st.empty()
    results: list[dict] = []

    started = time.monotonic()
    with progress_run(f"Running {label}") as run:
        def _progress(done: int, total: int):
            spent = time.monotonic() - started
            eta = f" · ~{fmt_duration(spent / done * (total - done))} left" if 0 < done < total else ""
            run.update(done, total, text=(
                f"Combination {done}/{total} — {fmt_duration(spent)} elapsed{eta}"))
            if best_kind == BEST_KIND_SNR:
                best = results[0][GS_KEY_METRICS].get(METRIC_SNR_DB) if results else None
                caption = f"Best so far: SNR {fmt_db(best)}" if best is not None else "running…"
            else:
                best = results[0].get(GS_KEY_SCORE) if results else None
                caption = (
                    f"Best so far: {fmt_pts(best)} score"
                    if best is not None and best != float("-inf") else "running…"
                )
            status.caption(caption)

        results = grid_search_preset(
            audio, noise_prefix, sr, steps, grids,
            max_combinations=max_combinations,
            progress_callback=_progress,
            seed=seed,
        )

    status.empty()

    if rerank_ts and results:
        lang = rerank_ts[RR_KEY_LANGUAGE] or None
        top_n = min(RERANK_TOP_N, len(results))
        try:
            with progress_run("Transcription scoring pass") as ts_run:

                if rerank_ts.get(RR_KEY_BASELINE):
                    orig_ts, orig_err = score_or_error(
                        audio, sr, language=lang, model_name=rerank_ts[RR_KEY_MODEL],
                    )
                    st.session_state[KEY_GS_ORIG_TS] = orig_ts
                    if orig_err is not None:
                        st.warning(
                            "Baseline transcription of the unprocessed original failed "
                            f"— diff column #0 omitted: {orig_err}"
                        )

                whisper_ok = rerank_by_transcription(
                    results, audio, noise_prefix, sr, steps,
                    language=lang, model=rerank_ts[RR_KEY_MODEL],
                    score=score_or_error,
                    bar=ts_run, label=rerank_ts.get(RR_KEY_WHISPER_LABEL, ""),
                )
        finally:
            release_fw_models()

        if not whisper_ok:
            dep_gate(
                False,
                message=(
                    f"Whisper not found — install `{FW_PKG_NAME}` or "
                    f"`{OW_PKG_NAME}` for transcription scoring. "
                    "Keeping audio-quality ranking."
                ),
            )
        elif any(ROW_TS_SCORE in r for r in results):
            st.success(
                "Results re-ranked by transcription score "
                f"(top {top_n} whisper-scored, rest by audio quality)."
            )

    st.session_state[results_key] = results
    st.session_state[steps_key]   = steps
    st.session_state[preset_key]  = preset_name
    for key in pop_keys:
        st.session_state.pop(key, None)
    for key, value in stash.items():
        st.session_state[key] = value
    for k in list(st.session_state.keys()):
        if k.startswith(wav_cache_prefix):
            del st.session_state[k]
    st.rerun()


def _render_search_panel(
    param_grids: dict,
    *,
    load_bench,
    on_apply,
) -> tuple[str, list[str], int | None]:
    gs_preset_name = preset_selectbox(
        "Preset to search",
        key="gs_preset_select",
        help="Select the preset whose parameters you want to tune. "
             "Usually start with the top-scoring one from auto-optimize.",
    )
    gs_steps = PRESETS[gs_preset_name]

    has_nr = STEP_NR in gs_steps
    grid_total = estimate_grid_size(gs_steps, param_grids)

    default_cap = NR_GRID_CAP if has_nr else GRID_CAP_DEFAULT
    mc_col1, mc_col2 = st.columns([2, 1])
    max_combos = mc_col1.slider(
        "Max combinations to test",
        min_value=10,
        max_value=1000,
        value=default_cap,
        step=10,
        key="gs_max_combos",
        help=(
            "How many random combinations to try. Higher = longer run, better coverage. "
            "The full grid may have hundreds of thousands of combinations; this caps "
            f"how many are randomly sampled. With NR each combination takes ~{fmt_duration(NR_SECS_PER_COMBO)}."
        ),
    )

    gs_seed = mc_col2.number_input(
        "Sample seed (optional)", min_value=0, value=None, step=1,
        key="gs_seed", placeholder="random",
        help="Only matters when the grid is larger than the cap and a random sample "
             "is drawn: the same seed tests the same combinations again, so two "
             "runs can be compared. Blank = a different sample every run. "
             "The refined search uses it too.",
    )

    sample_seed = None if gs_seed is None else int(gs_seed)

    actual_combos = min(grid_total, max_combos)
    sampled_note = f" (random sample of {actual_combos})" if grid_total > max_combos else ""
    secs_per_combo = NR_SECS_PER_COMBO if has_nr else SECS_PER_COMBO_DEFAULT
    est_seconds = actual_combos * secs_per_combo
    est_str = fmt_duration(est_seconds)

    metric_row([
        {CELL_KEY_LABEL: "Steps in chain", CELL_KEY_VALUE: " → ".join(STEP_LABEL.get(s, s) for s in gs_steps) if gs_steps else "none"},
        {CELL_KEY_LABEL: "Combinations", CELL_KEY_VALUE: f"{actual_combos}{sampled_note} / {grid_total} total"},
        {CELL_KEY_LABEL: "Est. time (audio quality)", CELL_KEY_VALUE: est_str},
    ])

    if has_nr:
        st.info(
            f"⏱ **Noise reduction is in this chain** — each combination takes ~{fmt_duration(NR_SECS_PER_COMBO)}. "
            "Increase 'Max combinations' if you have time to spare."
        )

    if not gs_steps:
        st.info("Original preset has no tunable parameters.")
    else:
        with st.expander("📋 Parameter grids being searched", expanded=False):
            for step in gs_steps:
                if step in param_grids:
                    st.markdown(f"**{STEP_LABEL.get(step, step)}**")
                    for param, values in param_grids[step].items():
                        st.markdown(f"- `{param}`: {values}")

        st.markdown("---")
        ts_col1, ts_col2, ts_col3 = st.columns([3, 1, 1])
        use_ts, ts_language, ts_whisper_model = whisper_rerank_inputs(
            ts_col1, ts_col2, ts_col3,
            use_key=KEY_GS_TS_USE,
            lang_key=KEY_GS_TS_LANG, model_key=KEY_GS_TS_MODEL,
            label="🎤 Re-rank results by Whisper transcription score (slower, most accurate)",
            use_help=(
                f"After the audio-quality grid search, the top {RERANK_TOP_N} combinations are each "
                "transcribed with Whisper and re-ranked by:\n\n"
                "  **score = word_count × avg_confidence × (1 − no_speech_ratio)**\n\n"
                "This is the most direct measure of whether the preprocessing "
                "helps the transcription model. Adds ~2–5 s per result (~1 min total). "
                f"Requires `{FW_PKG_NAME}` or `{OW_PKG_NAME}` to be installed."
            ),
        )

        if st.button(f"🔬 Run grid search on «{gs_preset_name}»",
        type="primary", width="stretch", key="run_grid_search",):
            gs_audio, gs_prefix, gs_sr = load_bench()

            run_grid_flow(
                gs_audio, gs_prefix, gs_sr, gs_steps, param_grids,
                max_combinations=max_combos,
                label="grid search",
                results_key=KEY_GS_RESULTS,
                steps_key=KEY_GS_STEPS,
                preset_key=KEY_GS_PRESET,
                preset_name=gs_preset_name,
                seed=sample_seed,
                rerank_ts=(
                    {RR_KEY_LANGUAGE: ts_language, RR_KEY_MODEL: ts_whisper_model, RR_KEY_BASELINE: True}
                    if use_ts else None
                ),
                stash={
                    KEY_GS_AUDIO_RAW: gs_audio,
                    KEY_GS_AUDIO_SR: gs_sr,
                    KEY_GS_NOISE_PREFIX: gs_prefix,
                },
                pop_keys=() if use_ts else (KEY_GS_ORIG_TS,),
            )

    gs_results      = st.session_state.get(KEY_GS_RESULTS, [])
    gs_preset_done  = st.session_state.get(KEY_GS_PRESET, "")
    gs_audio_raw    = st.session_state.get(KEY_GS_AUDIO_RAW)
    gs_audio_sr     = st.session_state.get(KEY_GS_AUDIO_SR)
    gs_noise_prefix = st.session_state.get(KEY_GS_NOISE_PREFIX)

    if gs_results and gs_preset_done == gs_preset_name:
        render_search_results(
            results=gs_results,
            preset_done=gs_preset_done,
            steps=gs_steps,
            audio_raw=gs_audio_raw,
            noise_prefix=gs_noise_prefix,
            audio_sr=gs_audio_sr,
            key_prefix="gs",
            on_apply=on_apply,
        )

        st.divider()

        df = results_dataframe(gs_results)
        render_charts(df)
        render_importance(df)
    return gs_preset_name, gs_steps, sample_seed


def _render_refine_panel(
    param_grids: dict,
    *,
    gs_preset_name: str,
    gs_steps: list[str],
    sample_seed: int | None,
    on_apply,
) -> None:
    gs_results     = st.session_state.get(KEY_GS_RESULTS, [])
    gs_preset_done = st.session_state.get(KEY_GS_PRESET, "")

    if gs_results and gs_preset_done == gs_preset_name:
        st.divider()
        st.markdown("#### 🎯 Refine: zoom in around the top result")
        st.caption(
            "Halves the parameter step size around result #1 and re-runs the search. "
            "Use **n_neighbors** to control how wide the refined window is: "
            f"{REFINE_N_NEIGHBORS_DEFAULT} = {2 * REFINE_N_NEIGHBORS_DEFAULT + 1} values per param, "
            "4 = 9 values per param (more thorough, larger grid)."
        )

        ref_row1c1, ref_row1c2, ref_row1c3 = st.columns([2, 1, 1])
        ref_n_neighbors = ref_row1c1.slider(
            "n_neighbors (window width per parameter)",
            min_value=1, max_value=6, value=REFINE_N_NEIGHBORS_DEFAULT,
            key="ref_n_neighbors",
            help=(
                "How many steps either side of the winner to explore.\n\n"
                f"{REFINE_N_NEIGHBORS_DEFAULT} → {2 * REFINE_N_NEIGHBORS_DEFAULT + 1} candidate values per parameter (default)\n\n"
                "4 → 9 candidate values per parameter (wider search)\n\n"
                "6 → 13 candidate values per parameter (thorough)"
            ),
        )
        ref_has_nr_preview = STEP_NR in gs_steps
        ref_default_max = NR_GRID_CAP if ref_has_nr_preview else REFINE_GRID_CAP_DEFAULT
        ref_max_combos_ui = ref_row1c2.number_input(
            "Max combinations",
            min_value=10, max_value=2000, value=ref_default_max, step=10,
            key="ref_max_combos",
            help=f"No cap on how many you can run — just time. With NR each combo ≈ {fmt_duration(NR_SECS_PER_COMBO)}.",
        )

        ref_col1, ref_col2, ref_col3 = st.columns([2, 1, 1])
        ref_use_ts, ref_lang, ref_model = whisper_rerank_inputs(
            ref_col1, ref_col3, ref_col2,
            use_key="ref_use_ts", lang_key="ref_language",
            model_key="ref_whisper_model",
            label="🎤 Use Whisper scoring for refinement pass",
            use_help="Re-rank refined results by transcription score. "
                     "Uses the model selected below.",
            seed={
                SEED_KEY_USE: bool(st.session_state.get(KEY_GS_TS_USE, False)),
                SEED_KEY_LANG: st.session_state.get(KEY_GS_TS_LANG, ""),
                SEED_KEY_MODEL: st.session_state.get(KEY_GS_TS_MODEL, DEFAULT_TS_MODEL),
            },
        )

        with st.expander("🔍 Preview refined parameter grid", expanded=False):
            top_res_for_refine = gs_results[0]
            preview_refined = refine_param_grids(
                top_res_for_refine, param_grids, n_neighbors=ref_n_neighbors
            )
            ref_preview_total = estimate_grid_size(gs_steps, preview_refined)
            st.caption(
                f"Total combinations in refined grid: **{ref_preview_total}** "
                f"(cap: {int(ref_max_combos_ui)})"
            )
            for step in gs_steps:
                if step in preview_refined:
                    st.markdown(f"**{STEP_LABEL.get(step, step)}**")
                    for param, vals in preview_refined[step].items():
                        orig_vals = param_grids.get(step, {}).get(param, [])
                        st.markdown(
                            f"- `{param}`: {[round(v, 2) for v in vals]} "
                            f"<small>(was {[round(v, 2) for v in orig_vals]})</small>",
                            unsafe_allow_html=True,
                        )

        if st.button("🎯 Run refined search around top result",
        type="secondary", width="stretch", key="run_refined_search",):
            ref_audio = st.session_state.get(KEY_GS_AUDIO_RAW)
            ref_prefix = st.session_state.get(KEY_GS_NOISE_PREFIX)
            ref_sr     = st.session_state.get(KEY_GS_AUDIO_SR)

            if ref_audio is None:
                st.error("Re-run the initial grid search first — audio data not found.")
            else:
                top_r = gs_results[0]
                refined_grids = refine_param_grids(
                    top_r, param_grids, n_neighbors=ref_n_neighbors
                )
                ref_steps = gs_steps

                run_grid_flow(
                    ref_audio, ref_prefix, ref_sr, ref_steps, refined_grids,
                    max_combinations=min(
                        estimate_grid_size(ref_steps, refined_grids),
                        int(ref_max_combos_ui),
                    ),
                    label="refined grid search",
                    seed=sample_seed,
                    best_kind=BEST_KIND_SCORE,
                    results_key=KEY_REF_RESULTS,
                    steps_key=KEY_REF_STEPS,
                    preset_key=KEY_REF_PRESET,
                    preset_name=gs_preset_name,
                    rerank_ts=(
                        {RR_KEY_LANGUAGE: ref_lang, RR_KEY_MODEL: ref_model,
                         RR_KEY_WHISPER_LABEL: "refined "}
                        if ref_use_ts else None
                    ),
                    wav_cache_prefix=WAV_KEY_PREFIX.format("ref"),
                )

    _ref_res   = st.session_state.get(KEY_REF_RESULTS, [])
    _ref_steps = st.session_state.get(KEY_REF_STEPS, [])
    _ref_preset= st.session_state.get(KEY_REF_PRESET, "")

    if _ref_res and _ref_preset == gs_preset_done:
        st.divider()
        render_search_results(
            results=_ref_res,
            preset_done=_ref_preset,
            steps=_ref_steps,
            audio_raw=st.session_state.get(KEY_GS_AUDIO_RAW),
            noise_prefix=st.session_state.get(KEY_GS_NOISE_PREFIX),
            audio_sr=st.session_state.get(KEY_GS_AUDIO_SR),
            key_prefix="ref",
            refined=True,
            initial_results=st.session_state.get(KEY_GS_RESULTS),
            on_apply=on_apply,
        )


def render_grid_section(analysis, *, load_bench, on_apply) -> None:
    st.subheader("Step 2b · Grid search — optimize parameters within a preset")
    st.caption(
        "Picks one preset chain and tries every combination of parameter values "
        "(or a random sample when the grid is large). "
        "Finds the best HP cutoff, normalization target, NR strength, etc. "
        "for YOUR specific recording."
    )

    param_grids = get_param_grids(analysis)
    gs_preset_name, gs_steps, sample_seed = _render_search_panel(
        param_grids, load_bench=load_bench, on_apply=on_apply,
    )
    _render_refine_panel(
        param_grids,
        gs_preset_name=gs_preset_name,
        gs_steps=gs_steps,
        sample_seed=sample_seed,
        on_apply=on_apply,
    )

    st.divider()
