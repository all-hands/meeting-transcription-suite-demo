from __future__ import annotations

import streamlit as st

from audio_quality import (
    METRIC_ERROR,
    VERDICT_EXCELLENT,
    VERDICT_ICON,
    metrics_cells,
    verdict,
)
from display_formats import fmt_pct
from grid_ranking import (RERANK_TOP_N, ROW_TS, ROW_TS_ERROR, ROW_TS_SCORE,
                          best_score, results_dataframe)
from grid_search import (GS_KEY_COMBO_LABELS, GS_KEY_METRICS, GS_KEY_PARAMS,
                         GS_KEY_SCORE, GS_KEY_SAMPLED, format_combo_params)
from processing import apply_chain_with_noise_prefix, to_wav_bytes
from transcription_scoring import (NO_SPEECH_MARKER, TS_ENGINE,
                                   TS_NO_SPEECH_RATIO, TS_SCORE, TS_TEXT_FULL,
                                   TS_TEXT_PREVIEW, TS_WORD_COUNT)
KEY_GS_ORIG_TS = "_gs_orig_ts"
NO_PREPROCESSING = "_no preprocessing_"
WAV_KEY_PREFIX = "_{}_wav_"


from widgets import RUN_FAILED, guarded_run
from result_render import (
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    download_one,
    CELL_KEY_LABEL,
    chain_failed_warning,
    CELL_KEY_VALUE,
    audio_preview,
    diff_grid,
    quality_cells,
    ts_diff_entry,
    ts_stat_cells,
)

APPLY_TOP_N = 5


def fmt_pts(v: float) -> str:
    return f"{v:.1f}"



def _refined_vs_initial(results: list[dict], initial: list[dict]) -> None:
    new, old = best_score(results), best_score(initial)
    if new is None or old is None:
        return
    (new_s, new_kind), (old_s, old_kind) = new, old
    if new_kind != old_kind:
        st.info(
            f"Refined #1: {fmt_pts(new_s)} ({new_kind} score) · initial #1: "
            f"{fmt_pts(old_s)} ({old_kind} score) — different scales, so not "
            "comparable. Turn Whisper scoring on (or off) for both passes to compare."
        )
    elif new_s > old_s:
        st.success(
            f"✅ Refining helped: refined #1 scored {fmt_pts(new_s)} vs "
            f"{fmt_pts(old_s)} for the initial #1 ({new_s - old_s:+.1f}, {new_kind} score)."
        )
    else:
        st.info(
            f"➖ Refining did not beat the initial #1 ({fmt_pts(new_s)} vs "
            f"{fmt_pts(old_s)}, {new_kind} score) — the initial parameters "
            "are still the best found."
        )


def _row_cols(has_ts: bool):
    if has_ts:
        return st.columns([0.4, 4.0, 1.0, 1.0, 0.8, 1.0, 1.2, 1.5])
    return st.columns([0.4, 5, 1.2, 1.2, 1, 1.2])


def _render_results_table(
    *,
    results: list[dict],
    top_n: int,
    has_ts: bool,
    refined: bool,
    initial_results: list[dict] | None,
    preset_done: str,
    key_prefix: str,
    on_apply,
) -> None:
    sampled_flag = results[0].get(GS_KEY_SAMPLED, False)
    if refined:
        st.markdown("### 🎯 Refined results")
        st.caption(
            "Fine-grained search around the original #1 result, shown separately "
            "so the original table, diff, and charts above remain unchanged. "
            "Use **✅ Use refined #1** below to apply the best refined parameters."
        )
        if initial_results:
            _refined_vs_initial(results, initial_results)
    else:
        ranking_note = ("ranked by Whisper transcription score" if has_ts
                        else "ranked by audio quality score")
        st.markdown(
            f"**Top {top_n} results** for «{preset_done}» "
            f"({len(results)} combinations tested"
            + (" · random sample" if sampled_flag else "")
            + f" · {ranking_note})"
        )

    labels = (["**#**", "**Parameters**", "**Peak**", "**SNR**", "**Clip**",
               "**Audio score**", "**Words**", "**🎤 Whisper score**"] if has_ts
              else ["**#**", "**Parameters**", "**Peak**", "**SNR**", "**Clip**",
                    "**Score**"])
    for col, label in zip(_row_cols(has_ts), labels):
        col.markdown(label)
    st.markdown("---")

    for rank, res in enumerate(results[:top_n], 1):
        m    = res[GS_KEY_METRICS]
        ts   = res.get(ROW_TS)
        cols = _row_cols(has_ts)
        c0, c1, c2, c3, c4, c5 = cols[:6]
        c6, c7 = cols[6:] if has_ts else (None, None)

        if METRIC_ERROR in m:
            c0.markdown(f"💥 **{rank}**")
            c1.code(format_combo_params(res[GS_KEY_COMBO_LABELS]), language=None)
            c2.markdown("`chain failed`")
            c3.markdown(f"<small>{m[METRIC_ERROR]}</small>", unsafe_allow_html=True)
            for empty_cell in cols[4:]:
                empty_cell.markdown("—")
            continue

        peak_cell, snr_cell, clip_cell = metrics_cells(m)
        row_verdict = verdict(m, ts.get(TS_SCORE) if ts else None)
        row_icon = VERDICT_ICON[row_verdict]

        c0.markdown(f"{row_icon} **{rank}**")
        c1.code(format_combo_params(res[GS_KEY_COMBO_LABELS]), language=None)
        c2.markdown(peak_cell)
        c3.markdown(snr_cell)
        c4.markdown(clip_cell)
        c5.markdown(f"`{fmt_pts(res[GS_KEY_SCORE])}`")

        if has_ts and ts:
            words_c, conf_c, score_c = ts_stat_cells(ts)
            c6.markdown(f"**{words_c[CELL_KEY_VALUE]}** w")
            c7.markdown(
                f"`{score_c[CELL_KEY_VALUE]}` <small>({conf_c[CELL_KEY_VALUE]} conf)</small>",
                unsafe_allow_html=True,
            )
            with c7:
                with st.popover("📝"):
                    st.caption(f"**Engine:** {ts.get(TS_ENGINE, '?')} · "
                               f"no-speech {fmt_pct(ts[TS_NO_SPEECH_RATIO])} · "
                               f"{ts[TS_WORD_COUNT]} words")
                    full = ts.get(TS_TEXT_FULL) or ts.get(TS_TEXT_PREVIEW, "")
                    st.write(full or f"_{NO_SPEECH_MARKER}_")
        elif has_ts:
            if res.get(ROW_TS_ERROR):
                c6.markdown("💥"); c7.markdown(
                    f"`failed` <small>({res[ROW_TS_ERROR]})</small>",
                    unsafe_allow_html=True,
                )
            else:
                c6.markdown("—"); c7.markdown("—")

        show_apply = (rank == 1) if refined else (rank == 1 or (row_verdict == VERDICT_EXCELLENT and rank <= APPLY_TOP_N))
        if show_apply and on_apply is not None:
            label = "✅ Use refined #1" if refined else f"✅ Use #{rank}"
            if st.button(label, key=f"use_{key_prefix}_{rank}"):
                on_apply(res[GS_KEY_PARAMS], preset_done)
                st.rerun()

    _ts_failed = [(rank, res[ROW_TS_ERROR])
                  for rank, res in enumerate(results[:top_n], 1)
                  if res.get(ROW_TS_ERROR)]
    if _ts_failed:
        st.warning(
            f"💥 Whisper transcription failed for {len(_ts_failed)} result"
            f"{'s' if len(_ts_failed) != 1 else ''} (scored 0.0): "
            + "; ".join(f"#{r}: {e}" for r, e in _ts_failed[:3])
            + (" …" if len(_ts_failed) > 3 else "")
        )

    _chain_failed = [r for r in results if METRIC_ERROR in r[GS_KEY_METRICS]]
    if _chain_failed:
        chain_failed_warning(
            len(_chain_failed), "combination", total=len(results),
            first=_chain_failed[0][GS_KEY_METRICS][METRIC_ERROR],
        )

    if len(_chain_failed) < len(results):
        _df = results_dataframe(results)
        download_one({
            DL_KEY_LABEL: f"All {len(_df)} results (CSV)",
            DL_KEY_DATA: _df.to_csv(index=False),
            DL_KEY_FILE_NAME: f"grid_search_{key_prefix}_{preset_done.replace(' ', '-')}.csv",
            DL_KEY_MIME: "text/csv",
            DL_KEY_KEY: f"dl_{key_prefix}_csv",
        })


def _render_result_preview(
    *,
    results: list[dict],
    top_n: int,
    refined: bool,
    preset_done: str,
    key_prefix: str,
    audio_raw,
    noise_prefix,
    audio_sr,
    steps: list[str],
) -> None:
    if not refined:
        st.divider()
        st.markdown("#### 🎧 Listen to any result")
        st.caption(
            "Pick a rank with the slider to hear how that exact parameter combination sounds. "
            "Each result is processed once and then cached — fast to switch between."
        )

    if audio_raw is not None:
        prev_label = "Refined result to preview" if refined else "Result to preview"
        preview_rank = st.slider(
            prev_label, 1, top_n, 1, key=f"{key_prefix}_preview_rank",
            help=None if refined else "1 = best-scoring combination · higher = lower scores",
        )
        res_p   = results[preview_rank - 1]
        wav_key = WAV_KEY_PREFIX.format(key_prefix) + f"{preset_done}_{preview_rank}"

        if wav_key not in st.session_state:
            proc = guarded_run(
                lambda: apply_chain_with_noise_prefix(
                    audio_raw, noise_prefix,
                    audio_sr, steps, res_p[GS_KEY_PARAMS],
                ),
                spinner=f"Processing result #{preview_rank}…",
                error=f"Could not process result #{preview_rank}",
            )
            if proc is not RUN_FAILED:
                st.session_state[wav_key] = to_wav_bytes(proc, audio_sr)

        if wav_key in st.session_state:
            mp   = res_p[GS_KEY_METRICS]
            ts_p = res_p.get(ROW_TS)
            peak_c, snr_c, _ = quality_cells(mp)
            rank_c = {CELL_KEY_LABEL: "Refined #" if refined else "Rank", CELL_KEY_VALUE: f"#{preview_rank}"}
            if ts_p:
                cells = [rank_c, *ts_stat_cells(ts_p), peak_c]
            else:
                cells = [rank_c, {CELL_KEY_LABEL: "Score", CELL_KEY_VALUE: fmt_pts(res_p[GS_KEY_SCORE])},
                         snr_c, peak_c]
            full_text = (ts_p.get(TS_TEXT_FULL) or ts_p.get(TS_TEXT_PREVIEW, "")) if ts_p else ""
            audio_preview(cells, st.session_state[wav_key],
                          caption=f"Params: `{format_combo_params(res_p[GS_KEY_COMBO_LABELS])}`",
                          transcript=full_text or None)
    elif not refined:
        st.info("Re-run the grid search to enable audio preview.")


def _render_results_diff(
    *,
    results: list[dict],
    top_n: int,
    refined: bool,
) -> None:
    orig_ts = st.session_state.get(KEY_GS_ORIG_TS)
    ts_results_with_text = [
        r for r in results[:top_n] if r.get(ROW_TS, {}).get(TS_TEXT_FULL)
    ]
    n_diff_entries = len(ts_results_with_text) + (1 if orig_ts and orig_ts.get(TS_TEXT_FULL) else 0)
    if n_diff_entries >= 2:
        st.divider()
        title = "**📄 Transcription diff — refined results**" if refined else "#### 📄 Transcription diff"
        st.markdown(title)
        st.caption(
            "Result #0 = unprocessed original."
        )

        diff_entries: list[dict] = []
        if orig_ts and orig_ts.get(TS_TEXT_FULL):
            diff_entries.append(ts_diff_entry(
                "#0 · Original (no processing)", orig_ts,
                score=orig_ts[TS_SCORE],
                caption=NO_PREPROCESSING,
            ))
        for res_d in ts_results_with_text:
            rank_d = results.index(res_d) + 1
            label = f"Refined #{rank_d}" if refined else f"#{rank_d}"
            params = format_combo_params(res_d[GS_KEY_COMBO_LABELS]) or NO_PREPROCESSING
            diff_entries.append(ts_diff_entry(
                label, res_d[ROW_TS],
                score=res_d.get(ROW_TS_SCORE, res_d[GS_KEY_SCORE]),
                caption=f"`{params}`" if params != NO_PREPROCESSING else params,
            ))

        diff_grid(
            diff_entries,
            key="ref_diff_ref_rank" if refined else "diff_ref_rank",
            select_label="Reference (shown as-is, everything else diff'd against it)",
        )


def render_search_results(
    *,
    results: list[dict],
    preset_done: str,
    steps: list[str],
    audio_raw,
    noise_prefix,
    audio_sr,
    key_prefix: str,
    refined: bool = False,
    on_apply=None,
    initial_results: list[dict] | None = None,
) -> None:
    top_n = min(RERANK_TOP_N, len(results))
    has_ts = any(ROW_TS in r for r in results)

    _render_results_table(
        results=results, top_n=top_n, has_ts=has_ts, refined=refined,
        initial_results=initial_results, preset_done=preset_done,
        key_prefix=key_prefix, on_apply=on_apply,
    )
    _render_result_preview(
        results=results, top_n=top_n, refined=refined, preset_done=preset_done,
        key_prefix=key_prefix, audio_raw=audio_raw, noise_prefix=noise_prefix,
        audio_sr=audio_sr, steps=steps,
    )
    _render_results_diff(results=results, top_n=top_n, refined=refined)


