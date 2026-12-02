from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from audio_quality import (
    METRIC_PEAK_DB,
    METRIC_SNR_DB,
    SNR_OK,
    SNR_PLOT_MAX,
    VERDICT_COLOR,
)
from chart_kit import (
    BAD_RED,
    GOOD_GREEN,
    HIGHLIGHT_ORANGE,
    overlay_band,
)
from display_formats import PEAK_GOOD, fmt_db, fmt_peak_band
from grid_ranking import (COL_RANK, COL_VERDICT, IMP_COL_AVG_ABS,
                          IMP_COL_CORRELATION, IMP_COL_PARAM, ROW_TS_SCORE,
                          chart_score_frame, importance_frame)
from grid_search import is_axis_column, split_axis
from processing import (AXIS_CUTOFF_HZ, AXIS_PROP_DECREASE, AXIS_RATIO,
                        AXIS_TARGET_DB, AXIS_THRESHOLD_DB, STEP_LABEL)

CHART_TOP_N = 30


def render_charts(df: pd.DataFrame) -> None:
    df, score_col, score_label = chart_score_frame(df)
    st.markdown("#### 📊 Parameter sensitivity charts")
    st.caption(
        "See at a glance which parameter values matter most for your recording. "
        f"Green shaded zone = target (SNR > {fmt_db(SNR_OK)}, peak "
        f"{fmt_peak_band()}). "
        "Orange line = mean score per value."
    )
    if score_col == ROW_TS_SCORE:
        st.caption(
            f"🎤 Charts plot the {len(df)} whisper-scored combinations only — "
            "the rest were ranked by audio quality alone (a different scale) "
            "and stay off these charts."
        )

    COLOR_SCALE = alt.Scale(
        domain=list(VERDICT_COLOR),
        range=list(VERDICT_COLOR.values()),
    )

    chart_c1, chart_c2 = st.columns(2)

    with chart_c1:
        bar = (
            alt.Chart(df.head(CHART_TOP_N))
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(f"{COL_RANK}:O",  title="Rank (1=best)"),
                y=alt.Y(f"{score_col}:Q", title=score_label),
                color=alt.Color(f"{COL_VERDICT}:N", scale=COLOR_SCALE,
                                legend=alt.Legend(title="Quality")),
                tooltip=[f"{COL_RANK}:O", f"{score_col}:Q",
                         f"{METRIC_SNR_DB}:Q", f"{METRIC_PEAK_DB}:Q"],
            )
            .properties(title=f"{score_label} by rank (top {CHART_TOP_N})", height=230)
        )
        st.altair_chart(bar, width="stretch")

    with chart_c2:
        zone    = overlay_band(x=(SNR_OK, SNR_PLOT_MAX), y=tuple(PEAK_GOOD))
        pts     = (
            alt.Chart(df)
            .mark_circle(opacity=0.85)
            .encode(
                x=alt.X(f"{METRIC_SNR_DB}:Q",  title="SNR (dB)"),
                y=alt.Y(f"{METRIC_PEAK_DB}:Q", title="Peak (dBFS)"),
                color=alt.Color(f"{score_col}:Q", scale=alt.Scale(scheme="viridis")),
                size=alt.Size(f"{score_col}:Q", scale=alt.Scale(range=[20, 200]), legend=None),
                tooltip=[f"{COL_RANK}:O", f"{score_col}:Q",
                         f"{METRIC_SNR_DB}:Q", f"{METRIC_PEAK_DB}:Q"],
            )
            .properties(title="SNR vs Peak  (green = target zone)", height=230)
        )
        st.altair_chart(zone + pts, width="stretch")

    param_cols = [c for c in df.columns if is_axis_column(c)]
    if param_cols:
        st.markdown("**Effect of each individual parameter on score:**")
        p_cols_ui = st.columns(min(3, len(param_cols)))
        for idx, param in enumerate(param_cols):
            step_name, p_name = split_axis(param)
            label  = STEP_LABEL.get(step_name, step_name)
            abbrev = {AXIS_CUTOFF_HZ: "cutoff (Hz)", AXIS_TARGET_DB: "target (dBFS)",
                      AXIS_THRESHOLD_DB: "threshold (dBFS)", AXIS_RATIO: "ratio",
                      AXIS_PROP_DECREASE: "NR strength"}.get(p_name, p_name)
            dots = (
                alt.Chart(df)
                .mark_circle(size=70, opacity=0.75)
                .encode(
                    x=alt.X(f"{param}:Q", title=abbrev),
                    y=alt.Y(f"{score_col}:Q", title=score_label),
                    color=alt.Color(f"{COL_VERDICT}:N", scale=COLOR_SCALE, legend=None),
                    tooltip=[f"{COL_RANK}:O", f"{score_col}:Q", f"{param}:Q",
                             f"{METRIC_SNR_DB}:Q"],
                ).properties(title=f"{label}: {abbrev}", height=200)
            )
            mean_line = (
                alt.Chart(df)
                .mark_line(color=HIGHLIGHT_ORANGE, strokeWidth=2.5)
                .encode(x=alt.X(f"{param}:Q"), y=alt.Y(f"mean({score_col}):Q"))
                .properties(height=200)
            )
            p_cols_ui[idx % len(p_cols_ui)].altair_chart(dots + mean_line, width="stretch")

        st.caption(
            "**Reading the charts:** a rising orange line means higher values score better. "
            "A falling line means lower values are better. "
            "A flat line means this parameter barely matters for your recording."
        )


def render_importance(df: pd.DataFrame) -> None:
    imp_df = importance_frame(df)
    if imp_df is None:
        return
    st.divider()
    st.markdown("#### 📈 Parameter importance")
    st.caption(
        "Pearson correlation between each parameter value and the target metrics — "
        "the whisper score and word count when transcription scoring ran, "
        "plus the audio score and SNR the audio-quality pass always records. "
        "Bars closer to ±1.0 mean that parameter strongly controls the outcome. "
        "Positive = higher value → better. Negative = lower value → better."
    )

    metric_cols_avail = [c for c in imp_df.columns if c != IMP_COL_AVG_ABS]
    if not metric_cols_avail:
        return
    imp_chart_cols = st.columns(min(2, len(metric_cols_avail)))
    for ci, mc in enumerate(metric_cols_avail):
        if mc not in imp_df.columns:
            continue
        col_data = imp_df[[mc]].reset_index().rename(
            columns={imp_df.index.name: IMP_COL_PARAM, mc: IMP_COL_CORRELATION}
        ).sort_values(IMP_COL_CORRELATION)
        bar_fi = (
            alt.Chart(col_data)
            .mark_bar()
            .encode(
                x=alt.X(f"{IMP_COL_CORRELATION}:Q", title="Pearson r",
                        scale=alt.Scale(domain=[-1, 1])),
                y=alt.Y(f"{IMP_COL_PARAM}:N", sort=None, title=""),
                color=alt.condition(
                    f"datum.{IMP_COL_CORRELATION} > 0",
                    alt.value(GOOD_GREEN),
                    alt.value(BAD_RED),
                ),
                tooltip=[f"{IMP_COL_PARAM}:N", f"{IMP_COL_CORRELATION}:Q"],
            )
            .properties(title=f"Impact on {mc}", height=max(150, 30 * len(col_data)))
        )
        imp_chart_cols[ci % len(imp_chart_cols)].altair_chart(bar_fi, width="stretch")

    top_params = imp_df[IMP_COL_AVG_ABS].sort_values(ascending=False)
    if len(top_params) > 1:
        st.markdown(
            "**Ranked by overall impact** (average |correlation| across all metrics):"
        )
        for i, (pname, val) in enumerate(top_params.items(), 1):
            bar_w = int(val * 20)
            st.markdown(
                f"{i}. **{pname}** — avg |r| = {val:.2f} "
                f"{'█' * bar_w}{'░' * (20 - bar_w)}"
            )
