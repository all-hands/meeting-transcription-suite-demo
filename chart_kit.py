from __future__ import annotations

import altair as alt
import pandas as pd

WAVE_KEY_TIME  = "time"
WAVE_KEY_VALUE = "value"


def waveform_overview_chart(
    times, values, *,
    total: float | None = None,
    y_domain: tuple | None = None,
    y_title: str = "",
    y_labels: bool = True,
    height: int = 150,
    overlays=(),
):
    df = pd.DataFrame({WAVE_KEY_TIME: times, WAVE_KEY_VALUE: values})
    x_kwargs = {"title": "Time (s)"}
    if total is not None:
        x_kwargs["scale"] = alt.Scale(domain=[0.0, float(total)])
    y_kwargs = {"title": y_title}
    if not y_labels:
        y_kwargs["axis"] = alt.Axis(labels=False, ticks=False, grid=False)
    if y_domain is not None:
        y_kwargs["scale"] = alt.Scale(domain=[float(y_domain[0]), float(y_domain[1])])
    area = (
        alt.Chart(df)
        .mark_area(color=WAVEFORM_BLUE, opacity=0.85,
                   line={"color": WAVEFORM_BLUE_DARK, "width": 1})
        .encode(
            x=alt.X(f"{WAVE_KEY_TIME}:Q", **x_kwargs),
            y=alt.Y(f"{WAVE_KEY_VALUE}:Q", **y_kwargs),
            tooltip=[
                alt.Tooltip(f"{WAVE_KEY_TIME}:Q", title="Time (s)", format=".1f"),
                alt.Tooltip(f"{WAVE_KEY_VALUE}:Q", title=y_title or WAVE_KEY_VALUE, format=".1f"),
            ],
        )
    )
    chart = area
    for overlay in overlays:
        chart = chart + overlay
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(grid=False)
    )

HIGHLIGHT_ORANGE = "#FF8C00"
GOOD_GREEN = "#22c55e"
BAD_RED = "#ef4444"
WARN_AMBER = "#f59e0b"
VU_LIME = "#84cc16"
WAVEFORM_BLUE       = "#4C9BE8"
WAVEFORM_BLUE_DARK  = "#2E7BC9"
LIVE_CYAN           = "#22d3ee"
MUTED_GREY          = "#888"
WORDS_BAR_VIOLET    = "#818cf8"
CONF_LINE_VIOLET    = "#a78bfa"
SCORE_PINK          = "#f472b6"

BAND_KEY_X1 = "x1"
BAND_KEY_X2 = "x2"
BAND_KEY_Y1 = "y1"
BAND_KEY_Y2 = "y2"


def overlay_band(x=None, y=None, *, color=GOOD_GREEN, opacity=0.12):
    data, enc = {}, {}
    if x is not None:
        data[BAND_KEY_X1], data[BAND_KEY_X2] = [float(x[0])], [float(x[1])]
        enc["x"], enc["x2"] = f"{BAND_KEY_X1}:Q", f"{BAND_KEY_X2}:Q"
    if y is not None:
        data[BAND_KEY_Y1], data[BAND_KEY_Y2] = [float(y[0])], [float(y[1])]
        enc["y"], enc["y2"] = f"{BAND_KEY_Y1}:Q", f"{BAND_KEY_Y2}:Q"
    return (
        alt.Chart(pd.DataFrame(data))
        .mark_rect(opacity=opacity, color=color)
        .encode(**enc)
    )

def overlay_rule(df, column, *, axis="x", color=HIGHLIGHT_ORANGE,
                 width=2, dash=(4, 3), tooltip=()):
    enc = {axis: f"{column}:Q"}
    if tooltip:
        enc["tooltip"] = list(tooltip)
    return (
        alt.Chart(df)
        .mark_rule(color=color, strokeWidth=width, strokeDash=list(dash))
        .encode(**enc)
    )

def overlay_text(df, x, *, text="text:N", color=HIGHLIGHT_ORANGE,
                 dy=-8, size=10, bold=True, y=None):
    enc = {"x": f"{x}:Q", "text": text}
    if y is not None:
        enc["y"] = f"{y}:Q"
    return (
        alt.Chart(df)
        .mark_text(color=color, dy=dy, fontSize=size,
                   fontWeight="bold" if bold else "normal")
        .encode(**enc)
    )


WAVE_SEEK_PARAM = "wave_seek"


def interval_selection(name=WAVE_SEEK_PARAM):
    return alt.selection_interval(name=name, encodings=["x"])


def interval_x_range(selection: dict, *, param=WAVE_SEEK_PARAM) -> tuple[float, float] | None:
    payload = (selection or {}).get(param) or {}
    xs = None
    for key in (WAVE_KEY_TIME, "x"):
        val = payload.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            xs = (float(val[0]), float(val[1]))
            break
    if xs is None:
        return None
    lo, hi = xs
    return (lo, hi) if lo <= hi else (hi, lo)
