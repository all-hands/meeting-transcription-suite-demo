from __future__ import annotations

import html
from pathlib import Path
from string import Template
from typing import Optional

import numpy as np
import streamlit as st

from chart_kit import (BAD_RED, GOOD_GREEN, LIVE_CYAN,
                       VU_LIME, WARN_AMBER)
from datetime import datetime

from format_converter import (OUTPUT_EXTENSIONS, WAV_MIME, dumps,
                              format_timestamp, speaker_names,
                              word_count, write_live)
from live_asr import LiveSegment
from model_catalog import TIMESTAMP_FMT_COMPACT
from processing import to_wav_bytes
from result_render import (CELL_KEY_LABEL, CELL_KEY_VALUE, CLASS_SPEAKER_TAG,
                           DL_KEY_DATA, DL_KEY_FILE_NAME, DL_KEY_FMT,
                           DL_KEY_HELP, DL_KEY_LABEL, DL_KEY_MIME,
                           download_row, metric_row, speaker_span)
from widgets import sample_rate_hz


CSS_VU_TRACK = "vu-track"
CSS_VU_FILL = "vu-fill"
CSS_LIVE_PILL = "live-pill"
CSS_IDLE_PILL = "idle-pill"
CSS_TRANSCRIPT_CARD = "transcript-card"
CSS_TRANSCRIPT_META = "transcript-meta"
CSS_TRANSCRIPT_TEXT = "transcript-text"


st.markdown(
    Template("""
    <style>
      .$vu_track {
        background: #0f172a;
        border-radius: 10px;
        padding: 4px;
        height: 28px;
        width: 100%;
        overflow: hidden;
        border: 1px solid #1e293b;
      }
      .$vu_fill {
        height: 100%;
        border-radius: 6px;
        transition: width 80ms linear, background 200ms linear;
        background: linear-gradient(90deg, $good 0%, $lime 60%, $amber 80%, $red 100%);
      }
      .$live_pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        background: $red;
        color: white;
        font-weight: 600;
        font-size: 13px;
      }
      .$live_pill::before {
        content: "";
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: white;
        animation: pulse 1.2s infinite;
      }
      .$idle_pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        background: #334155;
        color: #cbd5e1;
        font-weight: 500;
        font-size: 13px;
      }
      @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
      }
      .$transcript_card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 8px;
      }
      .$transcript_meta {
        font-size: 12px;
        color: #94a3b8;
        margin-bottom: 4px;
      }
      .$transcript_text {
        font-size: 15px;
        line-height: 1.5;
        color: #f1f5f9;
      }
      .$speaker_tag {
        display: inline-block;
        padding: 1px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 11px;
        margin-right: 6px;
      }
    </style>
    """).substitute(good=GOOD_GREEN, lime=VU_LIME, amber=WARN_AMBER, red=BAD_RED,
                     vu_track=CSS_VU_TRACK, vu_fill=CSS_VU_FILL,
                     live_pill=CSS_LIVE_PILL, idle_pill=CSS_IDLE_PILL,
                     transcript_card=CSS_TRANSCRIPT_CARD,
                     transcript_meta=CSS_TRANSCRIPT_META,
                     transcript_text=CSS_TRANSCRIPT_TEXT,
                     speaker_tag=CLASS_SPEAKER_TAG),
    unsafe_allow_html=True,
)

LIVE_WAVE_KEY_T   = "t"
LIVE_WAVE_KEY_AMP = "amp"


def waveform_chart(audio: np.ndarray, sample_rate: int, height: int = 140, color: str = LIVE_CYAN):
    import altair as alt
    import pandas as pd

    if len(audio) == 0:
        return None
    target_points = 1000
    step = max(1, len(audio) // target_points)
    samples = audio[::step]
    df = pd.DataFrame({
        LIVE_WAVE_KEY_T: np.arange(len(samples)) * step / sample_rate,
        LIVE_WAVE_KEY_AMP: samples,
    })
    return (
        alt.Chart(df)
        .mark_line(color=color, strokeWidth=1)
        .encode(
            x=alt.X(f"{LIVE_WAVE_KEY_T}:Q", title="time (s)"),
            y=alt.Y(f"{LIVE_WAVE_KEY_AMP}:Q", title=None, scale=alt.Scale(domain=[-1, 1])),
        )
        .properties(height=height)
        .configure_axis(grid=False, domainColor="#334155", tickColor="#334155")
        .configure_view(strokeOpacity=0)
    )



def render_live_terminal(segments: list[LiveSegment], max_lines: int = 20, height: int = 460):
    visible = segments[-max_lines:]
    if not visible:
        body = '<span style="color:#6e7681;">▌ waiting for audio…</span>'
    else:
        rows = []
        for seg in visible:
            ts = format_timestamp(seg.start)
            rows.append(
                f'<div style="margin:0 0 6px 0;">'
                f'<span style="color:#6e7681;">[{ts}]</span> '
                f'{speaker_span(seg.speaker, chip=False)}'
                f'<span style="color:#e6edf3;">{html.escape(seg.text)}</span>'
                f'</div>'
            )
        body = "".join(rows)
    block = (
        f'<div style="'
        f'background:#0d1117;'
        f"font-family:'JetBrains Mono','Fira Code','SF Mono',ui-monospace,monospace;"
        f"font-size:13px;"
        f"line-height:1.55;"
        f"padding:14px 16px;"
        f"border-radius:8px;"
        f"border:1px solid #30363d;"
        f"height:{height}px;"
        f"overflow-y:auto;"
        f"box-shadow:inset 0 0 0 1px rgba(255,255,255,0.02);"
        f'">{body}</div>'
    )
    st.markdown(block, unsafe_allow_html=True)


def render_transcript_cards(segments: list[LiveSegment], max_visible: Optional[int] = None):
    visible = segments[-max_visible:] if max_visible else segments
    if not visible:
        st.caption("_Waiting for first segment…_")
        return
    blocks = []
    for seg in visible:
        ts = format_timestamp(seg.start)
        blocks.append(
            f'<div class="{CSS_TRANSCRIPT_CARD}">'
            f'<div class="{CSS_TRANSCRIPT_META}">⏱ {ts}</div>'
            f'<div class="{CSS_TRANSCRIPT_TEXT}">{speaker_span(seg.speaker, chip=True)}{html.escape(seg.text)}</div>'
            f'</div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


VIEW_CARDS = "Cards"


SESSION_TRANSCRIPT_JSON = "transcript.json"
SESSION_TRANSCRIPT_TXT = "transcript.txt"
SESSION_RECORDING_WAV = "recording.wav"


def save_session(out_dir, segments: list[LiveSegment], final_audio,
                 *, include_wav: bool = False) -> list[str]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name, text in ((SESSION_TRANSCRIPT_JSON, dumps(segments, "json")),
                       (SESSION_TRANSCRIPT_TXT, dumps(segments, "txt"))):
        path = d / name
        if not path.exists():
            path.write_text(text, encoding="utf-8")
            written.append(str(path))
    if include_wav and final_audio is not None and len(final_audio[0]) > 0:
        path = d / SESSION_RECORDING_WAV
        if not path.exists():
            path.write_bytes(to_wav_bytes(*final_audio))
            written.append(str(path))
    return written


def render_final_view(segs, final_audio, saved_dir: Optional[str] = None) -> None:
    st.markdown("### 📝 Transcript")

    total_seconds = max((s.end for s in segs), default=0.0)
    total_words = word_count(segs)
    speakers = speaker_names(segs)
    metric_row([
        {CELL_KEY_LABEL: "Duration", CELL_KEY_VALUE: format_timestamp(total_seconds)},
        {CELL_KEY_LABEL: "Segments", CELL_KEY_VALUE: len(segs)},
        {CELL_KEY_LABEL: "Words", CELL_KEY_VALUE: total_words},
        {CELL_KEY_LABEL: "Speakers", CELL_KEY_VALUE: len(speakers) if speakers else "—"},
    ])

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        show_timestamps = st.checkbox("Show timestamps", value=True)
    with col_opt2:
        show_speakers = st.checkbox("Show speakers", value=bool(speakers))
    with col_opt3:
        view_mode = st.selectbox("View", [VIEW_CARDS, "Plain text"], index=0)

    text = write_live(segs, timestamps=show_timestamps, speakers=show_speakers)

    if view_mode == VIEW_CARDS:
        render_transcript_cards(segs)
    else:
        st.text_area("Transcript", value=text, height=400, key="final_transcript",
                     label_visibility="collapsed")

    st.divider()
    st.markdown("### 💾 Downloads")
    stamp = datetime.now().strftime(TIMESTAMP_FMT_COMPACT)
    has_final_audio = final_audio is not None and len(final_audio[0]) > 0

    download_row([
    *[
        {DL_KEY_LABEL: ext, DL_KEY_DATA: dumps(segs, ext.lstrip(".")), DL_KEY_FMT: ext.lstrip("."),
         DL_KEY_FILE_NAME: f"live_transcript_{stamp}{ext}"}
        for ext in OUTPUT_EXTENSIONS
    ],
    {DL_KEY_LABEL: ".wav",
     DL_KEY_DATA: to_wav_bytes(*final_audio) if has_final_audio else None,
     DL_KEY_FILE_NAME: f"live_recording_{stamp}.wav", DL_KEY_MIME: WAV_MIME,
     DL_KEY_HELP: None if has_final_audio else "No final recording to export."},
    ])

    if saved_dir:
        st.caption(f"💾 Session auto-saved to `{saved_dir}`")

    if has_final_audio:
        audio, sr = final_audio
        with st.expander(f"🎵 Recorded audio ({sample_rate_hz(sr)})", expanded=False):
            st.audio(to_wav_bytes(audio, sr), format=WAV_MIME)
            chart = waveform_chart(audio, sample_rate=sr, height=160, color=LIVE_CYAN)
            if chart is not None:
                st.altair_chart(chart, width="stretch")
