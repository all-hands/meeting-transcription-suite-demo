from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from audio_quality import metrics_cells
from display_formats import fmt_pct, fmt_score
from transcription_scoring import (NO_SPEECH_MARKER, TS_AVG_CONFIDENCE,
                                   TS_SCORE, TS_TEXT_FULL, TS_WORD_COUNT)


DL_ARROW = "⬇"


def download_label(noun: str) -> str:
    return f"{DL_ARROW} {noun}"


DL_KEY_LABEL = "label"
DL_KEY_DATA = "data"
DL_KEY_FILE_NAME = "file_name"
DL_KEY_FMT = "fmt"
DL_KEY_MIME = "mime"
DL_KEY_KEY = "key"
DL_KEY_TYPE = "type"
DL_KEY_HELP = "help"


def download_row(items: list[dict]) -> None:
    from format_converter import format_mime, TXT_FORMAT

    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            mime = item.get(DL_KEY_MIME) or format_mime(item.get(DL_KEY_FMT, TXT_FORMAT))
            label = download_label(item[DL_KEY_LABEL])
            if item.get(DL_KEY_DATA) is None:
                st.button(label, disabled=True, width="stretch",
                          help=item.get(DL_KEY_HELP, "Nothing to download."))
            else:
                st.download_button(label, data=item[DL_KEY_DATA],
                                   file_name=item[DL_KEY_FILE_NAME], mime=mime,
                                   width="stretch", key=item.get(DL_KEY_KEY),
                                   help=item.get(DL_KEY_HELP),
                                   type=item.get(DL_KEY_TYPE, "secondary"))

def download_one(item: dict) -> None:
    from format_converter import format_mime, TXT_FORMAT

    st.download_button(
        download_label(item[DL_KEY_LABEL]), data=item[DL_KEY_DATA],
        file_name=item[DL_KEY_FILE_NAME],
        mime=item.get(DL_KEY_MIME) or format_mime(item.get(DL_KEY_FMT, TXT_FORMAT)),
        width="stretch", key=item.get(DL_KEY_KEY), help=item.get(DL_KEY_HELP),
        type=item.get(DL_KEY_TYPE, "secondary"))


CELL_KEY_LABEL = "label"
CELL_KEY_VALUE = "value"
CELL_KEY_HELP = "help"
CELL_KEY_DELTA = "delta"


def metric_row(items: list[dict]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            kwargs = {k: v for k, v in item.items() if k not in (CELL_KEY_LABEL, CELL_KEY_VALUE)}
            st.metric(item[CELL_KEY_LABEL], item[CELL_KEY_VALUE], **kwargs)


def quality_cells(m: dict) -> tuple[dict, dict, dict]:
    peak_s, snr_s, clip_s = metrics_cells(m, marks=False)
    return (
        {CELL_KEY_LABEL: "Peak", CELL_KEY_VALUE: peak_s},
        {CELL_KEY_LABEL: "SNR", CELL_KEY_VALUE: snr_s},
        {CELL_KEY_LABEL: "Clipping", CELL_KEY_VALUE: clip_s},
    )


def ts_stat_cells(ts: dict) -> tuple[dict, dict, dict]:
    words = ts.get(TS_WORD_COUNT)
    conf = ts.get(TS_AVG_CONFIDENCE)
    score = ts.get(TS_SCORE)
    return (
        {CELL_KEY_LABEL: "Words", CELL_KEY_VALUE: str(words) if words is not None else "—"},
        {CELL_KEY_LABEL: "Conf", CELL_KEY_VALUE: fmt_pct(conf) if conf is not None else "—"},
        {CELL_KEY_LABEL: "🎤 Score", CELL_KEY_VALUE: fmt_score(score) if score is not None else "—"},
    )


def audio_preview(cells: list[dict], audio, *, caption: str | None = None,
                  transcript: str | None = None) -> None:
    from format_converter import WAV_MIME

    metric_row(cells)
    if caption:
        st.caption(caption)
    if transcript and transcript != NO_SPEECH_MARKER:
        st.info(f"**Transcript:** {transcript}")
    st.audio(audio, format=WAV_MIME)


DIFF_RED = "background:#7f1d1d;color:#fca5a5"
DIFF_GREEN = "background:#14532d;color:#86efac"


def diff_html(text_a: str, text_b: str) -> str:
    import difflib

    wa, wb, out = text_a.split(), text_b.split(), []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb).get_opcodes():
        if tag == "equal":
            out.append(" ".join(wa[i1:i2]))
        elif tag in ("replace", "delete"):
            if i1 < i2:
                out.append(
                    f'<span style="{DIFF_RED};padding:1px 3px;'
                    f'border-radius:3px">{" ".join(wa[i1:i2])}</span>'
                )
            if tag == "replace" and j1 < j2:
                out.append(
                    f'<span style="{DIFF_GREEN};padding:1px 3px;'
                    f'border-radius:3px">{" ".join(wb[j1:j2])}</span>'
                )
        elif tag == "insert":
            out.append(
                f'<span style="{DIFF_GREEN};padding:1px 3px;'
                f'border-radius:3px">{" ".join(wb[j1:j2])}</span>'
            )
    return " ".join(out)


def diff_box(body: str) -> None:
    st.markdown(
        f'<div style="font-size:0.85em;line-height:1.7;border:1px solid #444;'
        f'padding:9px;border-radius:6px;min-height:60px">{body}</div>',
        unsafe_allow_html=True,
    )

ENTRY_KEY_REF_LABEL = "ref_label"
ENTRY_KEY_HEADER    = "header"
ENTRY_KEY_TEXT      = "text"
ENTRY_KEY_CAPTION   = "caption"

def ts_diff_entry(label: str, ts: dict, *, score: float | None = None,
                  ref_label: str | None = None,
                  caption: str | None = None) -> dict:
    wc = ts[TS_WORD_COUNT]
    header = f"**{label}** — {wc} w · {fmt_pct(ts[TS_AVG_CONFIDENCE])} conf"
    if score is not None:
        header += f" · 🎤 {fmt_score(score)}"

    entry = {
        ENTRY_KEY_REF_LABEL: ref_label or f"{label} ({wc} w)",
        ENTRY_KEY_HEADER:    header,
        ENTRY_KEY_TEXT:      ts[TS_TEXT_FULL],
    }
    if caption is not None:
        entry[ENTRY_KEY_CAPTION] = caption
    return entry

def diff_grid(entries: list[dict], *, key: str, select_label: str) -> None:
    st.caption(
        f"<span style='{DIFF_RED};padding:2px 6px;border-radius:3px'>"
        "red = in reference but missing here</span> &nbsp; "
        f"<span style='{DIFF_GREEN};padding:2px 6px;border-radius:3px'>"
        "green = added vs reference</span>",
        unsafe_allow_html=True,
    )
    ref_sel = st.selectbox(
        select_label,
        options=range(len(entries)),
        index=0,
        key=key,
        format_func=lambda i: entries[i][ENTRY_KEY_REF_LABEL],
    )
    ref_text = entries[ref_sel][ENTRY_KEY_TEXT]
    n_cols = min(3, len(entries))
    cols = st.columns(n_cols)
    for i, entry in enumerate(entries):
        with cols[i % n_cols]:
            st.markdown(entry[ENTRY_KEY_HEADER])
            body = (entry[ENTRY_KEY_TEXT] if i == ref_sel
                    else diff_html(ref_text, entry[ENTRY_KEY_TEXT]))
            diff_box(body)
            if entry.get(ENTRY_KEY_CAPTION):
                st.caption(entry[ENTRY_KEY_CAPTION])




SPEAKER_COLORS = [
    "#4dc9f6", "#f67019", "#f53794", "#537bc4",
    "#acc236", "#166a8f", "#00a950", "#58595b",
    "#8549ba", "#e6194b", "#3cb44b", "#ffe119",
]
SPEAKER_MUTED = "#64748b"


def speaker_color(speaker: str | None, roster: list[str] | None = None) -> str:
    if not speaker:
        return SPEAKER_MUTED
    if roster and speaker in roster:
        idx = roster.index(speaker)
    else:
        idx = sum(ord(c) for c in speaker)
    return SPEAKER_COLORS[idx % len(SPEAKER_COLORS)]

CLASS_SPEAKER_TAG = "speaker-tag"


def speaker_span(
    speaker: str | None,
    roster: list[str] | None = None,
    *,
    chip: bool = False,
    fallback: str = "",
) -> str:
    label = speaker or fallback
    if not label:
        return ""
    color = speaker_color(label, roster)
    if chip:
        return (
            f'<span class="{CLASS_SPEAKER_TAG}" style="background:{color};color:white;">'
            f'{html.escape(label)}</span>'
        )
    return (
        f'<span style="color:{color};font-weight:600;">'
        f'{html.escape(label)}</span> '
    )


def chain_failed_warning(n: int, noun: str, total: int | None = None,
                         first: str | None = None) -> None:
    scope = f"{n} of {total} {noun}" if total is not None else f"{n} {noun}"
    msg = (f"💥 {scope}{'s' if n != 1 else ''} crashed "
           "the processing chain — shown as failures, not scores.")
    if first:
        msg += f" First: {first}"
    st.warning(msg)


_PREVIEW_CHARS = 8000


def single_run_results(created_files: list[str], *, stale: bool = False) -> None:
    from format_converter import OUTPUT_EXTENSIONS
    if created_files:
        st.success(f"✅  Created {len(created_files)} file(s): {', '.join(Path(f).name for f in created_files)}")

        preview_path = None
        for fmt in OUTPUT_EXTENSIONS:
            candidate = next((f for f in created_files if f.endswith(fmt)), None)
            if candidate:
                preview_path = candidate
                break
        if preview_path is None:
            preview_path = created_files[0]

        content = Path(preview_path).read_text(encoding="utf-8")
        st.subheader("Transcript preview")
        st.text_area("Preview", value=content[:_PREVIEW_CHARS] + ("…" if len(content) > _PREVIEW_CHARS else ""),
                     height=400, label_visibility="collapsed")

        st.subheader("Downloads")
        download_row([
            {DL_KEY_LABEL: Path(f).name, DL_KEY_DATA: Path(f).read_text(encoding="utf-8"),
             DL_KEY_FILE_NAME: Path(f).name, DL_KEY_FMT: Path(f).suffix.lstrip("."),
             DL_KEY_KEY: f"dl_single_{i}"}
            for i, f in enumerate(created_files)
        ])
    elif stale:
        st.warning("Output files were created but no longer exist on disk.")
