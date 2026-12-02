from __future__ import annotations

import streamlit as st

from format_converter import (DIALOGUE_FORMAT, INPUT_UPLOAD_SUFFIXES,
                              PLAIN_FORMAT, TXT_FORMAT, canonical_input_format,
                              word_count)
from display_formats import exc_str

import engine_bridge

engine_bridge.ensure_path()
import polish as _polish

_ACCEPTED_SUFFIXES = ", ".join(f".{s}" for s in INPUT_UPLOAD_SUFFIXES)


def load_picked_file_or_stop(state_key: str, loader, *,
                             noun: str = "transcript",
                             note: str | None = None,
                             unset_content=None):
    from pathlib import Path
    path_str = st.session_state.get(state_key, "").strip()
    if not path_str or not Path(path_str).exists():
        msg = f"Pick a {noun} file in the sidebar to get started."
        st.info(msg if note is None else f"{msg} {note}")
        if unset_content is not None:
            unset_content()
        st.stop()
    src_path = Path(path_str)
    if not src_path.suffix or canonical_input_format(src_path.suffix) is None:
        st.warning(
            f"`{src_path.name}` is not a transcript file, so it was not loaded. "
            f"Pick a {noun} in one of these formats: {_ACCEPTED_SUFFIXES}.")
        st.session_state[state_key] = ""
        st.stop()
    try:
        return src_path, loader(src_path)
    except Exception as exc:  # noqa: BLE001 — any loader failure is page-fatal
        st.error(f"Failed to load {noun}: {exc_str(exc)}")
        st.stop()


def load_transcript_or_stop(state_key: str, *, noun: str = "transcript",
                            note: str | None = None) -> tuple:
    src_path, (segments, fmt) = load_picked_file_or_stop(
        state_key, _polish.load_transcript, noun=noun, note=note)
    if not segments:
        st.warning(
            f"Loaded `{src_path.name}` but it contains {_segments_clause(len(segments))}. "
            "The file may be empty or in an unrecognised format."
        )
        st.stop()
    return src_path, segments, fmt


def _segments_clause(n: int) -> str:
    return f"**{n} segments**"

def _words_clause(n: int) -> str:
    return f"{n:,} words"

def loaded_transcript_banner(src_path, segments, fmt: str) -> None:
    st.success(
        f"Loaded `{src_path.name}` ({fmt}, {_segments_clause(len(segments))}, "
        f"{_words_clause(word_count(segments))})"
    )


META_KEY_FORMAT   = "format"
META_KEY_SEGMENTS = "segments"
META_KEY_SPEAKERS = "speakers"
META_KEY_WORDS    = "words"

def loaded_meta_banner(src_path, meta: dict) -> None:
    clauses = [meta.get(META_KEY_FORMAT, TXT_FORMAT).lstrip(".")]
    if meta.get(META_KEY_SEGMENTS):
        clauses.append(_segments_clause(meta[META_KEY_SEGMENTS]))
        if meta.get(META_KEY_SPEAKERS, 1) > 1:
            clauses.append(f"{meta[META_KEY_SPEAKERS]} speakers")
    clauses.append(_words_clause(meta[META_KEY_WORDS]))
    st.success(f"Loaded `{src_path.name}` ({', '.join(clauses)})")

def coerced_save_fmt(fmt: str) -> str:
    return TXT_FORMAT if fmt in (TXT_FORMAT, DIALOGUE_FORMAT, PLAIN_FORMAT) else fmt


def save_transcript_block(
    src_path, segments, fmt: str, *, suffix: str, key: str,
    header: str | None = None,
) -> str:
    fmt = coerced_save_fmt(fmt)
    if header:
        st.markdown(header)
    suggested = src_path.parent / f"{src_path.stem}_{suffix}.{fmt}"
    out_path = st.text_input(
        "Output path", value=str(suggested), key=key,
    )
    if st.button("Save to disk", width="stretch", type="primary"):
        from widgets import DEMO_PATH_REFUSED, demo_path_allowed
        if not demo_path_allowed(out_path):
            st.error(DEMO_PATH_REFUSED)
            return out_path
        try:
            _polish.save_transcript(segments, out_path, fmt)
            st.success(f"Saved to `{out_path}`")
        except Exception as exc:  # noqa: BLE001 — surface any writer failure
            st.error(f"Save failed: {exc_str(exc)}")
    return out_path

