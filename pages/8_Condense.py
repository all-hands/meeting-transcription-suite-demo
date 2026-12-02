import sys
from pathlib import Path

import streamlit as st
import pandas as pd

WEBAPP_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(WEBAPP_DIR))

import engine_bridge
engine_bridge.require_engine("Condense", "🗜️")

import demo
from widgets import (
    demo_replay,
    pinned_index,
    pinned_selectbox,
    signature_default,
    signature_defaults,
    suite_page_config,
    stash_result,
    stashed_result,
    suite_header,
    transcript_file_picker,
)
from result_render import (
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_FMT,
    DL_KEY_HELP,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    download_row,
)

engine_bridge.fresh(engine_bridge.MODULE_POLISH)
engine_bridge.fresh(engine_bridge.MODULE_CONDENSE)

from condense import (
    AGGRESSIVENESS_LEVELS,
    PROCESSING_MODES,
    chunk_chronological,
    condense_transcript,
    calculate_compression,
)

_condense_defaults = signature_defaults(condense_transcript)

COND_KEY_AGGRESSIVENESS = "aggressiveness"
COND_KEY_MODE = "mode"
COND_KEY_INCLUDE_TIMESTAMPS = "include_timestamps"
CHUNK_KEY_DURATION_S = "duration_s"

_CHRONO_CHUNK_MIN = signature_default(chunk_chronological, CHUNK_KEY_DURATION_S) / 60

_COMPARE_PREVIEW_SEGS = 40

_PATH_KEY = "condense_path"
_RESULT_KEY = "condense_result"
_CMP_RESULT_KEY = "condense_cmp_result"

COND_KEY_TEXT = "text"
CMP_KEY_COMP = "comp"
CMP_KEY_RESULTS = "results"

COMP_KEY_ORIGINAL = "original"
COMP_KEY_CONDENSED = "condensed"
COMP_KEY_RATIO = "ratio"

suite_page_config("Condense", "🗜️")

from llm_widgets import (stop_on_missing_key, provider_key,
                         ollama_catalog as _ollama_catalog,
                         render_model_picker as _render_model_picker)
from llm_compare import (
    missing_key_notice,
    compare_slot_label,
    compare_slot_slug,
    render_compare_slots as _render_compare_slots,
    run_single,
    run_compare,
    fmt_elapsed,
    use_cache_input,
    CMP_KEY_PROVIDER,
    CMP_KEY_MODEL,
    CMP_KEY_RESULT,
    CMP_KEY_ELAPSED,
    CMP_KEY_ERROR,
)
from transcript_io import load_transcript_or_stop, loaded_transcript_banner
from format_converter import MD_MIME, TXT_FORMAT
from llm_widgets import PROVIDER_ANTHROPIC, PROVIDER_OPENAI
from llm_compare import compare_lineup, compare_mode_radio
_DEFAULT_COMPARE_LINEUP = compare_lineup(PROVIDER_ANTHROPIC)

_COMPARE_N = len(_DEFAULT_COMPARE_LINEUP)
_SINGLE_MODE = "Single condense"


def _condense_picker(**kwargs):
    return _render_model_picker(hide_providers=(PROVIDER_OPENAI,), **kwargs)


def _fluff_removed(comp: dict) -> str:
    return f"{comp[COMP_KEY_RATIO]:.1f}% fluff removed"

with st.sidebar:
    suite_header()
    transcript_file_picker(state_key=_PATH_KEY)

st.title("Condense")
st.caption("Extract distinct points and radically reduce verbosity while preserving the core arguments.")

src_path, segments, fmt = load_transcript_or_stop(_PATH_KEY)

loaded_transcript_banner(src_path, segments, fmt)

_DEMO = demo.demo_mode()


def _shown_elapsed(seconds: float) -> str:
    return fmt_elapsed(seconds) + (demo.ILLUSTRATIVE_TIME if _DEMO else "")


_replay = demo_replay("condense", src_path) if _DEMO else None
_no_replay = _DEMO and _replay is None

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    aggressiveness = pinned_selectbox(
        "Aggressiveness", AGGRESSIVENESS_LEVELS,
        default=_condense_defaults[COND_KEY_AGGRESSIVENESS],
        help="Gentle: Removes filler. Standard: Extracts bullet points per distinct idea. Ruthless: Extreme executive summary."
    )
with col2:
    process_mode = st.radio(
        "Processing Mode", PROCESSING_MODES,
        index=pinned_index(PROCESSING_MODES, _condense_defaults[COND_KEY_MODE]),
        help=f"Chronological: Processes {_CHRONO_CHUNK_MIN:.0f}-minute chunks in order. Per-Speaker: Groups all speech by one speaker before condensing."
    )
with col3:
    st.write("Additional Options")
    include_ts = st.checkbox(
        "Strict Timestamp Traceability", value=_condense_defaults[COND_KEY_INCLUDE_TIMESTAMPS],
        help="Forces the LLM to append [MM:SS - MM:SS] at the end of every bullet point."
    )
    use_cache = use_cache_input(
        "condense_use_cache",
        help="If unchecked, forces the LLM to re-generate the condensation.",
    )

st.divider()

mode = compare_mode_radio(
    _SINGLE_MODE, _COMPARE_N, label="Run Mode",
    help=f"Single: process the entire file. Compare: run {_COMPARE_N} models on the first part of the transcript.",
)

if mode == _SINGLE_MODE:
    provider, model = _condense_picker(key_prefix="single", label="LLM configuration")
    st.divider()

    if st.button("Run Condensation", type="primary", width="stretch",
                 disabled=_no_replay):
        stop_on_missing_key(provider)

        if _DEMO:
            _stored = _replay[demo.FIX_KEY_SINGLE][
                demo.condense_key(process_mode, aggressiveness, include_ts)]
            result_text, elapsed = _stored[demo.FIX_KEY_TEXT], _stored[demo.FIX_KEY_ELAPSED]
        else:
            result_text, elapsed = run_single(
                lambda cb: condense_transcript(
                    segments, mode=process_mode, aggressiveness=aggressiveness,
                    include_timestamps=include_ts, provider=provider, model=model,
                    use_cache=use_cache, api_key=provider_key(provider),
                    progress_cb=cb
                ),
                verb="Condensing chunk",
                unit="",
                spinner="Condensing transcript…",
                error_label="Condense failed",
            )

        comp = calculate_compression(segments, result_text)
        st.success(f"Done in {_shown_elapsed(elapsed)}")
        st.info(f"**Compression Fluff Metric:** Original {comp[COMP_KEY_ORIGINAL]} words ➔ Condensed {comp[COMP_KEY_CONDENSED]} words. **{_fluff_removed(comp)}!**")

        stash_result(_RESULT_KEY, src_path, {
            COND_KEY_TEXT: result_text,
        })

    res = stashed_result(_RESULT_KEY, src_path)
    if res:
        st.subheader("Condensed Result")
        st.markdown(res[COND_KEY_TEXT])

        st.divider()
        st.markdown("**Export Options**")
        out_name = f"{src_path.stem}_condensed"
        csv_data = pd.DataFrame({"Condensed Points": res[COND_KEY_TEXT].split("\n")}).to_csv(index=False)
        download_row([
            {DL_KEY_LABEL: "TXT", DL_KEY_DATA: res[COND_KEY_TEXT],
             DL_KEY_FILE_NAME: f"{out_name}.txt", DL_KEY_FMT: TXT_FORMAT},
            {DL_KEY_LABEL: "MD", DL_KEY_DATA: res[COND_KEY_TEXT],
             DL_KEY_FILE_NAME: f"{out_name}.md", DL_KEY_MIME: MD_MIME},
            {DL_KEY_LABEL: "CSV", DL_KEY_DATA: csv_data,
             DL_KEY_FILE_NAME: f"{out_name}.csv", DL_KEY_MIME: "text/csv"},
        ])


else:
    st.subheader(f"Compare {_COMPARE_N} Models")
    _, ollama_installed = _ollama_catalog()
    
    n_default = min(_COMPARE_PREVIEW_SEGS, len(segments))
    preview_n = st.slider("Preview length (segments to chunk)", 1, len(segments), n_default)

    st.divider()
    configs = _render_compare_slots(
        default_lineup=_DEFAULT_COMPARE_LINEUP,
        ollama_installed=ollama_installed,
        picker=_condense_picker,
    )

    if _DEMO and _replay is not None:
        _cmp_settings = _replay[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SETTINGS]
        st.caption("In the demo the comparison replays the default lineup above on "
                   "the whole meeting, with these options: "
                   + " · ".join(_cmp_settings.split("|")) + ".")

    if st.button("Run Comparison", type="primary", width="stretch",
                 disabled=_no_replay):
        missing_key_notice(configs, block=True)

        slice_segs = segments[:preview_n]
        if _DEMO:
            slice_segs = segments
            results = [{
                CMP_KEY_PROVIDER: slot[demo.FIX_KEY_PROVIDER],
                CMP_KEY_MODEL:    slot[demo.FIX_KEY_MODEL],
                CMP_KEY_RESULT:   slot[demo.FIX_KEY_TEXT],
                CMP_KEY_ELAPSED:  slot[demo.FIX_KEY_ELAPSED],
                CMP_KEY_ERROR:    None,
            } for slot in _replay[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SLOTS]]
        else:
            results = run_compare(
                configs,
                lambda cfg, cb: condense_transcript(
                    slice_segs, mode=process_mode, aggressiveness=aggressiveness,
                    include_timestamps=include_ts, provider=cfg[CMP_KEY_PROVIDER],
                    model=cfg[CMP_KEY_MODEL], use_cache=use_cache,
                    api_key=provider_key(cfg[CMP_KEY_PROVIDER]), progress_cb=cb,
                ),
                unit="chunks", show_cache=False, error_payload="",
            )
        for r in results:
            r[CMP_KEY_COMP] = (
                calculate_compression(slice_segs, r[CMP_KEY_RESULT]) if r[CMP_KEY_RESULT] else None
            )
        stash_result(_CMP_RESULT_KEY, src_path, {CMP_KEY_RESULTS: results})

    cmp = stashed_result(_CMP_RESULT_KEY, src_path)
    if cmp:
        st.divider()
        st.subheader("Comparison Results")
        
        cols = st.columns(_COMPARE_N)
        for col, r in zip(cols, cmp[CMP_KEY_RESULTS]):
            with col:
                st.markdown(f"### {compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}")
                if r[CMP_KEY_ERROR]:
                    st.error(r[CMP_KEY_ERROR])
                else:
                    st.success(f"{_shown_elapsed(r[CMP_KEY_ELAPSED])} | {_fluff_removed(r[CMP_KEY_COMP])}")
                    with st.container(height=500, border=True):
                        st.markdown(r[CMP_KEY_RESULT])

        st.divider()
        st.markdown("**Download per-model preview slice**")
        download_row([
            {DL_KEY_LABEL: compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL]),
             DL_KEY_DATA: None if r[CMP_KEY_ERROR] else r[CMP_KEY_RESULT],
             DL_KEY_FILE_NAME: (f"{src_path.stem}_condensed_compare_"
                                f"{compare_slot_slug(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}.txt"),
             DL_KEY_FMT: TXT_FORMAT,
             DL_KEY_HELP: "This slot failed — nothing to download." if r[CMP_KEY_ERROR] else None,
             DL_KEY_KEY: f"dl_cmp_{compare_slot_slug(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}"}
            for r in cmp[CMP_KEY_RESULTS]
        ])
