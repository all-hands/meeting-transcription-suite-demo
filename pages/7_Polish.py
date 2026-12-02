import json
import sys
from pathlib import Path

import streamlit as st

WEBAPP_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(WEBAPP_DIR))

import engine_bridge
engine_bridge.require_engine("Polish", "✨")

import demo
from format_converter import (JSON_FORMAT,
                              dumps as fc_dumps,
                              loads as fc_loads,
                              format_mime as fc_format_mime,
                              format_timestamp, input_format_list,
                              segments_preview)

from widgets import (  # noqa: E402
    demo_replay as _demo_replay,
    pinned_index,
    suite_page_config,
    stash_result as _stash_result,
    stashed_result as _stashed_result,
    suite_header,
    transcript_file_picker,
    whisper_language_input as _language_input,
)
from result_render import (  # noqa: E402
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_FMT,
    DL_KEY_HELP,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    download_row as _download_row,
)
_NATIVE_FORMATS_NOTE = (
    "Transcript files only: " + input_format_list()
    + " (and .dialog). Files with any other extension, such as a "
    "benchmark .log, are not loaded."
)

engine_bridge.fresh(engine_bridge.MODULE_POLISH)
from polish import (  # noqa: E402  (engine_bridge put it on sys.path)
    CLASS_DIFF_DEL,
    CLASS_DIFF_EQ,
    CLASS_POLISH_DIFF,
    CLASS_POLISH_MODEL_LABEL,
    CLASS_POLISH_SEGMENT_HEADER,
    DEFAULT_OLLAMA_MODEL,
    DIFF_CSS,
    POLISH_LEVELS,
    LEVEL_OFF, LEVEL_PUNCT, LEVEL_PUNCT_DEDUP, LEVEL_LLM,
    char_diff_html,
    polish_segments,
)

PUNCT_PKG = "deepmultilingualpunctuation"


suite_page_config("Polish", "✨")

st.markdown(DIFF_CSS, unsafe_allow_html=True)



def _transcript_bytes(segments, fmt: str) -> str:
    return fc_dumps(segments, _coerced_save_fmt(fmt))


def _demo_segments(rows: list[dict]):
    return fc_loads(json.dumps(rows), JSON_FORMAT)



from llm_widgets import (
    stop_on_missing_key as _stop_on_missing_key,
    provider_key as _provider_key,
    ollama_catalog as _ollama_catalog,
    render_model_picker as _render_model_picker,
    PROVIDER_PIP_INSTALL,
)
from transcript_io import coerced_save_fmt as _coerced_save_fmt
from llm_compare import (
    missing_key_notice as _missing_key_notice,
    compare_slot_label as _compare_slot_label,
    compare_slot_slug as _compare_slot_slug,
    render_compare_slots as _render_compare_slots,
    fmt_elapsed as _fmt_elapsed,
    run_compare as _run_compare,
    run_single as _run_single,
    use_cache_input as _use_cache_input,
)
from transcript_io import load_transcript_or_stop as _load_transcript_or_stop, loaded_transcript_banner as _loaded_transcript_banner, save_transcript_block as _save_transcript_block
from llm_widgets import PROVIDER_OLLAMA as _PROVIDER_OLLAMA
from llm_compare import compare_lineup as _compare_lineup
from llm_compare import (
    CMP_KEY_PROVIDER,
    CMP_KEY_MODEL,
    CMP_KEY_RESULT,
    CMP_KEY_ELAPSED,
    CMP_KEY_ERROR,
)
from llm_compare import compare_mode_radio
_DEFAULT_COMPARE_LINEUP = _compare_lineup(_PROVIDER_OLLAMA)

_COMPARE_N = len(_DEFAULT_COMPARE_LINEUP)
_SINGLE_MODE = "Single polish"

_PATH_KEY = "polish_path"
_RESULT_KEY = "polish_result"
_COMPARE_RESULT_KEY = "polish_compare_result"

POLISH_KEY_SEGMENTS = "segments"
POLISH_KEY_FMT = "fmt"
POLISH_KEY_LEVEL = "level"
CMP_KEY_FMT = "fmt"
CMP_KEY_PREVIEW_N = "preview_n"
CMP_KEY_BASELINE = "baseline"
CMP_KEY_BASELINE_LV = "baseline_lv"
CMP_KEY_RESULTS = "results"

_PREVIEW_DEFAULT_SEGS = 20

_PREVIEW_LIMIT = 30

def _segment_header_html(i: int, seg) -> str:
    spk = f"  ·  [{seg.speaker}]" if seg.speaker else ""
    return (f'<div class="{CLASS_POLISH_SEGMENT_HEADER}">#{i+1:03d}  ·  '
            f"{format_timestamp(seg.start)}{spk}</div>")


with st.sidebar:
    suite_header()
    transcript_file_picker(
        state_key=_PATH_KEY,
        help=_NATIVE_FORMATS_NOTE,
    )


st.title("Polish")
st.caption(
    "Clean up an existing transcript: punctuation, capitalization, "
    "ASR repetition removal, and (optionally) LLM smoothing — single run "
    f"or {_COMPARE_N}-way model comparison."
)

src_path, segments, fmt = _load_transcript_or_stop(
    _PATH_KEY,
    note=_NATIVE_FORMATS_NOTE,
)

_loaded_transcript_banner(src_path, segments, fmt)

_DEMO = demo.demo_mode()


def _shown_elapsed(seconds: float) -> str:
    return _fmt_elapsed(seconds) + (demo.ILLUSTRATIVE_TIME if _DEMO else "")


_replay = _demo_replay("polish", src_path) if _DEMO else None
_no_replay = _DEMO and _replay is None

with st.expander(f"Original transcript (first {_PREVIEW_LIMIT} segments)", expanded=False):
    st.code(segments_preview(segments, limit=_PREVIEW_LIMIT) or "(empty)", language="text")

st.divider()


mode = compare_mode_radio(
    _SINGLE_MODE, _COMPARE_N,
    key="polish_mode",
    help=(
        "Single polish — run one configuration end-to-end and save the result.\n"
        f"Compare {_COMPARE_N} models — run the lineup's LLM configs on a preview slice, see them "
        "side-by-side with character-level diffs, then promote your favourite "
        "to a full run."
    ),
)


language = _language_input(
    st, key="polish_language",
    label="Language hint (optional)",
    help="Helps LLM tier; ignored by punct/dedup. Auto-detect if blank.",
)


if mode == _SINGLE_MODE:
    st.subheader("Polish settings")

    level = st.radio(
        "Polish level",
        list(POLISH_LEVELS),
        index=pinned_index(POLISH_LEVELS, LEVEL_PUNCT_DEDUP),
        help=(
            f"{LEVEL_OFF:<12} — no change\n"
            f"{LEVEL_PUNCT:<12} — punctuation + capitalization ({PUNCT_PKG})\n"
            f"{LEVEL_PUNCT_DEDUP:<12} — punct + remove ASR back-to-back repetitions\n"
            f"{LEVEL_LLM:<12} — punct + dedup + LLM smoothing (Ollama or cloud API)"
        ),
        horizontal=True,
        key="single_level",
    )

    provider: str = _PROVIDER_OLLAMA
    model: str | None = None
    if level == LEVEL_LLM:
        provider, model = _render_model_picker(
            key_prefix="single",
            default_model=DEFAULT_OLLAMA_MODEL,
            label="LLM provider",
        )

    st.divider()

    use_cache = _use_cache_input(
        "polish_use_cache",
        help="If unchecked, forces the LLM to re-evaluate every segment "
             "instead of reading from disk cache.",
    )

    run_clicked = st.button("Run polish",
    type="primary", width="stretch", disabled=(level == LEVEL_OFF) or _no_replay,
    help=f"Disabled when level={LEVEL_OFF} (nothing to do).",)
    if level == LEVEL_OFF:
        st.info(
            "Pick a polish level above to enable the run button. "
            f"**{LEVEL_PUNCT_DEDUP}** is a good starting point — local, fast, deterministic."
        )

    if run_clicked:
        if level == LEVEL_LLM:
            _stop_on_missing_key(provider)

        if _DEMO:
            _stored = _replay[demo.FIX_KEY_SINGLE][level]
            polished = _demo_segments(_stored[demo.FIX_KEY_SEGMENTS])
            elapsed = _stored[demo.FIX_KEY_ELAPSED]
        else:
            polished, elapsed = _run_single(
                lambda cb: polish_segments(
                    segments,
                    level=level,
                    provider=provider,
                    model=model,
                    language=language,
                    use_cache=use_cache,
                    api_key=_provider_key(provider),
                    progress_cb=cb,
                ),
                verb="Polishing",
                unit="segments",
                spinner=f"Running level={level} polish…",
                error_label="Polish failed",
                error_help=(
                    f"If you picked `{LEVEL_PUNCT}` or higher, the most likely cause is a "
                    "missing optional dependency. Install with one of:\n\n"
                    "```\n"
                    f"pip install {PUNCT_PKG}\n"
                    + "".join(
                        f"{cmd}  # only for --provider {pid}\n"
                        for pid, cmd in PROVIDER_PIP_INSTALL.items()
                    )
                    + "```"
                ),
            )

        st.success(f"Done in {_shown_elapsed(elapsed)} — {len(polished)} segments polished.")

        _stash_result(_RESULT_KEY, src_path, {
            POLISH_KEY_SEGMENTS: polished,
            POLISH_KEY_FMT:      fmt,
            POLISH_KEY_LEVEL:    level,
        })

    result = _stashed_result(_RESULT_KEY, src_path)
    if result:
        polished = result[POLISH_KEY_SEGMENTS]
        n_show = min(_PREVIEW_LIMIT, len(segments))

        st.divider()
        st.subheader("Result")

        with st.expander(f"Before / after (first {_PREVIEW_LIMIT} segments)", expanded=True):
            col_a, col_b = st.columns(2)
            with col_a:
                st.caption("Original")
                st.code(segments_preview(segments, limit=n_show), language="text")
            with col_b:
                st.caption(f"Polished ({result[POLISH_KEY_LEVEL]})")
                st.code(segments_preview(polished, limit=n_show), language="text")

        with st.expander(f"Character-level diff (first {_PREVIEW_LIMIT} segments)", expanded=True):
            html_chunks: list[str] = []
            for i, (orig, pol) in enumerate(zip(segments[:n_show], polished[:n_show])):
                html_chunks.append(_segment_header_html(i, orig))
                html_chunks.append(char_diff_html(orig.text, pol.text) or
                                   f'<span class="{CLASS_POLISH_DIFF} {CLASS_DIFF_EQ}">(no change)</span>')
            st.markdown("\n".join(html_chunks), unsafe_allow_html=True)
            st.caption(
                "Green = added by polish · Red strikethrough = removed by polish."
            )

        out_path = _save_transcript_block(
            src_path, polished, result[POLISH_KEY_FMT],
            suffix=f"polished_{result[POLISH_KEY_LEVEL].replace('+', '-')}",
            key="polish_out_path",
            header="**Save polished transcript**",
        )
        _download_row([{
            DL_KEY_LABEL: Path(out_path).name,
            DL_KEY_DATA: _transcript_bytes(polished, result[POLISH_KEY_FMT]),
            DL_KEY_FILE_NAME: Path(out_path).name,
            DL_KEY_MIME: fc_format_mime(_coerced_save_fmt(result[POLISH_KEY_FMT])),
        }])


else:
    st.subheader(f"Compare {_COMPARE_N} LLM polish configurations")
    st.caption(
        f"Run {_COMPARE_N} (provider, model) configurations on a preview slice, then "
        "see each model's output stacked under the original with a "
        "character-level diff. The on-disk cache means re-runs are free."
    )

    _, ollama_installed = _ollama_catalog()

    n_default = min(_PREVIEW_DEFAULT_SEGS, len(segments))
    preview_n = st.slider(
        "Preview length (segments)",
        min_value=1,
        max_value=len(segments),
        value=n_default,
        help=(
            "Polishing one segment with a 7B local LLM costs roughly 0.5-2 s. "
            f"Comparing {_COMPARE_N} models on {_PREVIEW_DEFAULT_SEGS} segments takes ~1-2 minutes the first "
            "time, then is instant on cache hits."
        ),
    )

    BASELINE_ORIGINAL = "original (raw ASR)"
    pre_tier = st.radio(
        "Diff baseline",
        [BASELINE_ORIGINAL, f"after {LEVEL_PUNCT_DEDUP}"],
        horizontal=True,
        help=(
            "Compares the LLM output against either the raw ASR text or the "
            f"{LEVEL_PUNCT_DEDUP}-cleaned text. Use 'after {LEVEL_PUNCT_DEDUP}' to isolate "
            "what the LLM is adding on top of the deterministic clean-up."
        ),
    )

    st.divider()
    st.markdown(f"**Pick {_COMPARE_N} model configurations**")
    configs = _render_compare_slots(
        default_lineup=_DEFAULT_COMPARE_LINEUP,
        ollama_installed=ollama_installed,
    )

    st.divider()

    _missing_key_notice(configs, block=False)

    use_cache = _use_cache_input(
        "polish_cmp_use_cache",
        help="If unchecked, forces the LLM to re-evaluate every segment "
             "instead of reading from disk cache.",
    )

    run_compare = st.button(f"Run {_COMPARE_N}-way comparison",
    type="primary", width="stretch", disabled=_no_replay)
    if _DEMO:
        st.caption("In the demo the comparison replays the default lineup above.")

    if run_compare:
        slice_segs = segments[:preview_n]

        baseline_level = LEVEL_OFF if pre_tier == BASELINE_ORIGINAL else LEVEL_PUNCT_DEDUP
        if baseline_level == LEVEL_OFF:
            baseline = slice_segs
        elif _DEMO:
            baseline = _demo_segments(
                _replay[demo.FIX_KEY_SINGLE][LEVEL_PUNCT_DEDUP][demo.FIX_KEY_SEGMENTS])[:preview_n]
        else:
            with st.spinner(f"Computing diff baseline ({LEVEL_PUNCT_DEDUP})…"):
                baseline = polish_segments(slice_segs, level=LEVEL_PUNCT_DEDUP, use_cache=use_cache)

        if _DEMO:
            results = [{
                CMP_KEY_PROVIDER: slot[demo.FIX_KEY_PROVIDER],
                CMP_KEY_MODEL:    slot[demo.FIX_KEY_MODEL],
                CMP_KEY_RESULT:   _demo_segments(slot[demo.FIX_KEY_SEGMENTS])[:preview_n],
                CMP_KEY_ELAPSED:  slot[demo.FIX_KEY_ELAPSED] * preview_n / len(segments),
                CMP_KEY_ERROR:    None,
            } for slot in _replay[demo.FIX_KEY_COMPARE][demo.FIX_KEY_SLOTS]]
        else:
            results = _run_compare(
                configs,
                lambda cfg, cb: polish_segments(
                    slice_segs,
                    level=LEVEL_LLM,
                    provider=cfg[CMP_KEY_PROVIDER],
                    model=cfg[CMP_KEY_MODEL],
                    language=language,
                    use_cache=use_cache,
                    api_key=_provider_key(cfg[CMP_KEY_PROVIDER]),
                    progress_cb=cb,
                ),
                error_payload=slice_segs,
            )

        _stash_result(_COMPARE_RESULT_KEY, src_path, {
            CMP_KEY_FMT:         fmt,
            CMP_KEY_PREVIEW_N:   preview_n,
            CMP_KEY_BASELINE:    baseline,
            CMP_KEY_BASELINE_LV: baseline_level,
            CMP_KEY_RESULTS:     results,
        })

    cmp = _stashed_result(_COMPARE_RESULT_KEY, src_path)
    if cmp:
        st.divider()
        st.subheader("Comparison")

        stats_cols = st.columns(_COMPARE_N)
        for col, r in zip(stats_cols, cmp[CMP_KEY_RESULTS]):
            with col:
                if r[CMP_KEY_ERROR]:
                    st.error(f"**{_compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}**\n\n{r[CMP_KEY_ERROR]}")
                else:
                    st.metric(
                        _compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL]),
                        _shown_elapsed(r[CMP_KEY_ELAPSED]),
                        f"{cmp[CMP_KEY_PREVIEW_N]} segs",
                    )

        st.caption(
            f"Baseline: **{cmp[CMP_KEY_BASELINE_LV]}** · "
            "Green = added by the model, red strikethrough = removed by the model."
        )

        baseline_segs = cmp[CMP_KEY_BASELINE]

        for i in range(cmp[CMP_KEY_PREVIEW_N]):
            base = baseline_segs[i]
            with st.container(border=True):
                st.markdown(_segment_header_html(i, base), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="{CLASS_POLISH_MODEL_LABEL}">baseline ({cmp[CMP_KEY_BASELINE_LV]})</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="{CLASS_POLISH_DIFF} {CLASS_DIFF_EQ}">{base.text}</span>',
                    unsafe_allow_html=True,
                )

                for r in cmp[CMP_KEY_RESULTS]:
                    label = _compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])
                    if r[CMP_KEY_ERROR]:
                        st.markdown(
                            f'<div class="{CLASS_POLISH_MODEL_LABEL}">{label} '
                            f'<span class="{CLASS_DIFF_DEL}">FAILED</span></div>',
                            unsafe_allow_html=True,
                        )
                        continue
                    pol_text = r[CMP_KEY_RESULT][i].text
                    diff_html = char_diff_html(base.text, pol_text) or \
                    f'<span class="{CLASS_POLISH_DIFF} {CLASS_DIFF_EQ}">(identical)</span>'
                    st.markdown(
                        f'<div class="{CLASS_POLISH_MODEL_LABEL}">{label}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(diff_html, unsafe_allow_html=True)

        st.divider()
        _dl_fmt = _coerced_save_fmt(cmp[CMP_KEY_FMT])
        st.markdown("**Download per-model preview slice**")
        _download_row([
            {DL_KEY_LABEL: _compare_slot_label(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL]),
             DL_KEY_DATA: None if r[CMP_KEY_ERROR] else _transcript_bytes(r[CMP_KEY_RESULT], cmp[CMP_KEY_FMT]),
             DL_KEY_FILE_NAME: (f"{src_path.stem}_compare_"
                           f"{_compare_slot_slug(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}"
                           f".{_dl_fmt}"),
             DL_KEY_FMT: _dl_fmt,
             DL_KEY_HELP: "This slot failed — nothing to download." if r[CMP_KEY_ERROR] else None,
             DL_KEY_KEY: f"dl_{_compare_slot_slug(r[CMP_KEY_PROVIDER], r[CMP_KEY_MODEL])}"}
            for r in cmp[CMP_KEY_RESULTS]
        ])
