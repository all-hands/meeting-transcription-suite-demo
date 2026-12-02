import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
import engine_bridge
engine_bridge.require_engine("Transcript Summary", "🤖")
import demo
from format_converter import (
    MD_MIME,
    canonical_input_format,
    input_format_list,
    loads as fc_loads,
    segments_preview,
    speaker_names,
    word_count,
    TXT_FORMAT,
)
from display_formats import exc_str, fmt_gb
from llm_widgets import (
    CLOUD_BACKENDS,
    LOCAL_OLLAMA_LABEL,
    OLLAMA_FIX_MODEL,
    cloud_key,
    live_backend_ids,
    missing_sdk_hint,
    ollama_model_input,
    ollama_stream,
    resolve_streamer,
    SPEC_KEY_ENV_VAR,
    SPEC_KEY_KEY_HELP,
    SPEC_KEY_KEY_LABEL,
    SPEC_KEY_LABEL,
    SPEC_KEY_MODELS,
    SPEC_KEY_SESSION_KEY,
)
from llm_compare import GEMMA2_COMPARE_MODEL
from llm_streams import STREAM_MAX_TOKENS, TRUNCATION_MARKER
from transcript_io import (
    loaded_meta_banner,
    load_picked_file_or_stop,
    META_KEY_FORMAT,
    META_KEY_SEGMENTS,
    META_KEY_SPEAKERS,
    META_KEY_WORDS,
)
from widgets import key_input as _key_input
from widgets import (
    demo_replay,
    flash_rerun,
    labeled_multiselect,
    labeled_selectbox,
    render_flashes,
    signature_default,
    stash_result,
    stashed_result,
    suite_header,
    suite_page_config,
    transcript_file_picker,
)
from result_render import (
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    DL_KEY_MIME,
    DL_KEY_TYPE,
    download_one,
    download_row,
)

suite_page_config("Transcript Summary", "🤖")

import prompt_store
prompt_store.set_warn_hook(st.warning)
from prompt_store import (ADD_PROMPT_PARAM_ICON, PROMPT_BUILTIN, PROMPT_CUSTOM,
                          PROMPT_KEY_CREATED, PROMPT_KEY_ICON, PROMPT_KEY_ID,
                          PROMPT_KEY_NAME, PROMPT_KEY_PROMPT, PROMPT_KEY_TYPE,
                          add_custom_prompt, delete_custom_prompt,
                          get_all_prompts, update_custom_prompt)
_DEFAULT_ICON = signature_default(add_custom_prompt, ADD_PROMPT_PARAM_ICON)

_BACKEND_LABELS = {spec[SPEC_KEY_LABEL]: key for key, spec in CLOUD_BACKENDS.items()}


def _model_select(models: list[tuple[str, str]], key: str) -> str:
    model_id, _label = labeled_selectbox("Model", models, label_fn=lambda m: m[1],
                                         key=key)
    return model_id




_TRANSCRIPT_KEY = "summary_transcript_path"

_SAMPLE_PENDING_KEY = "_sample_prompt_pending"
_NEW_PROMPT_KEY = "new_prompt_input"


def _params_from_tag(model_id: str) -> str:
    return model_id.partition(":")[2].partition("-")[0].upper()


def _show_model_comparison() -> None:
    import pandas as pd

    with st.expander("📊 Local Model Comparison (Ollama)", expanded=True):
        model_data = [
            {"Model": "llama3.2:3b", "Params": "3B", "VRAM": f"~{fmt_gb(2)}", "Context": "128k", "Notes": "Fast, lightweight"},
            {"Model": "llama3.1:8b", "Params": "8B", "VRAM": f"~{fmt_gb(5)}", "Context": "128k", "Notes": "⭐ Recommended"},
            {"Model": OLLAMA_FIX_MODEL, "Params": _params_from_tag(OLLAMA_FIX_MODEL), "VRAM": f"~{fmt_gb(5)}", "Context": "128k", "Notes": "Multilingual"},
            {"Model": "mistral:7b", "Params": "7B", "VRAM": f"~{fmt_gb(5)}", "Context": "32k", "Notes": "Good summarization"},
            {"Model": "phi3:mini", "Params": "3.8B", "VRAM": f"~{fmt_gb(3)}", "Context": "128k", "Notes": "Microsoft"},
            {"Model": "phi3:medium", "Params": "14B", "VRAM": f"~{fmt_gb(8)}", "Context": "128k", "Notes": "Higher quality"},
            {"Model": GEMMA2_COMPARE_MODEL, "Params": _params_from_tag(GEMMA2_COMPARE_MODEL), "VRAM": f"~{fmt_gb(6)}", "Context": "8k", "Notes": "Google"},
            {"Model": "gemma2:27b", "Params": "27B", "VRAM": f"~{fmt_gb(16)}", "Context": "8k", "Notes": "High quality"},
            {"Model": "mixtral:8x7b", "Params": "47B MoE", "VRAM": f"~{fmt_gb(26)}", "Context": "32k", "Notes": "Very capable"},
            {"Model": "command-r", "Params": "35B", "VRAM": f"~{fmt_gb(20)}", "Context": "128k", "Notes": "RAG optimized"},
        ]
        st.dataframe(pd.DataFrame(model_data), width="stretch", hide_index=True)
        st.caption("Install with: `ollama pull <model-name>`")


def load_transcript(path: str) -> tuple[str, dict]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")

    ext = p.suffix.lower()
    segments = fc_loads(raw, canonical_input_format(p) or TXT_FORMAT)

    if segments:
        text = segments_preview(segments)
        metadata = {
            META_KEY_SEGMENTS: len(segments),
            META_KEY_SPEAKERS: len(speaker_names(segments)),
        }
    else:
        text = raw
        metadata = {META_KEY_FORMAT: f".{ext}"}

    metadata[META_KEY_WORDS] = word_count(segments) if segments else len(text.split())

    return text, metadata


def _demo_stream(text: str):
    yield from re.findall(r"\S+\s*|\s+", text)


_RESULT_KEY = "summary_result"
RESULT_KEY_ITEMS = "items"
RESULT_KEY_HEADER = "header"
RESULT_KEY_NAME = "name"
RESULT_KEY_ID = "id"
RESULT_KEY_TEXT = "text"


def _render_analysis_results(items: list[dict], stem: str) -> None:
    for item in items:
        st.subheader(item[RESULT_KEY_HEADER])
        st.markdown(item[RESULT_KEY_TEXT])
        if TRUNCATION_MARKER in item[RESULT_KEY_TEXT]:
            st.warning(
                f"Truncated at the {STREAM_MAX_TOKENS:,}-token output cap — "
                "the model ran out of tokens before finishing this analysis."
            )
        download_one({
            DL_KEY_LABEL: item[RESULT_KEY_NAME],
            DL_KEY_DATA: item[RESULT_KEY_TEXT],
            DL_KEY_FILE_NAME: f"{stem}_{item[RESULT_KEY_ID]}.md",
            DL_KEY_MIME: MD_MIME,
            DL_KEY_KEY: f"dl_{item[RESULT_KEY_ID]}",
        })
        st.divider()
    if len(items) > 1:
        combined = "\n\n---\n\n".join(
            f"# {item[RESULT_KEY_NAME]}\n\n{item[RESULT_KEY_TEXT]}" for item in items
        )
        download_row([{
            DL_KEY_LABEL: "All results",
            DL_KEY_DATA: combined,
            DL_KEY_FILE_NAME: f"{stem}_analysis.md",
            DL_KEY_MIME: MD_MIME,
            DL_KEY_KEY: "dl_combined",
            DL_KEY_TYPE: "primary",
        }])


with st.sidebar:
    suite_header("🤖 Transcript Summary", "AI-powered transcript analysis")


    transcript_file_picker(
        state_key=_TRANSCRIPT_KEY,
        label=None,
        input_key="transcript_path_input",
        browse_key="browse_transcript",
        help="Supports: " + input_format_list(),
    )


    st.subheader("🧠 LLM Backend")
    backend = st.radio(
        "Select backend",
        [LOCAL_OLLAMA_LABEL] + [spec[SPEC_KEY_LABEL] for spec in CLOUD_BACKENDS.values()],
        key="llm_backend",
        format_func=lambda label: label + (
            " (not installed)" if label in _BACKEND_LABELS
            and missing_sdk_hint(_BACKEND_LABELS[label]) else ""),
    )

    if backend == LOCAL_OLLAMA_LABEL:
        selected_model, _ollama_reachable = ollama_model_input(
            key="ollama_model")

    elif backend in _BACKEND_LABELS:
        be = _BACKEND_LABELS[backend]
        spec = CLOUD_BACKENDS[be]
        if hint := missing_sdk_hint(be):
            st.warning(f"{backend} needs its SDK: `{hint}`.")
        if not demo.demo_mode():
            _key_input(
                spec[SPEC_KEY_KEY_LABEL], spec[SPEC_KEY_ENV_VAR], spec[SPEC_KEY_SESSION_KEY],
                f"{be}_key_input",
                help=spec.get(SPEC_KEY_KEY_HELP),
            )
        table = list(spec[SPEC_KEY_MODELS])
        known = {model_id for model_id, _label in table}
        table += [(mid, mid) for mid in live_backend_ids(be) if mid not in known]
        selected_model = _model_select(table, f"{be}_model")


st.title("🤖 Transcript Summary")
st.caption("Generate AI-powered summaries and analyses using local or API LLMs")
render_flashes()

_transcript_src, (transcript_text, transcript_meta) = load_picked_file_or_stop(
    _TRANSCRIPT_KEY, load_transcript, unset_content=_show_model_comparison)
loaded_meta_banner(_transcript_src, transcript_meta)

_DEMO = demo.demo_mode()
_replay = demo_replay("summary", _transcript_src) if _DEMO else None
_no_replay = _DEMO and _replay is None

tab_analyze, tab_prompts = st.tabs(["📝 Analyze", "⚙️ Manage Prompts"])

with tab_analyze:
    st.subheader("Select Analysis Type")

    all_prompts = get_all_prompts()

    selected_prompts = labeled_multiselect(
        "Choose analysis prompts", all_prompts,
        label_fn=lambda p: f"{p[PROMPT_KEY_ICON]} {p[PROMPT_KEY_NAME]}",
        default=[all_prompts[0]] if all_prompts else [],
        help="Select one or more analysis types to run",
    )

    if selected_prompts:
        with st.expander("📋 Selected prompts (click to view/edit)", expanded=False):
            for p in selected_prompts:
                st.markdown(f"**{p[PROMPT_KEY_ICON]} {p[PROMPT_KEY_NAME]}**")
                st.text_area(
                    "Prompt",
                    value=p[PROMPT_KEY_PROMPT],
                    height=100,
                    disabled=True,
                    key=f"view_prompt_{p[PROMPT_KEY_ID]}",
                )
                st.divider()

    st.divider()

    col_run, col_info = st.columns([2, 1])
    with col_run:
        run_analysis = st.button("🚀 Generate Analysis",
        type="primary", width="stretch", disabled=not selected_prompts or selected_model is None or _no_replay,)
    with col_info:
        if backend == LOCAL_OLLAMA_LABEL:
            st.caption(f"Using: {selected_model}")
        else:
            st.caption(f"Using: {backend}")

    if run_analysis:
        items = []

        for prompt_data in selected_prompts:
            output_container = st.empty()
            with output_container:
                st.subheader(f"{prompt_data[PROMPT_KEY_ICON]} {prompt_data[PROMPT_KEY_NAME]}")
                full_response = ""

                try:
                    if _DEMO:
                        stored = _replay[demo.FIX_KEY_RESULTS].get(prompt_data[PROMPT_KEY_ID])
                        if stored is None:
                            st.info("The demo has no precomputed result for this prompt; "
                                    "only the built-in prompts have one.")
                            continue
                        stream_fn = lambda: _demo_stream(stored)
                    elif backend == LOCAL_OLLAMA_LABEL:
                        stream_fn = lambda: ollama_stream(selected_model, prompt_data[PROMPT_KEY_PROMPT], transcript_text)
                    else:
                        be = _BACKEND_LABELS[backend]
                        if not cloud_key(be):
                            st.error(f"Please provide a {backend} key")
                            continue
                        stream_fn = resolve_streamer(be, selected_model, prompt_data[PROMPT_KEY_PROMPT], transcript_text)

                    with st.spinner(f"Analyzing with {prompt_data[PROMPT_KEY_NAME]}…"):
                        for chunk in stream_fn():
                            full_response += chunk
                            output_container.markdown(full_response + "▌")

                    items.append({
                        RESULT_KEY_ID: prompt_data[PROMPT_KEY_ID],
                        RESULT_KEY_NAME: prompt_data[PROMPT_KEY_NAME],
                        RESULT_KEY_HEADER: f"{prompt_data[PROMPT_KEY_ICON]} {prompt_data[PROMPT_KEY_NAME]}",
                        RESULT_KEY_TEXT: full_response,
                    })
                except Exception as e:
                    st.error(f"Analysis failed: {exc_str(e)}")
                else:
                    stash_result(_RESULT_KEY, _transcript_src, {RESULT_KEY_ITEMS: items})
                    output_container.empty()
            st.divider()

    previous = stashed_result(_RESULT_KEY, _transcript_src)
    if previous:
        _render_analysis_results(previous[RESULT_KEY_ITEMS], _transcript_src.stem)

with tab_prompts:
    st.subheader("Manage Analysis Prompts")

    with st.expander("➕ Create New Prompt", expanded=False):
        sample_prompt = """Analyze this transcript for [YOUR TOPIC]:

1. **Key Points**: Identify the main points related to [YOUR TOPIC]
2. **Evidence**: Quote specific passages that support each point
3. **Gaps**: Note any missing information or unclear areas
4. **Recommendations**: Suggest follow-up actions or questions

Be specific and cite the transcript where possible."""

        if st.session_state.pop(_SAMPLE_PENDING_KEY, False):
            st.session_state[_NEW_PROMPT_KEY] = sample_prompt

        new_name = st.text_input("Prompt name", placeholder="My Custom Analysis")
        new_icon = st.text_input("Icon (emoji)", value=_DEFAULT_ICON, max_chars=2)
        new_prompt = st.text_area(
            "Prompt template",
            height=200,
            placeholder="Analyze this transcript and...\n\n1. First, identify...\n2. Then, summarize...\n3. Finally, recommend...",
            help="The transcript will be appended after your prompt automatically.",
            key=_NEW_PROMPT_KEY,
        )

        if st.button("📋 Insert Sample Template"):
            st.session_state[_SAMPLE_PENDING_KEY] = True
            st.rerun()

        if _DEMO:
            st.caption("Saving prompts is off in the demo.")
        if st.button("💾 Save Prompt", type="primary",
                     disabled=not new_name or not new_prompt or _DEMO):
            add_custom_prompt(new_name, new_prompt, new_icon)
            flash_rerun(f"Saved prompt: {new_name}")
    st.divider()

    st.subheader("Existing Prompts")

    all_prompts = get_all_prompts()
    builtin = [p for p in all_prompts if p[PROMPT_KEY_TYPE] == PROMPT_BUILTIN]
    custom = [p for p in all_prompts if p[PROMPT_KEY_TYPE] == PROMPT_CUSTOM]

    st.markdown("**Built-in Prompts** (read-only)")
    for p in builtin:
        with st.expander(f"{p[PROMPT_KEY_ICON]} {p[PROMPT_KEY_NAME]}"):
            st.text_area("Prompt", value=p[PROMPT_KEY_PROMPT], height=150, disabled=True, key=f"builtin_{p[PROMPT_KEY_ID]}")

    if custom:
        st.markdown("**Custom Prompts** (editable)")
        for p in custom:
            with st.expander(f"{p[PROMPT_KEY_ICON]} {p[PROMPT_KEY_NAME]}"):
                col1, col2 = st.columns([4, 1])
                with col1:
                    edit_name = st.text_input("Name", value=p[PROMPT_KEY_NAME], key=f"edit_name_{p[PROMPT_KEY_ID]}")
                    edit_icon = st.text_input("Icon", value=p[PROMPT_KEY_ICON], key=f"edit_icon_{p[PROMPT_KEY_ID]}")
                with col2:
                    st.write("")
                if st.button("🗑️ Delete", key=f"del_{p[PROMPT_KEY_ID]}", type="secondary",
                             disabled=_DEMO):
                    delete_custom_prompt(p[PROMPT_KEY_ID])
                    flash_rerun(f"Deleted: {p[PROMPT_KEY_NAME]}")
                edit_prompt = st.text_area(
                    "Prompt",
                    value=p[PROMPT_KEY_PROMPT],
                    height=200,
                    key=f"edit_prompt_{p[PROMPT_KEY_ID]}",
                )

                if st.button("💾 Save Changes", key=f"save_{p[PROMPT_KEY_ID]}",
                             disabled=_DEMO):
                    update_custom_prompt(p[PROMPT_KEY_ID], edit_name, edit_prompt, edit_icon)
                    flash_rerun("Saved!")
                if p.get(PROMPT_KEY_CREATED):
                    st.caption(f"Created: {p[PROMPT_KEY_CREATED][:10]}")
    else:
        st.info("No custom prompts yet. Create one above!")

