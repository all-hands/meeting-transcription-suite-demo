import hashlib
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
from display_formats import exc_str
from native_picker import FILTER_TRANSCRIPT
from format_converter import (
    INPUT_FORMATS, INPUT_UPLOAD_SUFFIXES, canonical_input_format,
    convert_file, dumps, format_extension, input_format_list,
    input_suffixes, JSON_FORMAT, loads, MD_FORMAT_PREFIX,
    speaker_names, word_count,
)
from format_variants import (
    FMT_KEY_CATEGORY, FMT_KEY_DESCRIPTION, FMT_KEY_HAS_TIMESTAMPS, FMT_KEY_NAME,
    FORMAT_INFO, get_format_sample,
)

import demo  # noqa: E402
from widgets import (
    FILE_NOT_FOUND_MSG,
    TRANSCRIPT_PATH_PLACEHOLDER,
    file_picker,
    labeled_multiselect,
    labeled_selectbox,
    pinned_selectbox,
    progress_run,
    stash_result,
    stashed_result,
    suite_page_config,
)
from result_render import (
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    DL_KEY_DATA,
    DL_KEY_FILE_NAME,
    DL_KEY_FMT,
    DL_KEY_KEY,
    DL_KEY_LABEL,
    download_row,
    metric_row,
)


def _render_sample(fmt_key: str, sample: str) -> None:
    if fmt_key == JSON_FORMAT:
        st.code(sample, language="json")
    elif fmt_key.startswith(MD_FORMAT_PREFIX):
        st.markdown("**Rendered:**")
        st.markdown(sample)
        st.markdown("**Raw:**")
        st.code(sample, language="markdown")
    else:
        st.code(sample, language="text")



def _input_fingerprint(text: str | None, fmt: str | None) -> str:
    if not text:
        return ""
    return f"{fmt}:{hashlib.sha1(text.encode('utf-8')).hexdigest()}"


def _convert_to_formats(input_text: str, input_format: str,
                        output_formats: list[str]) -> dict[str, str]:
    segments = loads(input_text, input_format)
    if not segments and input_text.strip():
        raise ValueError(
            f"No segments could be parsed from the input as {input_format!r}. "
            "Check that the input format selection matches the file contents."
        )
    return {fmt: dumps(segments, fmt) for fmt in output_formats}


def _timestamp_notes(input_format: str, output_formats: list[str]) -> tuple[list[str], list[str]]:
    has_ts = FORMAT_INFO[input_format][FMT_KEY_HAS_TIMESTAMPS]
    names = lambda want: [FORMAT_INFO[f][FMT_KEY_NAME] for f in output_formats
                          if FORMAT_INFO[f][FMT_KEY_HAS_TIMESTAMPS] == want]
    return (names(True), []) if not has_ts else ([], names(False))


AUTO_DETECT_FMT = "Auto-detect"


def collect_batch_files(input_dir: Path,
                        input_format: str | None) -> list[Path]:
    if input_format is not None:
        return [p for suffix in input_suffixes(input_format)
                for p in input_dir.glob(f"*{suffix}")]
    candidates = [p for fmt in INPUT_FORMATS
                  for suffix in input_suffixes(fmt)
                  for p in input_dir.glob(f"*{suffix}")]
    def _sibling_order(p: Path) -> tuple:
        fmt = canonical_input_format(p)
        return (fmt != JSON_FORMAT, INPUT_FORMATS.index(fmt), p.name)

    keep: dict[str, Path] = {}
    for p in sorted(candidates, key=_sibling_order):
        keep.setdefault(p.stem, p)
    return sorted(keep.values(), key=lambda p: p.name)

INPUT_PASTE = "Paste text"
INPUT_UPLOAD = "Upload file"
INPUT_SELECT = "Select file"
INPUT_METHODS = [INPUT_PASTE, INPUT_UPLOAD, INPUT_SELECT]
PREVIEW_STATE_KEY = "fc_show_preview"
CONVERSION_STASH_KEY = "fc_conversion"
STASH_FIELD_TEXTS = "texts"
DEFAULT_OUTPUT_FORMAT = next(iter(FORMAT_INFO))

suite_page_config("Format Converter", "🔄")

st.title("🔄 Format Converter")
st.caption("Convert transcript files between different formats")

total_formats = len(FORMAT_INFO)
with_timestamps = sum(1 for f in FORMAT_INFO.values() if f[FMT_KEY_HAS_TIMESTAMPS])
without_timestamps = total_formats - with_timestamps

metric_row([
    {CELL_KEY_LABEL: "Total Formats", CELL_KEY_VALUE: total_formats},
    {CELL_KEY_LABEL: "With Timestamps", CELL_KEY_VALUE: with_timestamps},
    {CELL_KEY_LABEL: "Without Timestamps", CELL_KEY_VALUE: without_timestamps},
])

st.divider()

with st.expander("📖 Format Gallery - View All Samples", expanded=False):
    st.markdown("### Available Formats")
    st.caption("Click on any format to see a sample output")

    categories = {}
    for fmt_key, fmt_info in FORMAT_INFO.items():
        category = fmt_info[FMT_KEY_CATEGORY]
        if category not in categories:
            categories[category] = []
        categories[category].append((fmt_key, fmt_info))

    for category in dict.fromkeys(info[FMT_KEY_CATEGORY] for info in FORMAT_INFO.values()):
        st.markdown(f"#### {category}")

        formats_in_category = categories[category]

        for fmt_key, fmt_info in formats_in_category:
            timestamp_badge = "🕐 With Timestamps" if fmt_info[FMT_KEY_HAS_TIMESTAMPS] else "📝 No Timestamps"

            with st.expander(f"{fmt_info[FMT_KEY_NAME]} — {timestamp_badge}", expanded=False):
                st.markdown(f"**Description:** {fmt_info[FMT_KEY_DESCRIPTION]}")

                _render_sample(fmt_key, get_format_sample(fmt_key))

        st.divider()

st.header("📥 Input")

input_method = st.radio(
    "Input method",
    INPUT_METHODS,
    horizontal=True,
)

input_text = None
input_format = None

if input_method == INPUT_PASTE:
    input_format = st.selectbox(
        "Input format",
        INPUT_FORMATS,
        key="paste_format",
    )
    input_text = st.text_area(
        "Paste transcript here",
        height=300,
        placeholder="Paste your transcript in the selected format...",
    )

elif input_method == INPUT_UPLOAD:
    uploaded_file = st.file_uploader(
        "Upload transcript file",
        type=INPUT_UPLOAD_SUFFIXES,
    )
    if uploaded_file:
        raw_bytes = uploaded_file.read()
        try:
            input_text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            input_text = raw_bytes.decode("cp1252", errors="replace")
            st.warning("The file is not valid UTF-8; it was decoded as "
                       "Windows-1252. Check accented characters in the preview.")
        fmt_detected = canonical_input_format(uploaded_file.name)
        input_format = pinned_selectbox(
            "Input format",
            INPUT_FORMATS,
            default=fmt_detected,
            key="upload_format",
        )

else:
    file_path = file_picker(
        label=None,
        state_key="fc_input_path",
        input_key="select_path",
        browse_key="browse_btn",
        browse_label="📂",
        filter_type=FILTER_TRANSCRIPT,
        placeholder=TRANSCRIPT_PATH_PLACEHOLDER,
    )

    if file_path and Path(file_path).exists():
        try:
            input_text = Path(file_path).read_text(encoding='utf-8')
            fmt_detected = canonical_input_format(file_path)
            input_format = pinned_selectbox(
                "Input format",
                INPUT_FORMATS,
                default=fmt_detected,
                key="select_format",
            )
        except Exception as e:
            st.error(f"Error reading file: {exc_str(e)}")
    elif file_path:
        st.warning(FILE_NOT_FOUND_MSG.format(file_path))

if input_text and input_text.strip() and input_format:
    try:
        _parsed = loads(input_text, input_format)
    except Exception as e:  # noqa: BLE001 — a parser failure is the preview's finding
        st.warning(f"Could not parse the input as {input_format}: {exc_str(e)}")
    else:
        if _parsed:
            st.caption(
                f"Parses to {len(_parsed)} segments · "
                f"{len(speaker_names(_parsed))} speakers · "
                f"{word_count(_parsed):,} words"
            )
        else:
            st.warning(f"0 segments — the input does not parse as {input_format}. "
                       "Check the input format.")

st.header("📤 Output")

def _fmt_label(fmt_key: str) -> str:
    badge = "🕐" if FORMAT_INFO[fmt_key][FMT_KEY_HAS_TIMESTAMPS] else "📝"
    return f"{badge} {FORMAT_INFO[fmt_key][FMT_KEY_NAME]}"

output_formats = labeled_multiselect(
    "Output format(s)", list(FORMAT_INFO), label_fn=_fmt_label,
    default=[DEFAULT_OUTPUT_FORMAT], key="output_formats",
    help="Select one or more formats — each gets its own download button. "
         "View samples in the Format Gallery above.",
)

if output_formats:
    preview_fmt = output_formats[0]
    col1, col2 = st.columns([3, 1])
    with col1:
        st.caption(f"ℹ️ {FORMAT_INFO[preview_fmt][FMT_KEY_DESCRIPTION]}")
    with col2:
        if st.button("👁️ Preview Sample", key="preview_output_format", width="stretch"):
            st.session_state[PREVIEW_STATE_KEY] = preview_fmt

    if st.session_state.get(PREVIEW_STATE_KEY) == preview_fmt:
        with st.expander(f"Sample: {FORMAT_INFO[preview_fmt][FMT_KEY_NAME]}", expanded=True):
            _render_sample(preview_fmt, get_format_sample(preview_fmt))

if input_text and input_format in FORMAT_INFO and output_formats:
    _invented, _dropped = _timestamp_notes(input_format, output_formats)
    if _invented:
        st.warning(
            f"⚠️ The {input_format} input has no timestamps. "
            f"{', '.join(_invented)} will carry **estimated** times "
            "(word counts at ~150 words/min), not measured ones."
        )
    if _dropped:
        st.caption(
            f"ℹ️ {', '.join(_dropped)} has no timestamps — the input's "
            "timings will be dropped from that output."
        )

if st.button("🔄 Convert", type="primary", width="stretch"):
    if not input_text or not input_text.strip():
        st.error("No input text provided")
        st.stop()

    if not output_formats:
        st.error("No output format selected")
        st.stop()

    try:
        with st.spinner("Converting…"):
            outputs = _convert_to_formats(input_text, input_format, output_formats)

        st.success("✅ Conversion complete!")

        st.subheader("Preview")
        preview_text = outputs[output_formats[0]]
        st.code(preview_text[:1000] + ("…" if len(preview_text) > 1000 else ""), language="text")

        download_row([{
            DL_KEY_LABEL: FORMAT_INFO[fmt][FMT_KEY_NAME],
            DL_KEY_DATA: outputs[fmt],
            DL_KEY_FILE_NAME: f"transcript.{format_extension(fmt)}",
            DL_KEY_FMT: fmt,
            DL_KEY_KEY: f"dl_out_{fmt}",
        } for fmt in output_formats])

        stash_result(CONVERSION_STASH_KEY, _input_fingerprint(input_text, input_format),
                     {STASH_FIELD_TEXTS: outputs})

    except Exception as e:
        st.error(f"Conversion failed: {exc_str(e)}")
        import traceback
        with st.expander("Error details"):
            st.code(traceback.format_exc())

stashed = stashed_result(CONVERSION_STASH_KEY, _input_fingerprint(input_text, input_format))
if stashed:
    with st.expander("📄 Full output", expanded=False):
        texts = stashed[STASH_FIELD_TEXTS]
        for fmt, text in texts.items():
            if len(texts) > 1:
                st.markdown(f"**{FORMAT_INFO[fmt][FMT_KEY_NAME]}**")
            st.code(text, language="text")

st.divider()
st.subheader("📦 Batch Conversion")
st.caption("Convert all files in a directory")

batch_col1, batch_col2 = st.columns(2)

with batch_col1:
    input_dir = st.text_input(
        "Input directory",
        placeholder="/path/to/input/directory",
        key="batch_input_dir",
    )
    batch_input_format = st.selectbox(
        "Input format",
        [AUTO_DETECT_FMT, *INPUT_FORMATS],
        key="batch_input_format",
        help=(f"'{AUTO_DETECT_FMT}' reads each file's extension "
              f"({input_format_list()}) instead of fixing one format — "
              "same-stem siblings (one meeting saved in several formats) "
              "convert once."),
    )

with batch_col2:
    output_dir = st.text_input(
        "Output directory",
        placeholder="/path/to/output/directory",
        key="batch_output_dir",
    )
    batch_output_format = labeled_selectbox(
        "Output format", list(FORMAT_INFO), label_fn=_fmt_label,
        key="batch_output_format",
    )

if demo.demo_mode():
    st.info("Converting a folder of files works in a local install; in the demo, "
            "convert one file at a time above.")
if st.button("🔄 Convert All Files", key="batch_convert", disabled=demo.demo_mode()):
    if not input_dir or not output_dir:
        st.error("Both input and output directories are required")
        st.stop()

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        st.error(f"Input directory not found: {input_dir}")
        st.stop()

    output_path.mkdir(parents=True, exist_ok=True)

    batch_fmt = None if batch_input_format == AUTO_DETECT_FMT else batch_input_format

    files = collect_batch_files(input_path, batch_fmt)

    if not files:
        if batch_fmt is None:
            st.warning(f"No transcript files found in {input_dir}")
        else:
            st.warning(f"No {batch_input_format.upper()} files found in {input_dir}")
        st.stop()

    st.info(f"Found {len(files)} file(s) to convert")

    with progress_run("Converting files") as prog:
        success_count = 0
        error_count = 0

        for i, file_path in enumerate(files):
            try:
                output_file = output_path / (
                    f"{file_path.stem}.{format_extension(batch_output_format)}")
                convert_file(
                    file_path, output_file,
                    input_format=batch_fmt,
                    output_format=batch_output_format,
                )

                success_count += 1

            except Exception as e:
                st.warning(f"Failed to convert {file_path.name}: {exc_str(e)}")
                error_count += 1

            prog.update(
                i + 1, len(files), text=f"Converting {file_path.name}…",
            )


    st.success(
        f"✅ Batch conversion complete!\n\n"
        f"- Converted: {success_count}\n"
        f"- Failed: {error_count}\n"
        f"- Output: {output_dir}"
    )
