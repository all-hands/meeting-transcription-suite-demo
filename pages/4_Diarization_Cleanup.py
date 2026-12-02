import sys
from pathlib import Path

import streamlit as st

WEBAPP_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(WEBAPP_DIR))

import engine_bridge
engine_bridge.require_engine("Diarization Cleanup", "🧹")

from transcript_io import loaded_transcript_banner, load_transcript_or_stop, save_transcript_block


from format_converter import UNKNOWN_SPEAKER, format_timestamp, input_format_list
from display_formats import fmt_duration
from model_catalog import DIAR_BACKEND_WHISPERX

engine_bridge.fresh(engine_bridge.MODULE_DIARIZATION_CLEANUP)
from diarization_cleanup import (
    HALLUCINATION_REPEATS,
    RAPID_SWITCH_GAP_S,
    SHORT_SEGMENT_S,
    analyze_quality,
    full_cleanup,
    is_hallucination,
    merge_speakers,
    reassign_speaker,
)
from transcribe_meeting import Segment

from widgets import (
    flash_rerun,
    optional_slider,
    pinned_selectbox,
    render_flashes,
    signature_defaults,
    suite_header,
    suite_page_config,
    transcript_file_picker,
)
from result_render import (
    CELL_KEY_LABEL,
    CELL_KEY_VALUE,
    CELL_KEY_HELP,
    CELL_KEY_DELTA,
    metric_row,
    speaker_color,
    speaker_span,
)

_CLEANUP_DEFAULTS = signature_defaults(full_cleanup)

CLEANUP_KEY_MERGE_GAP_S = "merge_gap_s"
CLEANUP_KEY_MIN_DURATION_S = "min_duration_s"
CLEANUP_KEY_HALLUCINATION_THRESHOLD = "hallucination_threshold"


_STATE_PATH = "diar_path"
_STATE_ORIGINAL = "diar_original_segments"
_STATE_WORKING = "diar_working_segments"
_STATE_LOADED_FILE = "diar_loaded_file"
_STATE_UNDO = "diar_undo_stack"
_KEY_PAGE = "diar_page"
_KEY_OUT_PATH = "diar_out_path"
_KEY_SPK_PREFIX = "spk_"

STATS_KEY_ORIGINAL = "original_segments"
STATS_KEY_CLEANED = "cleaned_segments"
STATS_KEY_REMOVED_HALLUC = "removed_hallucinations"
STATS_KEY_REDUCTION_PCT = "reduction_pct"

suite_page_config("Diarization Cleanup", "🧹")




with st.sidebar:
    suite_header()
    transcript_file_picker(
        state_key=_STATE_PATH,
        help=f"Load a diarized transcript ({input_format_list()}).",
    )


st.title("🧹 Diarization Cleanup")
st.caption(
    "Fix speaker misassignments, merge fragmented segments, "
    "and remove ASR hallucinations from your diarized transcript."
)

def _fmt_reduction(pct: float) -> str:
    return f"{pct:.1f}%"

def _clear_speaker_pickers(state) -> None:
    for k in [k for k in state if k.startswith(_KEY_SPK_PREFIX)]:
        del state[k]

def _push_undo(state, label: str, segments) -> None:
    state.setdefault(_STATE_UNDO, []).append((label, list(segments)))


def _replace_working(state, label: str, segments) -> None:
    _push_undo(state, label, state[_STATE_WORKING])
    state[_STATE_WORKING] = segments
    _clear_speaker_pickers(state)

def _pop_undo(state):
    stack = state.get(_STATE_UNDO)
    return stack.pop() if stack else None

def _file_fingerprint(path) -> str:
    return f"{path}|{path.stat().st_mtime_ns}"

src_path, segments, fmt = load_transcript_or_stop(
    _STATE_PATH, noun="diarized transcript",
)

if (_STATE_ORIGINAL not in st.session_state
        or st.session_state.get(_STATE_LOADED_FILE) != _file_fingerprint(src_path)):
    st.session_state[_STATE_ORIGINAL] = list(segments)
    st.session_state[_STATE_WORKING] = list(segments)
    st.session_state[_STATE_LOADED_FILE] = _file_fingerprint(src_path)
    st.session_state[_STATE_UNDO] = []

working = st.session_state[_STATE_WORKING]

loaded_transcript_banner(src_path, working, fmt)

render_flashes()

st.divider()
st.subheader("📊 Quality Diagnostics")

q = analyze_quality(working)
all_speakers = sorted(q.speaker_segment_counts.keys())

metric_row([
    {CELL_KEY_LABEL: "Segments", CELL_KEY_VALUE: q.total_segments},
    {CELL_KEY_LABEL: "Speakers", CELL_KEY_VALUE: q.total_speakers,
     CELL_KEY_HELP: "Number of unique speaker labels detected."},
    {CELL_KEY_LABEL: "⚡ Short (<{:.0f}s)".format(SHORT_SEGMENT_S), CELL_KEY_VALUE: q.short_segments,
     CELL_KEY_HELP: f"Segments shorter than {SHORT_SEGMENT_S:g} seconds — often diarization fragments."},
    {CELL_KEY_LABEL: "🔁 Rapid Switches", CELL_KEY_VALUE: q.rapid_switches,
     CELL_KEY_HELP: f"Speaker changes where the gap between segments is < {RAPID_SWITCH_GAP_S:g}s. "},
    {CELL_KEY_LABEL: "🗑️ Hallucinations", CELL_KEY_VALUE: q.hallucination_candidates,
     CELL_KEY_HELP: f"Segments where a word or phrase is repeated {HALLUCINATION_REPEATS}+ times. "},
])

with st.expander("Speaker breakdown", expanded=False):
    for spk in all_speakers:
        count = q.speaker_segment_counts[spk]
        st.markdown(
            f'<span style="color:{speaker_color(spk, all_speakers)}; font-weight:bold">●</span> '
            f"{speaker_span(spk, all_speakers)}: {count} segments",
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("⚙️ Automatic Cleanup")

with st.expander(
    "ℹ️ What does automatic cleanup do?",
    expanded=False,
):
    st.info(f"If you used **{DIAR_BACKEND_WHISPERX}** for diarization, you may not need to run this cleanup at all. WhisperX handles word-level alignments and typically avoids short fragments and phantom speaker glitches natively.")
    st.markdown(
        """
**Merge adjacent same-speaker segments**: When Pyannote splits one person's
sentence across multiple segments, this merges them back together if the gap
between them is small enough.

> *Example:* `SPEAKER_02: "Slowly. They keep floating"` + `SPEAKER_02: "off the cooling rack"`
> → `SPEAKER_02: "Slowly. They keep floating off the cooling rack"`

**Absorb short fragments**: Sub-second segments like `SPEAKER_06: "of"` are
almost always diarization errors. This absorbs them into the nearest neighbor.

**Remove hallucinations**: The ASR model sometimes hallucinates during silence
or background noise, producing garbage like `"nine nine nine nine nine..."` or
`"I'm so hungry I'm so hungry I'm so hungry..."`. This detects and removes those.
"""
    )

ac1, ac2, ac3 = st.columns(3)
with ac1:
    do_merge, merge_gap = optional_slider(
        "Merge same-speaker", "Max gap (seconds)",
        0.0, 10.0, _CLEANUP_DEFAULTS[CLEANUP_KEY_MERGE_GAP_S], 0.5,
        toggle_value=True,
        help="Maximum silence gap between same-speaker segments to still merge them.",
        toggle_help="Merge consecutive segments from the same speaker if the gap is ≤ N seconds.",
    )

with ac2:
    do_absorb, min_dur = optional_slider(
        "Absorb short fragments", "Min duration (seconds)",
        0.0, 2.0, _CLEANUP_DEFAULTS[CLEANUP_KEY_MIN_DURATION_S], 0.1,
        toggle_value=True,
        help="Segments shorter than this are absorbed.",
        toggle_help="Absorb segments shorter than N seconds into the nearest neighbor.",
    )

with ac3:
    do_halluc, halluc_thresh = optional_slider(
        "Remove hallucinations", "Repeat threshold",
        3, 15, _CLEANUP_DEFAULTS[CLEANUP_KEY_HALLUCINATION_THRESHOLD], 1,
        toggle_value=True,
        help="Minimum number of word repeats to flag as hallucination.",
        toggle_help=f'Remove segments where a word is repeated {HALLUCINATION_REPEATS}+ times (e.g., "nine nine nine...").',
    )

run_cleanup = st.button("🧹 Run Automatic Cleanup",
type="primary", width="stretch", )

if run_cleanup:
    cleaned, stats = full_cleanup(
        working,
        merge_same_speaker=do_merge,
        merge_gap_s=merge_gap,
        absorb_short=do_absorb,
        min_duration_s=min_dur,
        remove_hallucinations=do_halluc,
        hallucination_threshold=halluc_thresh,
    )
    _replace_working(st.session_state, "Automatic cleanup", cleaned)
    working = cleaned

    flash_rerun(
        f"Cleanup complete! "
        f"**{stats[STATS_KEY_ORIGINAL]}** → **{stats[STATS_KEY_CLEANED]}** segments "
        f"({_fmt_reduction(stats[STATS_KEY_REDUCTION_PCT])} reduction). "
        f"Hallucinations removed: **{stats[STATS_KEY_REMOVED_HALLUC]}**."
    )


st.divider()
st.subheader("🏷️ Speaker Management")

with st.expander(
    "ℹ️ When to use speaker management",
    expanded=False,
):
    st.markdown(
        """
**Rename a speaker**: Change `SPEAKER_05` to `Dr. Smith` for readability.

**Merge two speakers**: If Pyannote created `SPEAKER_05` and `SPEAKER_06`
for the same person (common when someone's voice changes pitch), merge them
into one label. Adjacent segments will be auto-merged afterwards.

> *Example:* two adjacent segments where `SPEAKER_05` and `SPEAKER_06`
> are clearly the same person mid-sentence. Merging `SPEAKER_06` into `SPEAKER_05`
> fixes this.
"""
    )

sc1, sc2 = st.columns(2)
with sc1:
    st.markdown("**Rename speaker**")
    rename_from = st.selectbox("From", all_speakers, key="rename_from")
    rename_to = st.text_input("To", value="", key="rename_to", placeholder="New name")
    if st.button("Rename", key="btn_rename", width="stretch"):
        if rename_to.strip():
            renamed = reassign_speaker(working, rename_from, rename_to.strip())
            _replace_working(st.session_state,
                             f"Rename {rename_from} → {rename_to.strip()}", renamed)
            working = renamed
            flash_rerun(f"Renamed {rename_from} → {rename_to.strip()}")

with sc2:
    st.markdown("**Merge speakers into one**")
    merge_sources = st.multiselect(
        "Select speakers to merge",
        all_speakers,
        key="merge_sources",
    )
    merge_target = st.selectbox(
        "Merge into",
        all_speakers,
        key="merge_target",
    )
    if st.button("Merge", key="btn_merge", width="stretch"):
        if merge_sources:
            merged = merge_speakers(working, merge_sources, merge_target)
            _replace_working(st.session_state,
                             f"Merge {', '.join(merge_sources)} → {merge_target}", merged)
            working = merged
            flash_rerun(
                f"Merged {', '.join(merge_sources)} → {merge_target}"
            )


st.divider()
st.subheader("📝 Interactive Transcript Editor")

with st.expander(
    "ℹ️ How to use the editor",
    expanded=False,
):
    st.markdown(
        """
Browse the transcript segment by segment. Each segment shows:
- **Timestamp** and **duration**
- **Speaker** (color-coded)
- **Text** content
- **Flags** for potential problems (short, hallucination, rapid switch)

Use the **Delete** button to remove problematic segments, or **Reassign**
to change a segment's speaker label.
"""
    )

SEGS_PER_PAGE = 50
total_pages = max(1, (len(working) + SEGS_PER_PAGE - 1) // SEGS_PER_PAGE)

page_col1, page_col2, page_col3 = st.columns([1, 3, 1])
with page_col2:
    current_page = st.number_input(
        f"Page (1-{total_pages})",
        min_value=1, max_value=total_pages, value=1,
        key=_KEY_PAGE,
    )

start_idx = (current_page - 1) * SEGS_PER_PAGE
end_idx = min(start_idx + SEGS_PER_PAGE, len(working))
page_segments = working[start_idx:end_idx]

current_speakers = sorted(set(s.speaker or UNKNOWN_SPEAKER for s in working))

for i, seg in enumerate(page_segments):
    global_idx = start_idx + i
    duration = seg.end - seg.start
    spk = seg.speaker or UNKNOWN_SPEAKER

    flags = []
    if duration < SHORT_SEGMENT_S:
        flags.append("⚡ short")
    if is_hallucination(seg.text):
        flags.append("🗑️ hallucination")
    if len(seg.text.split()) <= 1:
        flags.append("📌 single word")
    if global_idx > 0:
        prev = working[global_idx - 1]
        if prev.speaker != seg.speaker and (seg.start - prev.end) < RAPID_SWITCH_GAP_S:
            flags.append("🔁 rapid switch")

    flag_str = " ".join(flags)

    with st.container(border=True):
        hcol1, hcol2, hcol3, hcol4 = st.columns([1, 1, 5, 2])
        with hcol1:
            st.caption(f"#{global_idx + 1}")
            st.caption(fmt_duration(duration))
        with hcol2:
            st.markdown(speaker_span(spk, current_speakers), unsafe_allow_html=True)
            ts = f"{format_timestamp(seg.start)} → {format_timestamp(seg.end)}"
            st.caption(ts)
        with hcol3:
            if flags:
                st.caption(flag_str)
            st.markdown(seg.text)
        with hcol4:
            new_spk = pinned_selectbox(
                "Speaker",
                current_speakers,
                default=spk,
                key=f"spk_{global_idx}",
                label_visibility="collapsed",
            )
            if new_spk != spk:
                _push_undo(st.session_state, f"Reassign segment #{global_idx + 1}",
                           working)
                working[global_idx] = Segment(
                    start=seg.start, end=seg.end,
                    text=seg.text, speaker=new_spk,
                )
                st.session_state[_STATE_WORKING] = working

            if st.button("🗑️", key=f"del_{global_idx}", help="Delete this segment"):
                _replace_working(
                    st.session_state, f"Delete segment #{global_idx + 1}",
                    working[:global_idx] + working[global_idx + 1:])
                st.rerun()


st.divider()
original = st.session_state[_STATE_ORIGINAL]

reduction = (len(original) - len(working)) / max(len(original), 1) * 100
metric_row([
    {CELL_KEY_LABEL: "Original segments", CELL_KEY_VALUE: len(original)},
    {CELL_KEY_LABEL: "Current segments", CELL_KEY_VALUE: len(working), CELL_KEY_DELTA: f"-{_fmt_reduction(reduction)}"},
])


st.divider()
st.subheader("💾 Save & Export")

save_col1, undo_col, save_col2, save_col3 = st.columns(4)

with save_col1:
    _out = save_transcript_block(src_path, working, fmt, suffix="cleaned", key=_KEY_OUT_PATH)
    if Path(_out) == src_path:
        st.session_state[_STATE_LOADED_FILE] = _file_fingerprint(src_path)

with undo_col:
    if st.button("↶ Undo", width="stretch",
                 disabled=not st.session_state.get(_STATE_UNDO),
                 help="Step back through your edits one at a time."):
        popped = _pop_undo(st.session_state)
        if popped:
            undo_label, undo_snapshot = popped
            st.session_state[_STATE_WORKING] = list(undo_snapshot)
            _clear_speaker_pickers(st.session_state)
            left = len(st.session_state[_STATE_UNDO])
            flash_rerun(
                f"Undone: {undo_label}. "
                f"{left} edit{'s' if left != 1 else ''} left to undo."
            )

with save_col2:
    if st.button("🔄 Reset to original", width="stretch"):
        st.session_state[_STATE_WORKING] = list(
            st.session_state[_STATE_ORIGINAL]
        )
        _clear_speaker_pickers(st.session_state)
        flash_rerun("Reset to original transcript.")

with save_col3:
    st.caption("Tip: After cleanup, use the **Polish** page to further smooth the text and the **Condense** page to extract key points.")
