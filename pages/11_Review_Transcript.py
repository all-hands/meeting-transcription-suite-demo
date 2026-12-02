import random
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

import engine_bridge
engine_bridge.require_engine("Review Transcript", "🎧")

from display_formats import exc_str  # noqa: E402
from format_converter import (JSON_FORMAT, canonical_input_format, dumps,  # noqa: E402
                              format_timestamp_short, loads, speaker_names)
from format_variants import write_md_timestamped_paragraphs  # noqa: E402
from result_render import CELL_KEY_LABEL, CELL_KEY_VALUE, metric_row  # noqa: E402
from transcript_io import load_transcript_or_stop, loaded_transcript_banner  # noqa: E402
from widgets import (AUDIO_PATH_KEY, audio_file_picker, demo_path_allowed,  # noqa: E402
                     suite_header, suite_page_config, transcript_file_picker)
import transcript_review as tr  # noqa: E402

_STATE_PATH = "review_transcript_path"
_STATE_COMPARE = "review_compare_path"
_STATE_INDEX = "review_index"
_STATE_LOADED = "review_loaded"
_KEY_TEXT = "review_text_"
_KEY_SPEAKER = "review_speaker_"
_KEY_JUMP = "review_jump"

suite_page_config("Review Transcript", "🎧")

with st.sidebar:
    suite_header()
    transcript_file_picker(
        state_key=_STATE_PATH,
        help="The transcript to review (any transcript format; JSON keeps exact times).",
    )
    audio_file_picker(label="📂 Recording", input_key="review_audio_input",
                      browse_key="review_audio_browse")
    st.subheader("Compare with (optional)")
    st.text_input("Another transcript of the same recording", key=_STATE_COMPARE,
                  placeholder="/path/to/other-run.json",
                  help="Its text for the same stretch is shown under each segment.")
    st.text_area("Score other transcripts (one path per line)", key="review_others",
                  help="Each is scored against your corrections on the same stretches.")
    pad = st.slider("Play extra seconds around the segment", 0.0, 3.0, 0.5, 0.25)
    autoplay = st.checkbox("Play automatically", value=True)

st.title("🎧 Review Transcript")
st.caption("Hear each segment, correct the words and the speaker, and measure "
           "the transcript's word error rate against what you heard.")

src_path, segments, fmt = load_transcript_or_stop(_STATE_PATH)
loaded_transcript_banner(src_path, segments, fmt)


_allowed = demo_path_allowed


if not _allowed(src_path):
    st.error("In the demo only transcripts in your session's folder can be reviewed.")
    st.stop()

audio = st.session_state.get(AUDIO_PATH_KEY, "").strip()
if not audio or not _allowed(Path(audio)) or not Path(audio).exists():
    st.info("Pick the recording in the sidebar to hear the segments.")
    st.stop()

n = len(segments)
rpath = tr.review_path(src_path)
try:
    items = tr.load_review(rpath, n)
except tr.ReviewMismatch as exc:
    st.error(f"{exc} Move `{rpath.name}` aside to start a new review of this transcript.")
    st.stop()
except Exception as exc:  # noqa: BLE001 — a corrupt file stops the page, never the review data
    st.error(f"Could not read `{rpath.name}`: {exc_str(exc)}")
    st.stop()

if st.session_state.get(_STATE_LOADED) != str(src_path):
    st.session_state[_STATE_LOADED] = str(src_path)
    first = tr.next_unreviewed(n, items, -1)
    st.session_state[_STATE_INDEX] = 0 if first is None else first

compare = []
compare_path = st.session_state.get(_STATE_COMPARE, "").strip()
if compare_path:
    cp = Path(compare_path)
    cfmt = canonical_input_format(cp)
    if not _allowed(cp) or not cp.exists() or cfmt is None:
        st.warning(f"`{compare_path}` is not a transcript file on disk; no hint shown.")
    else:
        compare = loads(cp.read_text(encoding="utf-8"), cfmt)


def _go(index: int) -> None:
    st.session_state[_STATE_INDEX] = index % n


def _decide(index: int) -> None:
    text = st.session_state[f"{_KEY_TEXT}{index}"]
    speaker = st.session_state[f"{_KEY_SPEAKER}{index}"]
    items[index] = {tr.ITEM_KEY_TEXT: text.strip(), tr.ITEM_KEY_SPEAKER: speaker}
    tr.save_review(rpath, src_path.name, n, items)
    nxt = tr.next_unreviewed(n, items, index)
    _go(index + 1 if nxt is None else nxt)


def _undo(index: int) -> None:
    items.pop(index, None)
    tr.save_review(rpath, src_path.name, n, items)
    for key in (f"{_KEY_TEXT}{index}", f"{_KEY_SPEAKER}{index}"):
        st.session_state.pop(key, None)


score = tr.review_error_rate(segments, items)
metric_row([
    {CELL_KEY_LABEL: "Reviewed", CELL_KEY_VALUE: f"{len(items)} / {n}"},
    {CELL_KEY_LABEL: "Word error rate", CELL_KEY_VALUE: "—" if score is None else f"{score[0]:.1%}",
     "help": "Machine text against your corrections, over the reviewed segments; "
             "case, punctuation and uh/um are ignored."},
    {CELL_KEY_LABEL: "Words checked", CELL_KEY_VALUE: "0" if score is None else f"{score[1]:,}"},
    {CELL_KEY_LABEL: "Speakers changed",
     CELL_KEY_VALUE: str(sum(1 for i, it in items.items()
                             if it.get(tr.ITEM_KEY_SPEAKER) != segments[i].speaker))},
])
st.caption(f"Decisions are saved to `{rpath}` as you go.")

_others = [p.strip() for p in st.session_state.get("review_others", "").splitlines() if p.strip()]
if not items:
    st.info("No segments reviewed yet, so there is nothing to score. Listen to a segment, "
            "fix the text if needed, and press **✅ Save and next**; the word error rate"
            + (" of every transcript listed in the sidebar" if _others else "")
            + " appears here and updates with each one.")
elif _others:
    rows = [{"Transcript": src_path.name,
             "Word error rate": "—" if score is None else f"{score[0]:.1%}"}]
    for op in _others:
        o = Path(op)
        ofmt = canonical_input_format(o)
        if not _allowed(o) or not o.exists() or ofmt is None:
            rows.append({"Transcript": o.name, "Word error rate": "not a transcript file"})
            continue
        osc = tr.other_error_rate(segments, items, loads(o.read_text(encoding="utf-8"), ofmt))
        rows.append({"Transcript": o.name,
                     "Word error rate": "—" if osc is None else f"{osc[0]:.1%}"})
    st.dataframe(rows, hide_index=True)

i = st.session_state[_STATE_INDEX]
nav = st.columns([1, 1, 1, 1, 2])
nav[0].button("◀ Previous", on_click=_go, args=(i - 1,), width="stretch")
nav[1].button("Next ▶", on_click=_go, args=(i + 1,), width="stretch")
_unreviewed = tr.next_unreviewed(n, items, i)
nav[2].button("Next unreviewed", width="stretch", disabled=_unreviewed is None,
              on_click=_go, args=(i if _unreviewed is None else _unreviewed,))
nav[3].button("🎲 Random", width="stretch", help="A random segment: a fair sample for the error rate.",
              on_click=_go, args=(random.randrange(n),))
st.session_state[_KEY_JUMP] = i + 1
with nav[4]:
    st.number_input("Segment", 1, n, key=_KEY_JUMP,
                    on_change=lambda: _go(st.session_state[_KEY_JUMP] - 1),
                    label_visibility="collapsed")

seg = segments[i]
item = items.get(i)
st.subheader(f"Segment {i + 1} of {n} · {format_timestamp_short(seg.start)}–"
             f"{format_timestamp_short(seg.end)}" + (" · ✅ reviewed" if item else ""))

if i > 0:
    prev = segments[i - 1]
    st.caption(f"Before — {prev.speaker or 'UNKNOWN'}: {prev.text}")

try:
    st.audio(tr.clip_wav(audio, seg.start, seg.end, pad), format="audio/wav", autoplay=autoplay)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the recording: {exc_str(exc)}")
    st.stop()

speakers = speaker_names(segments)
current_speaker = (item or {}).get(tr.ITEM_KEY_SPEAKER) or seg.speaker or "UNKNOWN"
if current_speaker not in speakers:
    speakers.append(current_speaker)
speaker = st.selectbox("Speaker", speakers, index=speakers.index(current_speaker),
                       key=f"{_KEY_SPEAKER}{i}", accept_new_options=True,
                       help="Pick another speaker or type a name.")
st.text_area("What was said", value=(item or {}).get(tr.ITEM_KEY_TEXT, seg.text),
                    key=f"{_KEY_TEXT}{i}", height=120)
if item and item[tr.ITEM_KEY_TEXT] != seg.text:
    st.caption(f"Machine text: {seg.text}")
if compare:
    hint = tr.overlapping_text(compare, seg.start, seg.end)
    st.caption(f"Other transcript: {hint or '(nothing)'}")

act = st.columns([2, 1, 3])
act[0].button("✅ Save and next", type="primary", width="stretch",
              on_click=_decide, args=(i,),
              help="Saves the text and speaker as shown, unchanged or corrected.")
act[1].button("↶ Unmark", width="stretch", disabled=item is None,
              on_click=_undo, args=(i,))

if i + 1 < n:
    nxt = segments[i + 1]
    st.caption(f"After — {nxt.speaker or 'UNKNOWN'}: {nxt.text}")

st.divider()
st.subheader("Corrected transcript")
corrected = tr.apply_review(segments, items)
cpath = tr.corrected_path(src_path)
if st.button(f"💾 Write `{cpath.name}` and its paragraphs beside the original",
             disabled=not items):
    cpath.write_text(dumps(corrected, JSON_FORMAT), encoding="utf-8")
    md = cpath.with_name(cpath.stem + "-paragraphs.md")
    md.write_text(write_md_timestamped_paragraphs(corrected), encoding="utf-8")
    st.success(f"Wrote `{cpath}` and `{md}`.")
st.caption(f"{len(speaker_names(corrected))} speakers: " + ", ".join(speaker_names(corrected)))
