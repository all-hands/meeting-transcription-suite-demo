import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from processing import (AXIS_CUTOFF_HZ, AXIS_PROP_DECREASE, AXIS_RATIO,
                        AXIS_TARGET_DB, AXIS_THRESHOLD_DB, PRESET_COUNT,
                        STEP_COMP, STEP_DEFAULTS,
                        STEP_GATE, STEP_HP, STEP_NORM, STEP_NR)
from audio_quality import SNR_GOOD, SNR_OK
from display_formats import (
    fmt_db,
    fmt_dbfs,
    fmt_duration,
    fmt_hz,
    fmt_peak_band,
    fmt_pct,
)
from format_converter import OUTPUT_EXTENSIONS, input_format_list

from pipeline_settings import SAMPLE_DEFAULT_DURATION_S
from widgets import FILE_NOT_FOUND_MSG, PATH_MISSING, PATH_UNSET, audio_file_metrics, audio_file_picker, audio_path_status, suite_header, suite_page_config

suite_page_config("Meeting Transcription Suite")

with st.sidebar:
    suite_header()

    audio_file_picker()

    st.divider()
    st.caption("Navigate using the pages above ↑")

st.title("🎙 Meeting Transcription Suite")
st.markdown(
    "**Local processing · GDPR-friendly · GPU-accelerated when a CUDA GPU is present** · "
    "audio and transcripts stay on this machine unless you pick a cloud LLM · "
    "Tuned for close-miked speech"
)
st.divider()

col1, col2, col3 = st.columns(3, gap="large")

with col1:
    st.info(
        "### 1 · Sample Explorer\n\n"
        "View the full recording waveform. "
        "Move the slider to find sections with speech. "
        "Preview the original audio and get a rough transcript "
        "to confirm you have the right participants."
    )

with col2:
    st.success(
        "### 2 · Preprocessing Lab\n\n"
        f"Compare **{PRESET_COUNT} preprocessing combinations** side-by-side on your sample. "
        "Each shows an audio player + quality metrics (peak, SNR, clipping). "
        "Pick the one that sounds clearest."
    )

with col3:
    st.warning(
        "### 3 · Transcribe\n\n"
        "Run the full transcription with speaker diarization. "
        "Streams live terminal output so you can watch progress. "
        f"Exports {', '.join(f'`{e}`' for e in OUTPUT_EXTENSIONS)} with timestamps."
    )

st.markdown("##### The rest of the pipeline")
_nav_rows = [
    [
        ("4 · **Diarization Cleanup**", "merge/absorb segments, kill hallucinations, fix speakers"),
        ("5 · **Consistency Check**", "verify the tuned settings on clips across the whole recording"),
        ("6 · **Format Converter**", f"transcode transcripts between {input_format_list(sep=' / ')}"),
    ],
    [
        ("7 · **Polish**", "LLM post-processing of the transcript (local or API)"),
        ("8 · **Condense**", "LLM condensing, single model or side-by-side compare"),
        ("9 · **Transcript Summary**", "prompt-driven summaries and analyses"),
    ],
    [
        ("10 · **Live Transcription**", "real-time capture from the microphone with speaker tracking"),
        ("11 · **Review Transcript**", "hear each segment, correct it, measure the word error rate"),
        ("", ""),
    ],
]
for _row in _nav_rows:
    _cols = st.columns(3, gap="large")
    for _c, (_t, _d) in zip(_cols, _row):
        if _t:
            _c.markdown(f"**{_t}**  \n{_d}")

st.divider()

status, audio_path_val = audio_path_status()

if status == PATH_UNSET:
    st.info(
        "👈 **Start here:** enter the path to your recording in the sidebar, "
        "then navigate to **Sample Explorer** to find a good section."
    )
elif status == PATH_MISSING:
    st.error(FILE_NOT_FOUND_MSG.format(audio_path_val))
elif audio_file_metrics(audio_path_val, stop_on_error=False):
        st.markdown("---")
        st.markdown(
            "**Suggested workflow for a typical multi-speaker meeting recording:**\n\n"
            f"1. Go to **Sample Explorer** → find a {fmt_duration(SAMPLE_DEFAULT_DURATION_S)} window with clear speech from multiple people\n"
            f"2. Go to **Preprocessing Lab** → run all {PRESET_COUNT} presets, pick the one with highest SNR\n"
            "3. Go to **Transcribe** → enter the number of speakers, run the full transcription\n"
        )

with st.expander("📖 Quick reference — what each processing step does"):
    _hp = STEP_DEFAULTS[STEP_HP][AXIS_CUTOFF_HZ]
    _norm = STEP_DEFAULTS[STEP_NORM][AXIS_TARGET_DB]
    _ratio = STEP_DEFAULTS[STEP_COMP][AXIS_RATIO]
    _gate = STEP_DEFAULTS[STEP_GATE][AXIS_THRESHOLD_DB]
    _nr = STEP_DEFAULTS[STEP_NR][AXIS_PROP_DECREASE]
    st.markdown(f"""
| Step | What it fixes | When to use |
|------|--------------|-------------|
| **High-pass filter** ({fmt_hz(_hp)}) | Table rumble, footsteps, HVAC, close-mic proximity effect | Almost always — free win |
| **Normalize** ({fmt_dbfs(_norm)}) | Low volume from a dynamic mic (dynamic mics record about 20 dB quieter than condenser mics) | Always for dynamic mics |
| **Compress** ({_ratio:.0f}:1) | Loud/quiet speaker imbalance in a round-table recording | If some people are much louder |
| **Noise gate** ({fmt_dbfs(_gate)}) | Room hiss during pauses being assigned to "speakers" | Helps diarization in noisy rooms |
| **Noise reduction** ({fmt_pct(_nr)}) | Constant hum: USB power, fans, HVAC | When you can hear background noise |

**Quality metric targets for good transcription:**

| Metric | Target | Meaning |
|--------|--------|---------|
| Peak | {fmt_peak_band()} | Loud enough, not clipping |
| Est. SNR | > {fmt_db(SNR_GOOD)} | Excellent. > {fmt_db(SNR_OK)} is acceptable. |
| Clipping | 0 samples | Any clipping hurts transcription |
    """)
